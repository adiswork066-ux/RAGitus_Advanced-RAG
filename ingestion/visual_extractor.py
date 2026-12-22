import hashlib
import io
import json
import os
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Optional

import fitz
import pytesseract
from loguru import logger
from PIL import Image, ImageStat

from config import (
    ENABLE_VISUAL_RAG,
    LOG_DIR,
    MAX_VISUALS_PER_DOC,
    VISUAL_DIR,
    VISUAL_DPI,
    VLM_WORKERS,
)
from llm.vlm_client import call_vlm

logger.add(os.path.join(LOG_DIR, "visual_extractor.log"), rotation="10 MB")

CAPTION_RE = re.compile(
    r"\b(?:fig(?:ure)?|chart|diagram|exhibit|graph|plot|scheme|architecture)\s*[-.:#]?\s*\d*",
    re.IGNORECASE,
)


def _extract_json_object(raw: str) -> dict:
    """Parse JSON safely even if wrapped in markdown fences or extra text."""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    return json.loads(text)


def _rect_iou(a: fitz.Rect, b: fitz.Rect) -> float:
    inter = a & b
    if inter.is_empty:
        return 0.0
    inter_area = inter.get_area()
    union_area = a.get_area() + b.get_area() - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def _merge_nearby_rects(rects: list[fitz.Rect], pad: float = 14.0) -> list[fitz.Rect]:
    """Merge overlapping or tightly adjacent visual regions on a page."""
    if not rects:
        return []
    merged = list(rects)
    changed = True
    while changed:
        changed = False
        next_rects = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            cur = fitz.Rect(merged[i])
            used[i] = True
            padded = fitz.Rect(cur.x0 - pad, cur.y0 - pad, cur.x1 + pad, cur.y1 + pad)
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                if padded.intersects(merged[j]) or _rect_iou(cur, merged[j]) > 0.25:
                    cur |= merged[j]
                    padded = fitz.Rect(cur.x0 - pad, cur.y0 - pad, cur.x1 + pad, cur.y1 + pad)
                    used[j] = True
                    changed = True
            next_rects.append(cur)
        merged = next_rects
    return merged


def _find_repeated_xrefs(doc: fitz.Document) -> set[int]:
    """Detect repeated logos/watermarks appearing on many pages so we skip them."""
    total_pages = len(doc)
    if total_pages < 3:
        return set()
    xref_pages: dict[int, set[int]] = {}
    for pno, page in enumerate(doc):
        for info in page.get_image_info(xrefs=True):
            xref = info.get("xref", 0)
            if xref:
                xref_pages.setdefault(xref, set()).add(pno)
    threshold = max(3, int(total_pages * 0.45))
    return {xref for xref, pages in xref_pages.items() if len(pages) >= threshold}


def _is_valid_box(rect: fitz.Rect, page_area: float, min_w: float = 55.0, min_h: float = 34.0) -> bool:
    if rect.is_empty or rect.width < min_w or rect.height < min_h:
        return False
    area = rect.get_area()
    if area < page_area * 0.004:
        return False
    ratio = rect.width / max(1.0, rect.height)
    if ratio > 14.0 or ratio < 0.07:
        return False
    return True


def _expand_with_context(page: fitz.Page, base_rect: fitz.Rect) -> tuple[fitz.Rect, str, str]:
    """Expand crop to include adjacent axis labels/ticks/captions and gather surrounding prose."""
    blocks = page.get_text("blocks")
    expanded = fitz.Rect(base_rect)
    nearby_prose = []
    found_caption = ""

    # Margin around box for axis ticks, titles, units, and figure captions.
    axis_zone = fitz.Rect(
        base_rect.x0 - 42,
        base_rect.y0 - 48,
        base_rect.x1 + 36,
        base_rect.y1 + 52,
    )
    prose_zone = fitz.Rect(
        base_rect.x0 - 80,
        base_rect.y0 - 140,
        base_rect.x1 + 80,
        base_rect.y1 + 140,
    )

    for b in blocks:
        if len(b) < 5:
            continue
        bx0, by0, bx1, by1, text = b[:5]
        clean = re.sub(r"\s+", " ", str(text)).strip()
        if not clean:
            continue
        b_rect = fitz.Rect(bx0, by0, bx1, by1)

        # Include short labels/ticks/captions that belong directly to the chart or diagram.
        if axis_zone.intersects(b_rect):
            is_caption = bool(CAPTION_RE.search(clean)) and len(clean) <= 220
            is_label = len(clean) <= 95 and b_rect.height <= 45
            if is_caption or is_label or base_rect.intersects(b_rect):
                expanded |= b_rect
                if is_caption and not found_caption:
                    found_caption = clean
                continue

        if prose_zone.intersects(b_rect) and len(clean) > 20:
            nearby_prose.append(clean)

    # Small clean padding inside page bounds.
    padded = fitz.Rect(expanded.x0 - 8, expanded.y0 - 8, expanded.x1 + 8, expanded.y1 + 8)
    clipped = padded & page.rect
    return clipped, found_caption, " ".join(nearby_prose)[:650]


def _collect_page_candidates(page: fitz.Page, repeated_xrefs: set[int]) -> list[dict]:
    """Collect candidate chart/diagram/figure bounding boxes on a single PDF page."""
    page_rect = page.rect
    page_area = max(1.0, page_rect.get_area())
    page_text = page.get_text("text") or ""
    raw_rects: list[tuple[fitz.Rect, str]] = []

    # 1. Embedded raster images (photos, screenshots, exported plots)
    try:
        for info in page.get_image_info(xrefs=True):
            xref = info.get("xref", 0)
            if xref and xref in repeated_xrefs:
                continue
            bbox = fitz.Rect(info["bbox"]) & page_rect
            if _is_valid_box(bbox, page_area):
                raw_rects.append((bbox, "raster"))
    except Exception as exc:
        logger.debug(f"get_image_info failed on page {page.number + 1}: {exc}")

    # 2. Vector-drawn charts, flowcharts, and architecture diagrams
    try:
        clusters = page.cluster_drawings()
        for cluster in clusters:
            rect = fitz.Rect(cluster) & page_rect
            if not _is_valid_box(rect, page_area, min_w=60.0, min_h=34.0):
                continue
            # Ignore pure full-page decorative border frames if substantial narrative text exists.
            if rect.get_area() > page_area * 0.88 and len(page_text.strip()) > 350:
                continue
            raw_rects.append((rect, "vector"))
    except Exception as exc:
        logger.debug(f"cluster_drawings failed on page {page.number + 1}: {exc}")

    # 3. Scanned or visual-only page fallback
    if not raw_rects and (
        len(page_text.strip()) < 60
        or (CAPTION_RE.search(page_text) and len(page.get_drawings()) > 12)
    ):
        # Capture meaningful interior content region.
        margin_x = page_rect.width * 0.04
        margin_y = page_rect.height * 0.04
        fallback_rect = fitz.Rect(
            page_rect.x0 + margin_x,
            page_rect.y0 + margin_y,
            page_rect.x1 - margin_x,
            page_rect.y1 - margin_y,
        )
        raw_rects.append((fallback_rect, "page_visual"))

    if not raw_rects:
        return []

    merged_rects = _merge_nearby_rects([r for r, _ in raw_rects], pad=16.0)
    results = []
    for rect in merged_rects:
        final_rect, caption, context_text = _expand_with_context(page, rect)
        if not _is_valid_box(final_rect, page_area):
            continue
        results.append(
            {
                "rect": final_rect,
                "caption": caption,
                "context_text": context_text,
                "priority": (2.0 if caption else 1.0) * (final_rect.get_area() / page_area),
            }
        )
    return results


def _ocr_image(img: Image.Image) -> str:
    try:
        text = pytesseract.image_to_string(img)
        cleaned = re.sub(r"\s+", " ", text).strip()
        return cleaned[:1200]
    except Exception:
        return ""


def compute_chart_analytics(markdown_table: str) -> str:
    """Compute exact deterministic summary metrics from a chart Markdown table."""
    if not markdown_table or "|" not in markdown_table:
        return ""
    lines = [
        ln.strip()
        for ln in markdown_table.strip().splitlines()
        if ln.strip() and "|" in ln and not re.match(r"^\|?[\s:\-|]+\|?$", ln.strip())
    ]
    if len(lines) < 2:
        return ""

    def _split(ln: str) -> list[str]:
        parts = [p.strip() for p in ln.split("|")]
        if parts and parts[0] == "":
            parts = parts[1:]
        if parts and parts[-1] == "":
            parts = parts[:-1]
        return parts

    headers = _split(lines[0])
    rows = [_split(ln) for ln in lines[1:]]
    if not headers or not rows:
        return ""

    notes = []
    num_re = re.compile(r"^-?\d+(?:\.\d+)?$")
    for col_idx in range(1, len(headers)):
        col_vals = []
        for r in rows:
            if col_idx >= len(r):
                continue
            raw = r[col_idx].replace("$", "").replace(",", "").replace("%", "").strip()
            if num_re.match(raw):
                col_vals.append((r[0], float(raw)))
        if len(col_vals) >= 2:
            vals = [v for _, v in col_vals]
            min_lbl, min_v = min(col_vals, key=lambda x: x[1])
            max_lbl, max_v = max(col_vals, key=lambda x: x[1])
            total_v = sum(vals)
            mean_v = total_v / len(vals)
            notes.append(
                f"{headers[col_idx]}: min={min_v:g} ({min_lbl}), max={max_v:g} ({max_lbl}), "
                f"sum={total_v:g}, mean={mean_v:.2f}"
            )
    return "VERIFIED CHART STATS: " + " | ".join(notes) if notes else ""


def _analyze_single_crop(item: dict) -> dict:
    """Run VLM analysis + JSON parsing + deterministic stats on a cropped PNG."""
    abs_path = item["abs_image_path"]
    page_num = item["page_num"]
    caption = item.get("caption", "")
    ocr_text = item.get("ocr_text", "")
    context_text = item.get("context_text", "")

    prompt = f"""Analyze this image extracted from page {page_num} of a document.
Surrounding caption/hint: {caption or "None detected"}
Surrounding page text: {context_text or "None"}
OCR text read from image crop: {ocr_text or "None"}

Return ONLY valid JSON with these exact keys (no markdown outside JSON):
{{
  "is_meaningful": true,
  "visual_type": "chart|diagram|figure|equation|screenshot|photo",
  "figure_label": "Figure label if visible or inferred e.g. Figure 2 or Page {page_num} Visual",
  "title": "Exact title shown in visual or concise descriptive title",
  "units": "Units if numeric chart e.g. $ billions, %, ms, or none",
  "summary": "Thorough, accurate explanation covering every data series, node, arrow, label, and key takeaway",
  "data_table": "Markdown table reconstructing all readable data points/series for charts/bar/line/pie graphs, or empty string",
  "mermaid": "Mermaid flowchart/architecture graph for diagrams/workflows/pipelines, or empty string",
  "equations_latex": "LaTeX equations if present, or empty string",
  "key_facts": ["Exact verifiable fact 1", "Exact verifiable fact 2"]
}}

Rules:
- Set "is_meaningful": false ONLY for decorative logos, watermarks, blank borders, or page dividers.
- Cross-check all numbers/labels carefully between the image pixels and OCR text. Never guess unreadable numbers."""

    try:
        raw, model_used = call_vlm(
            messages=[{"role": "user", "content": prompt}],
            image_paths=[abs_path],
            max_tokens=950,
            temperature=0.05,
            timeout=35,
        )
        parsed = _extract_json_object(raw)
        item["vlm_model"] = model_used
    except Exception as exc:
        logger.warning(f"VLM analysis fallback to OCR for page {page_num}: {exc}")
        # Graceful fallback preserves OCR + caption so ingestion never crashes if OpenRouter is temporarily busy.
        if not ocr_text and not caption:
            parsed = {"is_meaningful": False}
        else:
            parsed = {
                "is_meaningful": True,
                "visual_type": "figure",
                "figure_label": caption[:48] if caption else f"Page {page_num} Figure",
                "title": caption or f"Visual on page {page_num}",
                "units": "",
                "summary": f"Visual figure detected on page {page_num}. OCR extracted text: {ocr_text}",
                "data_table": "",
                "mermaid": "",
                "equations_latex": "",
                "key_facts": [caption] if caption else [],
            }
        item["vlm_model"] = "ocr-fallback"

    item.update(
        {
            "is_meaningful": bool(parsed.get("is_meaningful", True)),
            "visual_type": str(parsed.get("visual_type") or "figure").lower(),
            "figure_label": str(parsed.get("figure_label") or caption or f"Page {page_num} Figure").strip(),
            "title": str(parsed.get("title") or caption or f"Page {page_num} Visual").strip(),
            "units": str(parsed.get("units") or "").strip(),
            "summary": str(parsed.get("summary") or "").strip(),
            "data_table": str(parsed.get("data_table") or "").strip(),
            "mermaid": str(parsed.get("mermaid") or "").strip(),
            "equations_latex": str(parsed.get("equations_latex") or "").strip(),
            "key_facts": [str(f).strip() for f in (parsed.get("key_facts") or []) if str(f).strip()],
        }
    )
    item["computed_stats"] = compute_chart_analytics(item["data_table"])
    return item


def extract_visuals(
    pdf_path: str,
    collection_name: str,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> list[dict]:
    """
    Detect charts, diagrams, figures, and images across all PDF pages, crop at high DPI,
    run OCR + parallel Cloud VLM structured decomposition, and persist visuals + cache.
    """
    if not ENABLE_VISUAL_RAG:
        return []

    cache_path = f"{pdf_path}.{collection_name}.visuals.cache.json"
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            has_usable_vlm = (len(cached) == 0) or any(
                item.get("vlm_model") != "ocr-fallback" for item in cached
            )
            if (
                isinstance(cached, list)
                and has_usable_vlm
                and all(os.path.exists(os.path.join(VISUAL_DIR, item.get("rel_image_path", ""))) for item in cached)
            ):
                logger.info(f"Visual cache hit for {collection_name}: {len(cached)} visuals")
                if progress_callback:
                    progress_callback(1, 1, f"Loaded {len(cached)} cached visuals")
                return cached
            if not has_usable_vlm:
                logger.info(f"Ignoring stale ocr-fallback visual cache for {collection_name}; re-analyzing with VLM")
        except Exception as exc:
            logger.warning(f"Visual cache ignored ({exc})")

    out_dir = os.path.join(VISUAL_DIR, collection_name)
    os.makedirs(out_dir, exist_ok=True)

    def _save_crop_item(
        img: Image.Image,
        pno: int,
        fig_idx: int,
        caption: str,
        context_text: str,
        seen_hashes: set,
        min_stddev: float = 7.5,
    ) -> Optional[dict]:
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGB")
        elif img.mode == "RGBA":
            bg = Image.new("RGB", img.size, (255, 255, 255))
            bg.paste(img, mask=img.split()[3])
            img = bg
        if max(ImageStat.Stat(img).stddev) < min_stddev:
            return None
        if max(img.size) > 1400:
            scale = 1400 / float(max(img.size))
            img = img.resize(
                (max(1, int(img.width * scale)), max(1, int(img.height * scale))),
                Image.Resampling.LANCZOS,
            )
        img_hash = hashlib.sha256(img.tobytes()).hexdigest()[:16]
        if img_hash in seen_hashes:
            return None
        seen_hashes.add(img_hash)
        filename = f"page_{pno}_fig_{fig_idx}.png"
        rel_path = f"{collection_name}/{filename}"
        abs_path = os.path.join(out_dir, filename)
        img.save(abs_path, format="PNG", optimize=True)
        return {
            "page_num": pno,
            "fig_idx": fig_idx,
            "filename": filename,
            "rel_image_path": rel_path,
            "abs_image_path": abs_path,
            "caption": caption,
            "context_text": context_text,
            "ocr_text": _ocr_image(img),
        }

    ext = os.path.splitext(pdf_path)[1].lower()
    crops = []
    seen_hashes = set()

    if ext in (".png", ".jpg", ".jpeg", ".webp"):
        with Image.open(pdf_path) as raw_img:
            item = _save_crop_item(
                raw_img.copy(),
                1,
                1,
                caption=os.path.basename(pdf_path),
                context_text="",
                seen_hashes=seen_hashes,
                min_stddev=2.0,
            )
            if item:
                crops.append(item)
    elif ext == ".docx":
        try:
            with zipfile.ZipFile(pdf_path, "r") as zf:
                media_names = sorted(
                    n for n in zf.namelist()
                    if n.startswith("word/media/")
                    and os.path.splitext(n)[1].lower() in (".png", ".jpg", ".jpeg", ".webp")
                )
                for idx, mname in enumerate(media_names[:MAX_VISUALS_PER_DOC], start=1):
                    try:
                        with Image.open(io.BytesIO(zf.read(mname))) as raw_img:
                            if min(raw_img.size) < 120:
                                continue
                            item = _save_crop_item(
                                raw_img.copy(),
                                1,
                                idx,
                                caption=os.path.basename(mname),
                                context_text="",
                                seen_hashes=seen_hashes,
                            )
                            if item:
                                crops.append(item)
                    except Exception:
                        continue
        except zipfile.BadZipFile:
            logger.warning(f"Invalid docx zip container for visual extraction: {pdf_path}")
    elif ext != ".pdf":
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump([], f)
        return []
    else:
        doc = fitz.open(pdf_path)
        try:
            repeated_xrefs = _find_repeated_xrefs(doc)
            all_candidates = []
            for page_idx, page in enumerate(doc):
                for cand in _collect_page_candidates(page, repeated_xrefs):
                    cand["page_num"] = page_idx + 1
                    all_candidates.append(cand)

            if not all_candidates:
                logger.info(f"No charts/figures/images detected in {pdf_path}")
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump([], f)
                return []

            # Cap and prioritize largest / captioned visual candidates for fast bounded ingestion.
            all_candidates.sort(key=lambda c: c["priority"], reverse=True)
            selected = sorted(
                all_candidates[:MAX_VISUALS_PER_DOC],
                key=lambda c: (c["page_num"], c["rect"].y0, c["rect"].x0),
            )

            page_counters: dict[int, int] = {}
            for cand in selected:
                page = doc[cand["page_num"] - 1]
                pix = page.get_pixmap(clip=cand["rect"], dpi=VISUAL_DPI, alpha=False)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                pno = cand["page_num"]
                next_idx = page_counters.get(pno, 0) + 1
                item = _save_crop_item(
                    img,
                    pno,
                    next_idx,
                    caption=cand["caption"],
                    context_text=cand["context_text"],
                    seen_hashes=seen_hashes,
                )
                if item:
                    page_counters[pno] = next_idx
                    crops.append(item)
        finally:
            doc.close()

    if not crops:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump([], f)
        return []

    analyzed: list[dict] = []
    total = len(crops)
    if progress_callback:
        progress_callback(0, total, f"Analyzing {total} chart/figure/diagram crop(s)...")

    workers = max(1, min(VLM_WORKERS, total))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {pool.submit(_analyze_single_crop, item): item for item in crops}
        completed = 0
        for fut in as_completed(future_map):
            res = fut.result()
            completed += 1
            if progress_callback:
                progress_callback(completed, total, f"Analyzed {completed}/{total} visuals")
            if res.get("is_meaningful"):
                res.pop("abs_image_path", None)
                analyzed.append(res)
            else:
                abs_p = os.path.join(VISUAL_DIR, res["rel_image_path"])
                if os.path.exists(abs_p):
                    os.remove(abs_p)

    analyzed.sort(key=lambda x: (x["page_num"], x["fig_idx"]))
    if not analyzed or any(v.get("vlm_model") != "ocr-fallback" for v in analyzed):
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(analyzed, f, ensure_ascii=False, indent=2)
    else:
        logger.warning(f"Skipping visual cache write for {collection_name}: all {len(analyzed)} visuals fell back to OCR")

    logger.info(f"Extracted and analyzed {len(analyzed)} visuals for {collection_name}")
    return analyzed


def format_visual_chunk_text(visual: dict) -> str:
    """Format a structured visual item into a rich hybrid-searchable document chunk."""
    parts = [
        f"VISUAL FIGURE ({visual.get('visual_type', 'figure').upper()}) — {visual.get('figure_label', '')} (Page {visual.get('page_num')})",
        f"Title: {visual.get('title', '')}",
    ]
    if visual.get("units"):
        parts.append(f"Units: {visual['units']}")
    if visual.get("caption"):
        parts.append(f"Caption: {visual['caption']}")
    if visual.get("summary"):
        parts.append(f"Visual Analysis:\n{visual['summary']}")
    if visual.get("data_table"):
        parts.append(f"Extracted Chart Data Table:\n{visual['data_table']}")
    if visual.get("computed_stats"):
        parts.append(visual["computed_stats"])
    if visual.get("mermaid"):
        parts.append(f"Diagram Graph (Mermaid):\n```mermaid\n{visual['mermaid']}\n```")
    if visual.get("equations_latex"):
        parts.append(f"Equations:\n{visual['equations_latex']}")
    if visual.get("key_facts"):
        facts_str = "\n".join(f"- {f}" for f in visual["key_facts"])
        parts.append(f"Key Visual Facts:\n{facts_str}")
    if visual.get("ocr_text"):
        parts.append(f"OCR Labels:\n{visual['ocr_text']}")
    return "\n\n".join(p for p in parts if p.strip())


def visuals_to_chunks(visuals: list[dict], pdf_filename: str, pdf_path: str) -> list[dict]:
    """Convert analyzed visuals into ChromaDB-ready metadata chunks."""
    chunks = []
    for idx, v in enumerate(visuals):
        chunks.append(
            {
                "chunk_id": f"{pdf_filename}__visual_p{v['page_num']}_{idx}",
                "filename": pdf_filename,
                "filepath": pdf_path,
                "chunk_index": -100 - idx,
                "chunk_type": "visual",
                "visual_type": str(v.get("visual_type", "figure")),
                "page_num": int(v.get("page_num", 1)),
                "figure_label": str(v.get("figure_label", "")),
                "visual_title": str(v.get("title", "")),
                "image_path": str(v.get("rel_image_path", "")),
                "parse_method": f"visual:{v.get('vlm_model', 'vlm')}",
                "text": format_visual_chunk_text(v),
            }
        )
    return chunks


def extract_visual_tables_to_sqlite(visuals: list[dict], collection_name: str) -> int:
    """Index numeric chart Markdown tables into SQLite alongside extracted PDF tables."""
    from ingestion.table_extractor import extract_tables

    chart_blocks = []
    for idx, v in enumerate(visuals):
        table_md = (v.get("data_table") or "").strip()
        if "|" in table_md:
            title = v.get("title") or v.get("figure_label") or f"Chart Page {v.get('page_num')}"
            units = f" ({v['units']})" if v.get("units") else ""
            chart_blocks.append(f"## {title}{units}\n\n{table_md}\n")

    if not chart_blocks:
        return 0

    pseudo_parsed = {
        "filename": f"{collection_name}_charts",
        "content": "\n\n".join(chart_blocks),
    }
    return extract_tables(pseudo_parsed, collection_name, clear_existing=False)


def resolve_visual_abs_path(rel_path: str) -> str:
    """Resolve a stored relative visual path inside VISUAL_DIR safely."""
    if not rel_path:
        return ""
    norm = os.path.normpath(rel_path).lstrip("\\/")
    candidate = os.path.abspath(os.path.join(VISUAL_DIR, norm))
    base = os.path.abspath(VISUAL_DIR)
    if not candidate.startswith(base + os.sep):
        return ""
    return candidate


def delete_collection_visuals(collection_name: str, pdf_path: Optional[str] = None) -> None:
    """Remove saved PNG crops and visual cache files when a document is deleted."""
    import shutil

    vis_dir = os.path.join(VISUAL_DIR, collection_name)
    if os.path.isdir(vis_dir):
        shutil.rmtree(vis_dir, ignore_errors=True)
    if pdf_path:
        cache_path = f"{pdf_path}.{collection_name}.visuals.cache.json"
        if os.path.exists(cache_path):
            os.remove(cache_path)
