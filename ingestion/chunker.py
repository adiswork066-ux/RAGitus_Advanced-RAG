import sys, os
sys.path.insert(0, r"C:\advanced-rag")

from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import CHUNK_SIZE, CHUNK_OVERLAP
import re


_TABLE_CAPTION_RE = re.compile(
    r"^(?:\*\*|__|\*)?(?:Table|Exhibit|Schedule)\s*\d*\s*[:.\-]",
    re.IGNORECASE,
)
_PAGE_MARKER_RE = re.compile(r"(?:\[Page\s+(\d+)\]|^##\s+Page\s+(\d+)\b)", re.IGNORECASE | re.MULTILINE)


def protect_tables(content: str) -> str:
    lines = content.split("\n")
    result, in_table = [], False
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("|"):
            in_table = True
            cleaned = re.sub(r'\s{2,}', ' ', line)
            result.append(cleaned)
        else:
            if in_table:
                # Attach an immediately following table caption (academic papers put "Table N:" below rows)
                # BEFORE closing <!--table-end--> so captions never split away from their rows.
                j = i
                blank_buf = []
                while j < len(lines) and not lines[j].strip() and len(blank_buf) < 3:
                    blank_buf.append(lines[j])
                    j += 1
                if j < len(lines) and _TABLE_CAPTION_RE.match(lines[j].strip()):
                    result.extend(blank_buf)
                    result.append(lines[j])
                    # Include wrapped 2nd line of caption if present.
                    if j + 1 < len(lines) and lines[j + 1].strip() and not lines[j + 1].strip().startswith(("|", "#")):
                        result.append(lines[j + 1])
                        i = j + 2
                    else:
                        i = j + 1
                    result.append("<!--table-end-->")
                    in_table = False
                    continue
                result.append("<!--table-end-->")
                in_table = False
            result.append(line)
        i += 1
    if in_table:
        result.append("<!--table-end-->")
    return "\n".join(result)


def extract_table_chunks(content: str, filename: str, filepath: str, parse_method: str) -> list[dict]:
    """Create intact whole-table chunks with their page number and caption for exact Table N retrieval."""
    lines = content.split("\n")
    table_chunks = []
    current_page = 1
    i = 0
    t_idx = 0
    while i < len(lines):
        pm = _PAGE_MARKER_RE.search(lines[i])
        if pm:
            current_page = int(pm.group(1) or pm.group(2))
        if lines[i].strip().startswith("|"):
            start_page = current_page
            # Check caption just above the table.
            pre_caption = ""
            for k in range(max(0, i - 4), i):
                cand = lines[k].strip().lstrip("#").strip()
                if _TABLE_CAPTION_RE.match(cand):
                    pre_caption = cand
                    break

            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(re.sub(r'\s{2,}', ' ', lines[i]))
                i += 1

            post_caption = ""
            j = i
            while j < len(lines) and not lines[j].strip() and (j - i) < 3:
                j += 1
            if j < len(lines) and _TABLE_CAPTION_RE.match(lines[j].strip()):
                post_caption = lines[j].strip()
                if j + 1 < len(lines) and lines[j + 1].strip() and not lines[j + 1].strip().startswith(("|", "#")):
                    post_caption += " " + lines[j + 1].strip()

            caption = post_caption or pre_caption
            tbl_num_m = re.search(r"\btable\s*[-.:#]?\s*(\d+)\b", caption, re.IGNORECASE) if caption else None
            table_label = f"Table {tbl_num_m.group(1)}" if tbl_num_m else f"Page {start_page} Table {t_idx + 1}"

            body_parts = [f"[Page {start_page}] STRUCTURED TABLE — {table_label}"]
            if caption:
                body_parts.append(f"Caption: {caption}")
            body_parts.append("\n".join(tbl_lines))
            full_text = "\n\n".join(body_parts)[:3800]

            table_chunks.append({
                "chunk_id": f"{filename}__table_p{start_page}_{t_idx}",
                "filename": filename,
                "filepath": filepath,
                "chunk_index": -50 - t_idx,
                "chunk_type": "table",
                "table_label": table_label,
                "page_num": start_page,
                "parse_method": parse_method,
                "text": full_text,
            })
            t_idx += 1
            continue
        i += 1
    return table_chunks


def extract_metadata_chunk(parsed_doc: dict) -> list[dict]:
    content = parsed_doc["content"]
    filename = parsed_doc["filename"]
    chunks = []

    # Cover page — first 3000 chars
    chunks.append({
        "chunk_id": f"{filename}__cover_page",
        "filename": filename,
        "filepath": parsed_doc["filepath"],
        "chunk_index": -3,
        "text": f"COVER PAGE AND DOCUMENT METADATA:\n{content[:3000]}",
        "parse_method": parsed_doc["method"]
    })

    # Last page — signatures, auditors
    chunks.append({
        "chunk_id": f"{filename}__last_page",
        "filename": filename,
        "filepath": parsed_doc["filepath"],
        "chunk_index": -2,
        "text": f"DOCUMENT SIGNATURES AND CERTIFICATIONS:\n{content[-2000:]}",
        "parse_method": parsed_doc["method"]
    })

    # Scan full document for metadata keywords and extract surrounding context
    metadata_triggers = {
        "address": ["principal executive office", "address of principal", "headquarters"],
        "phone": ["telephone", "phone number", "area code"],
        "exchange": ["listed on", "trading symbol", "stock exchange", "nasdaq", "nyse"],
        "auditor": ["ernst", "deloitte", "kpmg", "pwc", "pricewaterhousecoopers",
                    "independent registered", "auditor", "audit firm"],
        "incorporation": ["incorporated", "date of incorporation", "jurisdiction"],
        "fiscal": ["fiscal year", "fiscal year end", "year ended"],
        "isin": ["isin", "cusip", "securities registered"],
    }

    lines = content.split("\n")
    added_ids = set()

    for category, keywords in metadata_triggers.items():
        for i, line in enumerate(lines):
            line_lower = line.lower()
            if any(kw in line_lower for kw in keywords):
                start = max(0, i-2)
                end = min(len(lines), i+15)
                snippet = "\n".join(lines[start:end])
                chunk_id = f"{filename}__meta_{category}_{i}"
                if chunk_id not in added_ids:
                    added_ids.add(chunk_id)
                    chunks.append({
                        "chunk_id": chunk_id,
                        "filename": filename,
                        "filepath": parsed_doc["filepath"],
                        "chunk_index": -1,
                        "text": f"DOCUMENT METADATA - {category.upper()}:\n{snippet}",
                        "parse_method": parsed_doc["method"]
                    })

    return chunks


def chunk_document(parsed_doc: dict) -> list[dict]:
    content = protect_tables(parsed_doc["content"])
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=[
    "\n# ",           
    "\n## ",            
    "\n### ",         
    "<!--table-end-->",
    "\n\n---\n\n",
    "\n\n",
    "\n",
    ". ",
    " ",
    ""
],
        length_function=len,
    )
    raw_chunks = splitter.split_text(content)
    raw_chunks = [c for c in raw_chunks if len(c.strip()) > 100]

    # Start with metadata chunks and whole intact table chunks
    chunks = extract_metadata_chunk(parsed_doc)
    chunks.extend(
        extract_table_chunks(
            parsed_doc["content"],
            parsed_doc["filename"],
            parsed_doc["filepath"],
            parsed_doc["method"],
        )
    )

    # Track page numbers sequentially across semantic chunks
    current_page = 1
    for i, chunk in enumerate(raw_chunks):
        text = chunk.strip()
        markers = list(_PAGE_MARKER_RE.finditer(text))
        chunk_page = int(markers[0].group(1) or markers[0].group(2)) if markers else current_page
        if markers:
            current_page = int(markers[-1].group(1) or markers[-1].group(2))
        if "[Page " not in text[:40]:
            text = f"[Page {chunk_page}]\n{text}"
        chunks.append({
            "chunk_id": f"{parsed_doc['filename']}__chunk_{i}",
            "filename": parsed_doc["filename"],
            "filepath": parsed_doc["filepath"],
            "chunk_index": i,
            "chunk_type": "text",
            "page_num": chunk_page,
            "parse_method": parsed_doc["method"],
            "text": text,
        })

    return chunks