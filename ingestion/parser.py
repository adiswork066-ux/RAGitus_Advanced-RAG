import sys, os
sys.path.insert(0, r"C:\advanced-rag")

import csv, json, os, re, fitz, pytesseract
from PIL import Image
from loguru import logger
from config import LOG_DIR

logger.add(os.path.join(LOG_DIR, "parser.log"), rotation="10 MB")

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
SUPPORTED_EXTENSIONS = (
    ".pdf",
    ".docx",
    ".xlsx",
    ".xlsm",
    ".csv",
    ".txt",
    ".md",
    ".markdown",
    ".json",
    *IMAGE_EXTENSIONS,
)


def _read_text_with_fallback(file_path: str) -> str:
    """Read UTF-8 text files cleanly with latin-1 fallback."""
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            with open(file_path, "r", encoding=enc) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    with open(file_path, "rb") as f:
        return f.read().decode("utf-8", errors="replace")


def _rows_to_markdown_table(rows: list[list[str]]) -> str:
    """Convert tabular row lists into a clean Markdown pipe table for chunker & SQLite."""
    cleaned_rows = []
    for r in rows:
        cells = [
            re.sub(r"\s+", " ", str(c if c is not None else "")).replace("|", "\\|").strip()
            for c in r
        ]
        if any(cells):
            cleaned_rows.append(cells)

    if not cleaned_rows:
        return ""

    width = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (width - len(r)) for r in cleaned_rows]
    header = padded[0]
    sep = ["---"] * width
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)

def validate_pdf(pdf_path: str) -> bool:
    try:
        doc = fitz.open(pdf_path)
        valid = doc.page_count > 0
        doc.close()
        return valid
    except:
        return False


def clean_duplicate_rows(markdown: str) -> str:
    lines = markdown.split("\n")
    seen, result = set(), []
    for line in lines:
        normalized = re.sub(r'\s+', ' ', line.strip())
        if normalized in seen and normalized.startswith("|"):
            continue
        seen.add(normalized)
        result.append(line)
    return "\n".join(result)


def is_scanned_pdf(pdf_path: str, text_threshold: int = 50) -> bool:
    doc = fitz.open(pdf_path)
    total_text = "".join(page.get_text() for page in doc)
    doc.close()
    is_scanned = len(total_text.strip()) < text_threshold
    logger.info(f"PDF scanned: {is_scanned} (text length: {len(total_text.strip())})")
    return is_scanned


def parse_with_pymupdf4llm(pdf_path: str, progress_callback=None) -> str:
    import pymupdf4llm
    logger.info(f"Parsing with PyMuPDF4LLM: {pdf_path}")
    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    doc.close()

    # Batch pages and cap vector-graphics table detection so complex charts don't stall parsing
    # (charts & diagrams are separately extracted and analyzed by visual_extractor).
    batch_size = 4
    parts = []
    for start in range(0, max(1, total_pages), batch_size):
        batch = list(range(start, min(total_pages, start + batch_size)))
        if progress_callback:
            progress_callback(start, max(1, total_pages), f"Parsing pages {batch[0] + 1}-{batch[-1] + 1}/{total_pages}...")
        try:
            page_items = pymupdf4llm.to_markdown(
                pdf_path,
                pages=batch,
                graphics_limit=4000,
                use_ocr=False,
                page_chunks=True,
            )
            batch_md = "\n\n".join(
                f"[Page {item.get('metadata', {}).get('page_number') or (batch[idx] + 1)}]\n{item.get('text', '').strip()}"
                for idx, item in enumerate(page_items)
                if isinstance(item, dict)
            )
        except Exception as exc:
            logger.warning(f"PyMuPDF4LLM batch fallback on pages {batch}: {exc}")
            chunk_md = pymupdf4llm.to_markdown(pdf_path, pages=batch)
            batch_md = f"[Page {batch[0] + 1}]\n{chunk_md}"
        parts.append(batch_md)
        if progress_callback:
            progress_callback(batch[-1] + 1, max(1, total_pages), f"Parsed {batch[-1] + 1}/{total_pages} pages")

    md = "\n\n".join(parts)
    logger.info(f"Extracted {len(md)} characters")
    return md


def parse_with_ocr(pdf_path: str, progress_callback=None) -> str:
    logger.info(f"Parsing with OCR: {pdf_path}")
    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    full_text = []
    for page_num, page in enumerate(doc):
        if progress_callback:
            progress_callback(page_num, max(1, total_pages), f"OCR page {page_num + 1}/{total_pages}...")
        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        full_text.append(f"[Page {page_num+1}]\n## Page {page_num+1}\n\n{pytesseract.image_to_string(img)}")
        logger.info(f"OCR done page {page_num+1}")
        if progress_callback:
            progress_callback(page_num + 1, max(1, total_pages), f"OCR done page {page_num + 1}/{total_pages}")
    doc.close()
    return "\n\n".join(full_text)


def parse_pdf(pdf_path: str, progress_callback=None) -> dict:
    if not validate_pdf(pdf_path):
        raise ValueError(f"Invalid or corrupted PDF: {pdf_path}")

    filename = os.path.basename(pdf_path)
    logger.info(f"Starting parse: {filename}")

    if is_scanned_pdf(pdf_path):
        content, method = parse_with_ocr(pdf_path, progress_callback=progress_callback), "ocr"
    else:
        content, method = parse_with_pymupdf4llm(pdf_path, progress_callback=progress_callback), "pymupdf4llm"

    return {
        "filename": filename,
        "filepath": pdf_path,
        "content": content,
        "method": method,
        "char_count": len(content)
    }


def parse_pdf_cached(pdf_path: str, progress_callback=None) -> dict:
    cache_path = pdf_path + ".cache.json"
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if "[Page " in cached.get("content", ""):
                logger.info(f"Cache hit: {cache_path}")
                if progress_callback:
                    progress_callback(1, 1, "Loaded parsed text from cache")
                return cached
            logger.info(f"Upgrading legacy cache without page markers: {cache_path}")
        except Exception as exc:
            logger.warning(f"Ignoring unreadable parse cache ({exc})")
    result = parse_pdf(pdf_path, progress_callback=progress_callback)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    logger.info(f"Cached to: {cache_path}")
    return result


def parse_text_file(file_path: str, progress_callback=None) -> str:
    """Parse TXT, Markdown, or JSON documents with page marker."""
    if progress_callback:
        progress_callback(0, 1, f"Reading {os.path.basename(file_path)}...")
    raw = _read_text_with_fallback(file_path)
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".json":
        try:
            raw = json.dumps(json.loads(raw), indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            pass
    if progress_callback:
        progress_callback(1, 1, "Text parsing complete")
    return f"[Page 1]\n{raw.strip()}"


def parse_csv_file(file_path: str, progress_callback=None) -> str:
    """Parse CSV into a structured Markdown pipe table under [Page 1]."""
    filename = os.path.basename(file_path)
    if progress_callback:
        progress_callback(0, 1, f"Parsing CSV {filename}...")
    raw = _read_text_with_fallback(file_path)
    reader = csv.reader(raw.splitlines())
    rows = [row for row in reader]
    table_md = _rows_to_markdown_table(rows)
    if progress_callback:
        progress_callback(1, 1, f"Parsed {max(0, len(rows) - 1)} CSV row(s)")
    title = os.path.splitext(filename)[0]
    return f"[Page 1]\n## Table: {title}\n\n{table_md}" if table_md else f"[Page 1]\nEmpty CSV: {filename}"


def parse_xlsx_file(file_path: str, progress_callback=None) -> str:
    """Parse Excel workbooks (.xlsx/.xlsm) sheet-by-sheet into Markdown tables."""
    import openpyxl

    filename = os.path.basename(file_path)
    wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
    try:
        sheet_names = list(wb.sheetnames)
        total = max(1, len(sheet_names))
        parts = []
        for idx, sname in enumerate(sheet_names, start=1):
            if progress_callback:
                progress_callback(idx - 1, total, f"Parsing sheet {idx}/{total}: {sname}...")
            ws = wb[sname]
            rows = [[cell for cell in row] for row in ws.iter_rows(values_only=True)]
            table_md = _rows_to_markdown_table(rows)
            if table_md:
                parts.append(f"[Page {idx}]\n## Sheet: {sname}\n\n{table_md}")
            if progress_callback:
                progress_callback(idx, total, f"Parsed sheet {sname}")
    finally:
        wb.close()

    return "\n\n".join(parts) if parts else f"[Page 1]\nEmpty workbook: {filename}"


def parse_docx_file(file_path: str, progress_callback=None) -> str:
    """Parse Word (.docx) paragraphs, headings, and tables in document order."""
    import docx
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    filename = os.path.basename(file_path)
    if progress_callback:
        progress_callback(0, 1, f"Parsing Word document {filename}...")
    doc = docx.Document(file_path)
    blocks = []
    heading_map = {"Heading 1": "#", "Heading 2": "##", "Heading 3": "###", "Title": "#"}

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            txt = para.text.strip()
            if not txt:
                continue
            style_name = para.style.name if para.style else ""
            prefix = heading_map.get(style_name, "")
            blocks.append(f"{prefix} {txt}".strip() if prefix else txt)
        elif isinstance(child, CT_Tbl):
            tbl = Table(child, doc)
            rows = [[cell.text.strip() for cell in row.cells] for row in tbl.rows]
            md_tbl = _rows_to_markdown_table(rows)
            if md_tbl:
                blocks.append(md_tbl)

    if progress_callback:
        progress_callback(1, 1, f"Parsed {filename}")
    body = "\n\n".join(blocks)
    return f"[Page 1]\n{body}" if body else f"[Page 1]\nEmpty Word document: {filename}"


def parse_image_file(file_path: str, progress_callback=None) -> str:
    """Extract readable OCR text from standalone image uploads (visual VLM runs in step 2)."""
    filename = os.path.basename(file_path)
    if progress_callback:
        progress_callback(0, 1, f"Scanning image {filename}...")
    with Image.open(file_path) as img:
        rgb = img.convert("RGB") if img.mode != "RGB" else img
        try:
            ocr_txt = pytesseract.image_to_string(rgb).strip()
        except Exception as exc:
            logger.warning(f"Image OCR warning on {filename}: {exc}")
            ocr_txt = ""
    if progress_callback:
        progress_callback(1, 1, f"Scanned image {filename}")
    title = os.path.splitext(filename)[0]
    return f"[Page 1]\n## Image: {title}\n\n{ocr_txt or 'Visual image uploaded for analysis.'}"


_PARSER_REGISTRY = {
    ".docx": (parse_docx_file, "python-docx"),
    ".xlsx": (parse_xlsx_file, "openpyxl"),
    ".xlsm": (parse_xlsx_file, "openpyxl"),
    ".csv": (parse_csv_file, "csv"),
    ".txt": (parse_text_file, "text"),
    ".md": (parse_text_file, "markdown"),
    ".markdown": (parse_text_file, "markdown"),
    ".json": (parse_text_file, "json"),
    ".png": (parse_image_file, "image"),
    ".jpg": (parse_image_file, "image"),
    ".jpeg": (parse_image_file, "image"),
    ".webp": (parse_image_file, "image"),
}


def parse_document(file_path: str, progress_callback=None) -> dict:
    """Dispatch document parsing across all supported file extensions."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return parse_pdf(file_path, progress_callback=progress_callback)
    entry = _PARSER_REGISTRY.get(ext)
    if not entry:
        raise ValueError(f"Unsupported file format: {ext or 'unknown'}")
    parser_fn, method = entry
    filename = os.path.basename(file_path)
    logger.info(f"Starting multi-format parse ({method}): {filename}")
    content = parser_fn(file_path, progress_callback=progress_callback)
    return {
        "filename": filename,
        "filepath": file_path,
        "content": content,
        "method": method,
        "char_count": len(content),
    }


def parse_document_cached(file_path: str, progress_callback=None) -> dict:
    """Parse any supported document with JSON parse caching."""
    cache_path = file_path + ".cache.json"
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if "[Page " in cached.get("content", ""):
                logger.info(f"Cache hit: {cache_path}")
                if progress_callback:
                    progress_callback(1, 1, "Loaded parsed text from cache")
                return cached
        except Exception as exc:
            logger.warning(f"Ignoring unreadable parse cache ({exc})")

    result = parse_document(file_path, progress_callback=progress_callback)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    logger.info(f"Cached to: {cache_path}")
    return result
