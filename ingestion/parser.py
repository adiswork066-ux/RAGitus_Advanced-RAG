import sys, os
sys.path.insert(0, r"C:\advanced-rag")

import re, fitz, json, pytesseract
from PIL import Image
from loguru import logger
from config import LOG_DIR

logger.add(os.path.join(LOG_DIR, "parser.log"), rotation="10 MB")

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


def parse_with_pymupdf4llm(pdf_path: str) -> str:
    import pymupdf4llm
    logger.info(f"Parsing with PyMuPDF4LLM: {pdf_path}")
    md = pymupdf4llm.to_markdown(pdf_path)
    logger.info(f"Extracted {len(md)} characters")
    return md


def parse_with_ocr(pdf_path: str) -> str:
    logger.info(f"Parsing with OCR: {pdf_path}")
    doc = fitz.open(pdf_path)
    full_text = []
    for page_num, page in enumerate(doc):
        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        full_text.append(f"## Page {page_num+1}\n\n{pytesseract.image_to_string(img)}")
        logger.info(f"OCR done page {page_num+1}")
    doc.close()
    return "\n\n".join(full_text)


def parse_pdf(pdf_path: str) -> dict:
    if not validate_pdf(pdf_path):
        raise ValueError(f"Invalid or corrupted PDF: {pdf_path}")

    filename = os.path.basename(pdf_path)
    logger.info(f"Starting parse: {filename}")

    if is_scanned_pdf(pdf_path):
        content, method = parse_with_ocr(pdf_path), "ocr"
    else:
        content, method = parse_with_pymupdf4llm(pdf_path), "pymupdf4llm"

    return {
        "filename": filename,
        "filepath": pdf_path,
        "content": content,
        "method": method,
        "char_count": len(content)
    }


def parse_pdf_cached(pdf_path: str) -> dict:
    cache_path = pdf_path + ".cache.json"
    if os.path.exists(cache_path):
        logger.info(f"Cache hit: {cache_path}")
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)
    result = parse_pdf(pdf_path)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    logger.info(f"Cached to: {cache_path}")
    return result
