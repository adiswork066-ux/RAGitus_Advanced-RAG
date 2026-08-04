import sys, os
sys.path.insert(0, r"C:\advanced-rag")

from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import CHUNK_SIZE, CHUNK_OVERLAP
import re


def protect_tables(content: str) -> str:
    lines = content.split("\n")
    result, in_table = [], False
    for line in lines:
        if line.strip().startswith("|"):
            in_table = True
            cleaned = re.sub(r'\s{2,}', ' ', line)
            result.append(cleaned)
        else:
            if in_table:
                result.append("<!--table-end-->")
                in_table = False
            result.append(line)
    return "\n".join(result)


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

    # Start with metadata chunks — always included
    chunks = extract_metadata_chunk(parsed_doc)

    # Add semantic chunks
    chunks += [
        {
            "chunk_id": f"{parsed_doc['filename']}__chunk_{i}",
            "filename": parsed_doc["filename"],
            "filepath": parsed_doc["filepath"],
            "chunk_index": i,
            "text": chunk.strip(),
            "parse_method": parsed_doc["method"]
        }
        for i, chunk in enumerate(raw_chunks)
    ]

    return chunks