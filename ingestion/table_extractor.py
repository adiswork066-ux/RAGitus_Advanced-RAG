import sys, os, re, sqlite3
sys.path.insert(0, r"C:\advanced-rag")

from loguru import logger
from groq import Groq
from dotenv import load_dotenv
from config import LOG_DIR
import collections

load_dotenv()
logger.add(os.path.join(LOG_DIR, "table_extractor.log"), rotation="10 MB")

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "vectorstore", "tables.db")
YEAR_PATTERN = re.compile(r'\b(?:19|20)\d{2}\b')


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
    CREATE TABLE IF NOT EXISTS financial_data (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        collection_name TEXT,
        table_name TEXT,
        row_label TEXT,
        col_label TEXT,
        value TEXT,
        numeric_value REAL,
        unit TEXT,
        page_context TEXT,
        UNIQUE(collection_name, row_label, col_label, value)
    )
""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_collection ON financial_data(collection_name)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_metric ON financial_data(row_label)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_col ON financial_data(col_label)")
    conn.commit()
    return conn


def clean_number(val: str):
    import re
    # strip HTML tags and <br> before parsing
    val = re.sub(r'<[^>]+>', '', val)
    val = val.strip().replace("$", "").replace(",", "").replace(" ", "")
    if not val or val in ("-", "—", ""):
        return None
    if val.startswith("(") and val.endswith(")"):
        try:
            return -float(val[1:-1])
        except:
            return None
    try:
        num = float(val)
        if num < 100 and len(val) <= 3:
            return None
        return num
    except:
        return None


def detect_unit(context: str) -> str:
    context = context.lower()
    if "in billions" in context: return "billions"
    if "in millions" in context: return "millions"
    if "in thousands" in context: return "thousands"
    if "in lakhs" in context or "in lakh" in context: return "lakhs"
    if "in crores" in context or "in crore" in context: return "crores"
    return "unknown"


def detect_year_from_header(header: str):
    match = YEAR_PATTERN.search(header)
    return match.group() if match else None


def normalize_headers(headers: list, context: str, table_text: str = "", doc_years: list = []) -> list:
    # Clean markdown from headers first
    cleaned = [clean_cell(h) for h in headers]

    years_found = [detect_year_from_header(h) for h in cleaned]

    if not any(years_found):
        combined = context + "\n" + table_text
        local_years = sorted(
            set(y for y in YEAR_PATTERN.findall(combined) if 2000 <= int(y) <= 2030),
            reverse=True
        )
        valid_years = local_years if local_years else doc_years
        normalized = []
        year_idx = 0
        for i, h in enumerate(cleaned):
            if i == 0:
                normalized.append(h)
            elif year_idx < len(valid_years):
                normalized.append(valid_years[year_idx])
                year_idx += 1
            else:
                normalized.append(h)
        return normalized

    # Replace None with original, keep found years
    return [y if y else h for y, h in zip(years_found, cleaned)]


def clean_cell(val: str) -> str:
    import re
    val = re.sub(r'<br\s*/?>', ' ', val)
    val = re.sub(r'\*+', '', val)
    val = re.sub(r'<[^>]+>', '', val)
    val = re.sub(r'\s+', ' ', val).strip()
    return val


def parse_markdown_table(table_text: str):
    lines = [l.strip() for l in table_text.strip().split("\n")
             if l.strip() and not l.strip().startswith("|--")
             and not re.match(r'^\|[-| ]+\|$', l.strip())]
    if not lines:
        return [], []

    def split_row(line: str) -> list:
        cells = line.split("|")
        # Only drop the artifact empty strings produced by leading/trailing
        # pipes (a markdown row like "| a | b | c |" splits into
        # ["", "a", "b", "c", ""]). Never drop empty cells that occur
        # BETWEEN pipes — those are real blank/dash values, and dropping
        # them shifts every later column out of alignment with its header.
        if cells and cells[0].strip() == "":
            cells = cells[1:]
        if cells and cells[-1].strip() == "":
            cells = cells[:-1]
        return [clean_cell(c) for c in cells]

    headers = split_row(lines[0])
    rows = []
    for line in lines[1:]:
        cells = split_row(line)
        if cells:
            rows.append(cells)
    return headers, rows


def extract_tables(parsed_doc: dict, collection_name: str) -> int:
    content = parsed_doc["content"]
    lines = content.split("\n")
    stored = 0
    skipped = 0
    conn = get_db()

    conn.execute("DELETE FROM financial_data WHERE collection_name = ?", (collection_name,))
    conn.commit()

    # Pre-scan — use most frequent year as primary fiscal year
    all_years_found = YEAR_PATTERN.findall(content)
    year_counts = collections.Counter(y for y in all_years_found if 2000 <= int(y) <= 2030)
    top_years = [y for y, _ in year_counts.most_common(10)]
    primary = int(top_years[0]) if top_years else 2025
    doc_years = [str(primary), str(primary - 1), str(primary - 2)]
    logger.info(f"Document fiscal years: {doc_years}")

    table_blocks = []
    current_table = []
    context_before = []
    in_table = False

    for i, line in enumerate(lines):
        if line.strip().startswith("|"):
            if not in_table:
                context_before = lines[max(0, i - 20):i]
                in_table = True
            current_table.append(line)
        else:
            if in_table and current_table:
                context_after = lines[i:min(len(lines), i + 5)]
                table_blocks.append({
                    "lines": current_table.copy(),
                    "context": "\n".join(context_before + context_after)
                })
                current_table = []
                in_table = False

    if in_table and current_table:
        table_blocks.append({
            "lines": current_table.copy(),
            "context": "\n".join(context_before)
        })

    for block in table_blocks:
        table_text = "\n".join(block["lines"])
        context = block["context"]
        unit = detect_unit(context)

        table_name = ""
        for line in reversed(context.split("\n")):
            line = line.strip().lstrip("#").strip()
            if line:
                table_name = line[:100]
                break

        headers, rows = parse_markdown_table(table_text)
        if not headers or not rows:
            continue

        # If first data row contains years, treat it as real headers
        first_row_years = [detect_year_from_header(str(c)) for c in rows[0]]
        if any(first_row_years) and not any(detect_year_from_header(h) for h in headers):
            headers = [headers[0]] + list(rows[0])
            rows = rows[1:]
            if not rows:
                continue

        normalized_headers = normalize_headers(headers, context, table_text, doc_years)

        for row in rows:
            if not row or len(row) < 2:
                continue
            row_label = row[0].strip()
            if not row_label or row_label in headers or re.match(r'^[-|]+$', row_label):
                continue

            # Guard against desynced rows: if a row doesn't have the same
            # number of cells as the header, something upstream (markdown
            # conversion, a stray pipe, a merged cell) has broken column
            # alignment for this specific row. Writing it anyway silently
            # binds the wrong values to the wrong column labels — skip and
            # log instead so bad data never reaches the database.
            if len(row) != len(normalized_headers):
                skipped += 1
                logger.warning(
                    f"Skipping row due to column mismatch in table '{table_name}' "
                    f"(collection={collection_name}): row_label='{row_label}' "
                    f"row_len={len(row)} header_len={len(normalized_headers)} "
                    f"row={row} headers={normalized_headers}"
                )
                continue

            for j, header in enumerate(normalized_headers[1:], 1):
                if j >= len(row):
                    continue
                value = row[j].strip()
                if not value or value in ("-", "—", ""):
                    continue
                numeric = clean_number(value)

                conn.execute("""
                    INSERT OR IGNORE INTO financial_data
                    (collection_name, table_name, row_label, col_label, value, numeric_value, unit, page_context)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
""",                 (collection_name, table_name, row_label, header, value, numeric, unit, context[:200]))
                stored += 1

    conn.commit()
    conn.close()
    logger.info(f"Extracted {stored} table rows from {collection_name} ({skipped} rows skipped due to column mismatch)")
    return stored


def extract_metric_name(question: str) -> list:
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    prompt = f"""You are a financial document expert.
Extract the exact financial metric name(s) being asked about in this question.
Return ONLY a comma-separated list of metric names as they would appear in a financial statement.
Examples:
- "What was the net profit?" → "net income, profit after tax"
- "How much tax did Apple pay?" → "provision for income taxes, income tax expense"
- "What were total assets?" → "total assets"
- "What was iPhone revenue?" → "iPhone, iPhone net sales"
- "What is EPS?" → "earnings per share, basic, diluted"
- "What was the effective tax rate?" → "provision for income taxes, income before provision for income taxes"
- "What was gross margin?" → "gross margin, gross profit"
- "What was operating margin?" → "operating income, net sales, total net sales"

Question: "{question}"
Return ONLY the metric names, nothing else."""
    try:
        res = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=50
        )
        raw = res.choices[0].message.content.strip()
        return [m.strip().lower() for m in raw.split(",") if m.strip()]
    except Exception as e:
        logger.warning(f"extract_metric_name failed for question '{question}': {e}")
        return []


def query_table(question: str, collection_name: str) -> list:
    conn = get_db()

    def format_rows(rows) -> list:
        return [
            {"row_label": r[0], "col_label": r[1], "value": r[2],
             "numeric_value": r[3], "unit": r[4], "table_name": r[5]}
            for r in rows
        ]

    def dedup(existing: list, new: list) -> list:
        seen = {r["row_label"] + r["col_label"] for r in existing}
        return existing + [r for r in new if r["row_label"] + r["col_label"] not in seen]

    stop_words = {"what","was","is","the","in","of","for","a","an","how","much",
                  "total","did","does","were","are","tell","me","give","show","find",
                  "apple","which","had","compare","between","vs","and","or","by",
                  "year","2025","2024","2023","during","per","from"}
    keywords = [w for w in re.findall(r'\b[a-zA-Z]+\b', question.lower())
                if w not in stop_words and len(w) > 3]

    results = []

    # Layer 1 — exact phrase match on row_label (highest precision)
    if len(keywords) >= 2:
        # require ALL keywords to appear in row_label
        conditions = " AND ".join([f"LOWER(row_label) LIKE ?" for _ in keywords])
        params = [f"%{k}%" for k in keywords] + [collection_name]
        rows = conn.execute(f"""
            SELECT row_label, col_label, value, numeric_value, unit, table_name
            FROM financial_data
            WHERE ({conditions}) AND collection_name = ?
            AND numeric_value IS NOT NULL
            ORDER BY col_label DESC
            LIMIT 20
        """, params).fetchall()
        results = format_rows(rows)

    # Layer 2 — if no exact match, try ANY keyword but longer words only
    if not results:
        long_keywords = [k for k in keywords if len(k) > 5]
        if long_keywords:
            conditions = " OR ".join([f"LOWER(row_label) LIKE ?" for _ in long_keywords])
            params = [f"%{k}%" for k in long_keywords] + [collection_name]
            rows = conn.execute(f"""
                SELECT row_label, col_label, value, numeric_value, unit, table_name
                FROM financial_data
                WHERE ({conditions}) AND collection_name = ?
                AND numeric_value IS NOT NULL
                ORDER BY col_label DESC
                LIMIT 20
            """, params).fetchall()
            results = format_rows(rows)

    # Layer 3 — pull related rows from same table
    if results:
        top_tables = list({r["table_name"] for r in results[:3]})
        placeholders = ",".join(["?" for _ in top_tables])
        related = conn.execute(f"""
            SELECT row_label, col_label, value, numeric_value, unit, table_name
            FROM financial_data
            WHERE collection_name = ?
            AND table_name IN ({placeholders})
            AND numeric_value IS NOT NULL
            LIMIT 15
        """, [collection_name] + top_tables).fetchall()
        results = dedup(results, format_rows(related))

    # Layer 4 — always inject Change% for growth questions
    growth_triggers = ["growth", "grew", "increase", "decrease", "change",
                       "highest", "lowest", "fastest", "slowest", "most", "least"]
    if any(t in question.lower() for t in growth_triggers):
        change_rows = conn.execute("""
            SELECT row_label, col_label, value, numeric_value, unit, table_name
            FROM financial_data
            WHERE collection_name = ? AND col_label = 'Change'
        """, (collection_name,)).fetchall()
        results = dedup(results, format_rows(change_rows))

    conn.close()
    logger.info(f"SQLite lookup for '{question}': {len(results)} rows found")
    return results[:25]

    def format_rows(rows) -> list:
        return [
            {"row_label": r[0], "col_label": r[1], "value": r[2],
             "numeric_value": r[3], "unit": r[4], "table_name": r[5]}
            for r in rows
        ]

    metric_terms = extract_metric_name(question)
    rows = search_ranked(metric_terms) if metric_terms else []
    if rows:
        conn.close()
        logger.info(f"SQLite lookup for '{question}': {len(rows)} rows found (metric-term match)")
        return format_rows(rows)

    # Expanded stopwords: the original list let generic financial-report
    # connector words like "change", "growth", "percentage", "expressed"
    # through, which matched unrelated rows (e.g. "Change in fair value of
    # derivative instruments") and crowded out the actually relevant rows
    # once results were capped at LIMIT 20.
    stop_words = {
        "what", "was", "is", "the", "in", "of", "for", "a", "an", "how", "much",
        "total", "did", "does", "were", "are", "tell", "me", "give", "show",
        "find", "year", "fiscal", "apple", "company", "based", "between",
        "change", "changed", "compared", "comparison", "relative", "respective",
        "respectively", "expressed", "absolute", "dollars", "percentage",
        "percent", "factors", "contributed", "contribute", "primary", "driver",
        "significantly", "growth", "increase", "increased", "decrease", "decreased",
        "2025", "2024", "2023", "2022", "2021",
    }
    direct_terms = [w for w in re.findall(r'\b[a-zA-Z]+\b', question.lower())
                    if w not in stop_words and len(w) > 3]

    rows = search_ranked(direct_terms) if direct_terms else []
    if rows:
        conn.close()
        logger.info(f"SQLite lookup for '{question}': {len(rows)} rows found (keyword match)")
        return format_rows(rows)

    rows = search_ranked(direct_terms[:2], limit=10) if direct_terms else []
    conn.close()
    logger.info(f"SQLite lookup for '{question}': {len(rows)} rows found (narrow fallback)")
    return format_rows(rows)


if __name__ == "__main__":
    import json
    from config import PDF_DIR

    test_files = [f for f in os.listdir(PDF_DIR) if f.endswith(".cache.json")]
    if not test_files:
        print("No cached PDFs found")
        exit()

    cache_path = os.path.join(PDF_DIR, test_files[0])
    with open(cache_path, "r", encoding="utf-8") as f:
        parsed = json.load(f)

    collection_name = test_files[0].replace(".pdf.cache.json", "").replace(" ", "_").lower().strip("_-")
    print(f"Extracting tables from: {collection_name}")

    stored = extract_tables(parsed, collection_name)
    print(f"Stored {stored} table rows")

    results = query_table("net income 2025", collection_name)
    print(f"\nQuery: 'net income 2025'")
    for r in results[:5]:
        print(f"  {r['row_label']} | {r['col_label']} | {r['value']} ({r['unit']})")