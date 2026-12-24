import sys, os, re, sqlite3
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loguru import logger
from groq import Groq
from dotenv import load_dotenv
from config import LOG_DIR
import collections

load_dotenv()
logger.add(os.path.join(LOG_DIR, "table_extractor.log"), rotation="10 MB")

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "vectorstore", "tables.db")
YEAR_PATTERN = re.compile(r'\b(?:19|20)\d{2}\b')

# Matches "NUM · 10^EXP" / "NUM x 10^EXP" / "NUM × 10^EXP" style scientific
# notation, AFTER clean_cell() has converted any <sup>EXP</sup> into ^EXP.
# Accepts optional spaces around the multiplication symbol and around ^.
SCI_NOTATION_PATTERN = re.compile(
    r'^(-?\d+\.?\d*)\s*[·×xX*]\s*10\s*\^\s*(-?\d+)$'
)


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
    val = val.strip()
    if not val or val in ("-", "—", ""):
        return None

    # Scientific notation (e.g. "3.3·10^18" after clean_cell converts the
    # original <sup>18</sup> into ^18). Checked before the generic $/,
    # stripping below, since "·" and "^" aren't valid in a plain float.
    sci_match = SCI_NOTATION_PATTERN.match(val)
    if sci_match:
        try:
            mantissa = float(sci_match.group(1))
            exponent = int(sci_match.group(2))
            return mantissa * (10 ** exponent)
        except (ValueError, OverflowError):
            return None

    val = val.replace("$", "").replace(",", "").replace(" ", "")
    if not val or val in ("-", "—", ""):
        return None
    is_percentage = val.endswith("%")
    if is_percentage:
        val = val[:-1]
    if val.startswith("(") and val.endswith(")"):
        try:
            num = -float(val[1:-1])
            return num
        except ValueError:
            return None
    try:
        num = float(val)
        if is_percentage:
            return num
        if num < 100 and len(val) <= 3:
            return None
        return num
    except ValueError:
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
    # Convert <sup>EXP</sup> into "^EXP" BEFORE stripping tags, so exponent
    # semantics survive (e.g. "10<sup>18</sup>" -> "10^18" instead of the
    # tags being dropped and "10" + "18" silently concatenating into the
    # nonsensical "1018").
    val = re.sub(r'<sup>\s*(.*?)\s*</sup>', r'^\1', val, flags=re.IGNORECASE)
    val = re.sub(r'<br\s*/?>', ' ', val)
    val = re.sub(r'\*+', '', val)
    # Markdown italic underscores (e.g. "_._3_") survive if not stripped,
    # and silently break float parsing downstream via a bare except.
    val = re.sub(r'_+', '', val)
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


def merge_scientific_fragments(row: list) -> list:
    """
    Some PDF-to-markdown conversions fragment a single scientific-notation
    number across two adjacent table cells — e.g. "3.3·10^18" ends up as
    one cell "3.3·" (mantissa + multiplication symbol, no valid number on
    its own) immediately followed by a cell "10^18" (a bare exponent with
    no mantissa). Neither cell parses correctly alone.

    This detects that specific pattern — a cell ending in a bare ·/×/x
    with nothing after it, followed by a cell matching exactly "10^N" —
    and merges them into one combined value in the first cell's position,
    setting the second cell to "" rather than removing it. Blanking
    instead of deleting keeps the row's cell count unchanged, so column
    alignment with the header row is preserved and the existing
    len(row) != len(normalized_headers) guard doesn't misfire on a row
    this function has legitimately shortened in content but not in length.
    """
    merged = list(row)
    frag_end_pattern = re.compile(r'[·×xX]\s*$')
    exp_only_pattern = re.compile(r'^10\s*\^\s*-?\d+$')

    for i in range(len(merged) - 1):
        cell = merged[i].strip()
        nxt = merged[i + 1].strip()
        if cell and frag_end_pattern.search(cell) and exp_only_pattern.match(nxt):
            merged[i] = f"{cell}{nxt}"
            merged[i + 1] = ""

    return merged


def _row_has_numeric(row: list) -> bool:
    """
    True if any cell (besides the row label) looks like it contains a
    number — used only to distinguish a real data row from a header
    continuation line, NOT to validate that the value is fully parseable.

    Deliberately a loose regex check (any digit present) rather than
    requiring clean_number() to succeed: a genuine data row like
    "Products | 36.8% | 37.2% | 36.5%" fails clean_number() today (no %
    support), which would make it indistinguishable from an actual header
    row like "| EN-DE | EN-FR |" if this used clean_number() as the test —
    silently merging real data away as if it were a header line. Checking
    for a bare digit is enough to tell "header text" (no digits at all)
    apart from "data, in whatever numeric format" (contains digits),
    without depending on every numeric format clean_number() happens to
    support yet.
    """
    return any(re.search(r'\d', c) for c in row[1:])


def merge_multirow_header(headers: list, rows: list) -> tuple:
    """
    Academic-paper-style tables often spread a spanning column group across
    multiple header lines, e.g.:

        | | BLEU | Training Cost (FLOPs) |
        | Model | | | |
        | | EN-DE | EN-FR | EN-DE | EN-FR |
        | ByteNet | 23.75 | ... |

    parse_markdown_table() only treats the first line as headers, so the
    later header-only lines ("Model", "EN-DE/EN-FR") get misread as data
    rows (mostly empty, silently skipped) — and every real data row ends up
    bound to the wrong, fragmented top-level header instead of the more
    specific sub-column header.

    This merges any leading rows that contain NO numeric values (a strong
    signal they're header continuations, not data) into a single combined
    header, concatenating non-empty text per column position. Stops at the
    first row containing at least one real numeric value, which is treated
    as the actual start of the data.
    """
    merged = list(headers)
    remaining = list(rows)
    skip_words = {"model", "metric"}

    while remaining and not _row_has_numeric(remaining[0]):
        extra = remaining.pop(0)
        for i in range(min(len(merged), len(extra))):
            extra_text = extra[i].strip()
            if not extra_text or extra_text.lower() in skip_words:
                continue
            merged[i] = f"{merged[i]} {extra_text}".strip() if merged[i] else extra_text

    return merged, remaining


def extract_tables(parsed_doc: dict, collection_name: str, clear_existing: bool = True) -> int:
    content = parsed_doc["content"]
    lines = content.split("\n")
    stored = 0
    skipped = 0
    conn = get_db()

    if clear_existing:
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
    current_page = 1
    table_start_page = 1
    page_re = re.compile(r"(?:\[Page\s+(\d+)\]|^##\s+Page\s+(\d+)\b)", re.IGNORECASE)

    for i, line in enumerate(lines):
        pm = page_re.search(line)
        if pm:
            current_page = int(pm.group(1) or pm.group(2))
        if line.strip().startswith("|"):
            if not in_table:
                context_before = lines[max(0, i - 20):i]
                table_start_page = current_page
                in_table = True
            current_table.append(line)
        else:
            if in_table and current_table:
                context_after = lines[i:min(len(lines), i + 6)]
                table_blocks.append({
                    "lines": current_table.copy(),
                    "context_before": context_before,
                    "context_after": context_after,
                    "context": "\n".join(context_before + context_after),
                    "page_num": table_start_page,
                })
                current_table = []
                in_table = False

    if in_table and current_table:
        table_blocks.append({
            "lines": current_table.copy(),
            "context_before": context_before,
            "context_after": [],
            "context": "\n".join(context_before),
            "page_num": table_start_page,
        })

    cap_re = re.compile(r"^(?:\*\*|__|\*)?(?:Table|Exhibit|Schedule)\s*\d*\s*[:.\-]", re.IGNORECASE)

    for block in table_blocks:
        table_text = "\n".join(block["lines"])
        context = block["context"]
        unit = detect_unit(context)
        page_num = block.get("page_num", 1)

        table_name = ""
        # Check explicit table captions immediately below (academic papers) or above (financial filings).
        for cand_line in block.get("context_after", []) + list(reversed(block.get("context_before", []))):
            c_clean = cand_line.strip().lstrip("#").strip()
            if cap_re.match(c_clean):
                table_name = c_clean[:120]
                break
        if not table_name:
            for line in reversed(context.split("\n")):
                line = line.strip().lstrip("#").strip()
                if line and not line.startswith("[Page "):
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

        # Merge any additional header-only lines (spanning group headers,
        # sub-column headers) that parse_markdown_table() would otherwise
        # misread as near-empty data rows. See merge_multirow_header().
        headers, rows = merge_multirow_header(headers, rows)
        if not rows:
            continue

        normalized_headers = normalize_headers(headers, context, table_text, doc_years)

        for row in rows:
            if not row or len(row) < 2:
                continue
            row_label = row[0].strip()
            if not row_label or row_label in headers or re.match(r'^[-|]+$', row_label):
                continue

            row = merge_scientific_fragments(row)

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
""",                 (collection_name, table_name, row_label, header, value, numeric, unit, f"[Page {page_num}] " + context[:180]))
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
            model="openai/gpt-oss-120b",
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

    # Layer 0 — Explicit Table N lookup (e.g. "Explain Table 7")
    table_nums = re.findall(r"\btable\s*[-.:#]?\s*(\d+)\b", question.lower())
    if table_nums:
        for tnum in table_nums:
            like_pat = f"%table {tnum}%"
            rows = conn.execute("""
                SELECT row_label, col_label, value, numeric_value, unit, table_name
                FROM financial_data
                WHERE collection_name = ?
                AND (LOWER(table_name) LIKE ? OR LOWER(page_context) LIKE ?)
                LIMIT 30
            """, (collection_name, like_pat, like_pat)).fetchall()
            results = dedup(results, format_rows(rows))
        if results:
            conn.close()
            logger.info(f"SQLite Table {table_nums} lookup for '{question}': {len(results)} rows found")
            return results[:30]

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