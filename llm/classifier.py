import sys, os, re
sys.path.insert(0, r"C:\advanced-rag")

from groq import Groq
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Always unstructured — these never need SQLite
UNSTRUCTURED_PATTERNS = [
    r'\b(address|location|headquarter|office)\b',
    r'\b(phone|telephone|contact|email)\b',
    r'\b(auditor|audit firm|signed by|certif)\b',
    r'\b(exchange|listed|trading symbol|ticker|nasdaq|nyse)\b',
    r'\b(incorporated|jurisdiction|founded|established)\b',
    r'\b(risk factor|risk|challenge|threat)\b',
    r'\b(service|product|offering|solution)\b',
    r'\b(strategy|plan|initiative|objective)\b',
    r'\b(employee|staff|headcount|workforce)\b',
    r'\b(describe|explain|what is|who is|who are|what are)\b',
    r'\b(history|background|overview|summary)\b',
    r'\b(isin|cusip|par value|class of stock)\b',
]

# Always structured — these always need SQLite
STRUCTURED_PATTERNS = [
    r'\b(revenue|net sales|total sales)\b',
    r'\b(net income|net profit|profit after tax)\b',
    r'\b(gross profit|operating profit|operating income)\b',
    r'\b(total assets|current assets|non.current assets)\b',
    r'\b(total liabilities|current liabilities)\b',
    r'\b(equity|shareholders equity)\b',
    r'\b(eps|earnings per share)\b',
    r'\b(tax|provision for income)\b',
    r'\b(cash|cash equivalents|cash flow)\b',
    r'\b(debt|borrowing|term debt)\b',
    r'\b(dividend|payout)\b',
    r'\b(margin|ratio|percentage|growth rate)\b',
    r'\b(how much|how many|what was the|what were the|what is the total)\b.*\b(amount|figure|number|value)\b',
]

# Hybrid triggers — needs both
HYBRID_PATTERNS = [
    r'\b(why|reason|cause|because|drove|led to)\b.*\b(revenue|profit|income|sales|growth)\b',
    r'\b(revenue|profit|income|sales)\b.*\b(why|reason|cause|because|drove)\b',
    r'\b(compare|comparison|versus|vs|difference between)\b',
    r'\b(how did|what drove|what caused)\b',
    r'\b(highest|lowest|most|least|fastest|slowest)\b.*\b(growth|increase|decrease|segment|region)\b',
    r'\b(which|what).*(segment|region|category|product).*\b(grew|declined|increased|decreased|highest|lowest)\b',
]


def classify_query(question: str) -> str:
    q = question.lower()

    # Rule-based first — fast and reliable
    for pattern in HYBRID_PATTERNS:
        if re.search(pattern, q):
            return "hybrid"

    for pattern in UNSTRUCTURED_PATTERNS:
        if re.search(pattern, q):
            return "unstructured"

    for pattern in STRUCTURED_PATTERNS:
        if re.search(pattern, q):
            return "structured"

    # Only fall back to LLM if no rule matched
    try:
        res = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": f"""Classify into structured, unstructured, or hybrid.
structured = specific numbers/figures/amounts
unstructured = text, names, descriptions, lists
hybrid = needs both

Question: "{question}"
Return ONLY one word."""}],
            max_tokens=10
        )
        label = res.choices[0].message.content.strip().lower()
        return label if label in ("structured", "unstructured", "hybrid") else "hybrid"
    except:
        return "hybrid"