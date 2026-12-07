import sys, os, time
import json
sys.path.insert(0, r"C:\advanced-rag")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from collections import defaultdict
from llm.classifier import classify_query
from groq import Groq
from dotenv import load_dotenv
from retrieval.retriever import retrieve
from ingestion.table_extractor import query_table
from config import MEMORY_WINDOW, STREAM

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "openai/gpt-oss-120b"
history = []


def groq_chat(messages, max_tokens=1024, stream=False):
    for attempt in range(3):
        try:
            return client.chat.completions.create(
                model=MODEL,
                messages=messages,
                max_tokens=max_tokens,
                stream=stream
            )
        except Exception as e:
            if "rate_limit" in str(e).lower():
                print(f"\n[Rate limit hit — waiting 60s...]")
                time.sleep(60)
            else:
                raise
    raise Exception("Groq API failed after 3 retries")


def truncate_history(history, max_chars=6000):
    total, trimmed = 0, []
    for msg in reversed(history):
        total += len(msg["content"])
        if total > max_chars:
            break
        trimmed.insert(0, msg)
    return trimmed


def process_query(query: str) -> tuple[str, list[str]]:
    """Single Groq call — rewrites query + generates variants."""
    if not history:
        return query, [query]

    context = "\n".join([f"{m['role']}: {m['content']}" for m in history[-4:]])
    prompt = f"""Given this conversation:
{context}

For this follow-up: "{query}"

Return ONLY this JSON:
{{"standalone": "rewritten standalone question using formal financial terminology", "variants": ["variant1", "variant2"]}}"""

    try:
        res = groq_chat(
            [{"role": "user", "content": prompt}],
            max_tokens=150
        )
        data = json.loads(res.choices[0].message.content.strip())
        standalone = data.get("standalone", query)
        variants = data.get("variants", [query])
        return standalone, [standalone] + variants
    except:
        return query, [query]


def build_context(query: str, collection_name: str):
    from llm.classifier import classify_query
    from ingestion.table_extractor import query_table

    standalone, variants = process_query(query)
    route = classify_query(standalone)
    print(f"[Route: {route}]")

    table_context = ""
    rag_chunks = []
    crag_status = "confident"
    table_results = []

    if route in ("structured", "hybrid"):
        table_results = query_table(standalone, collection_name)
        if table_results:
            grouped = defaultdict(list)
            for r in table_results[:20]:
                grouped[r["row_label"]].append(f"{r['col_label']}: {r['value']}")
            rows = "\n".join([
                f"- {metric}: {', '.join(values)}"
                for metric, values in grouped.items()
            ])
            table_context = f"""EXACT FINANCIAL DATA FROM DOCUMENT (figures in millions):
{rows}

Note: 'Change' column shows year-over-year percentage growth. Use it directly for growth/decline questions."""

            if "operating margin" in query.lower():
                print(f"\n[OPERATING MARGIN DEBUG - table_context]\n{table_context[:500]}\n")

            if "tax rate" in query.lower():
                print(f"\n[TAX RATE DEBUG]\n{table_context}\n")

    if route in ("unstructured", "hybrid"):
        rag_chunks, crag_status = retrieve(standalone, collection_name, variants)
        print(f"[CRAG status: {crag_status}]")

    context_parts = []
    if table_context:
        context_parts.append(table_context)
    if rag_chunks:
        rag_text = "\n\n".join([f"[Source {i+1}]\n{c['text']}" for i, c in enumerate(rag_chunks)])
        context_parts.append(f"DOCUMENT CONTEXT:\n{rag_text}")

    full_context = "\n\n".join(context_parts) if context_parts else "No context available."

    confidence_note = ""
    if crag_status == "corrected":
        confidence_note = "\nNote: Retrieved context was corrected — answer with appropriate caution."
    elif crag_status == "insufficient":
        confidence_note = "\nNote: Context may be incomplete — clearly state if information is uncertain."

    system = f"""You are an expert document analyst. Answer accurately using ONLY the context below.

{full_context}
{confidence_note}

ANSWERING RULES:
1. NUMERICAL AND COMPARISON QUESTIONS: EXACT FINANCIAL DATA is the primary source.
   - For growth/change questions: read the 'Change' column directly — do not calculate from raw figures
   - State exact values and years
   - Never calculate when Change% is already provided
2. METADATA QUESTIONS (address, phone, auditor, exchange, ticker): Check COVER PAGE sections first.
3. LIST QUESTIONS (services, products, risks): Enumerate ALL items, use bullet points.
4. EXPLANATION QUESTIONS (why, how, what caused): Use DOCUMENT CONTEXT sections.
5. COMPARISON QUESTIONS: Use Change% from EXACT FINANCIAL DATA when available.
6. OUT OF SCOPE: Say "not in document" ONLY if completely absent from ALL context.
NEVER ignore EXACT FINANCIAL DATA when it is present."""

    messages = [{"role": "system", "content": system}]
    messages += truncate_history(history)
    messages.append({"role": "user", "content": query})
    return messages, standalone, context_parts


def ask(query: str, collection_name: str = "documents") -> str:
    global history

    messages, standalone, _ = build_context(query, collection_name)

    print("\nAssistant: ", end="", flush=True)
    full_response = ""

    if STREAM:
        stream = groq_chat(messages, stream=True)
        for chunk in stream:
            token = chunk.choices[0].delta.content or ""
            print(token, end="", flush=True)
            full_response += token
        print()
    else:
        res = groq_chat(messages)
        full_response = res.choices[0].message.content
        print(full_response)

    history.append({"role": "user", "content": query})
    history.append({"role": "assistant", "content": full_response})
    return full_response


def ask_streaming(query: str, collection_name: str = "documents"):
    global history

    messages, standalone, _ = build_context(query, collection_name)
    print(f"\n[CHUNKS SENT TO LLM]")
    for i, msg in enumerate(messages):
        if msg["role"] == "system":
            print(msg["content"][:1000])
    full_response = ""

    try:
        stream = groq_chat(messages, stream=True)
        for chunk in stream:
            token = chunk.choices[0].delta.content or ""
            full_response += token
            yield token
    except Exception as e:
        error_msg = f"\n\n[Connection interrupted — {str(e)[:50]}]"
        full_response += error_msg
        yield error_msg

    history.append({"role": "user", "content": query})
    history.append({"role": "assistant", "content": full_response})


if __name__ == "__main__":
    print("RAG Assistant ready. Type 'exit' to quit, 'reset' to clear memory.\n")
    while True:
        query = input("You: ").strip()
        if query.lower() == "exit": break
        if query.lower() == "reset":
            history = []
            print("Memory cleared.\n")
            continue
        if query: ask(query)
        print()