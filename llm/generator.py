import sys, os, re, time
import json
sys.path.insert(0, r"C:\advanced-rag")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from llm.classifier import classify_query, is_visual_query
from llm.vlm_client import is_vlm_in_cooldown, stream_vlm
from groq import Groq
from dotenv import load_dotenv
from retrieval.retriever import retrieve
from ingestion.table_extractor import query_table
from ingestion.visual_extractor import resolve_visual_abs_path
from config import ENABLE_VISUAL_RAG, MEMORY_WINDOW, STREAM

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "openai/gpt-oss-120b"
GROQ_FALLBACK_MODELS = [MODEL, "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
_MAX_SESSIONS = 100
_SESSIONS: OrderedDict[str, list[dict]] = OrderedDict()


def get_history(session_id: str = "default") -> list[dict]:
    """Return bounded per-session chat history without mixing concurrent users."""
    sid = (session_id or "default").strip() or "default"
    if sid in _SESSIONS:
        _SESSIONS.move_to_end(sid)
    else:
        _SESSIONS[sid] = []
        if len(_SESSIONS) > _MAX_SESSIONS:
            _SESSIONS.popitem(last=False)
    return _SESSIONS[sid]


def clear_history(session_id: str = "default") -> None:
    """Clear conversation memory for a single session."""
    sid = (session_id or "default").strip() or "default"
    if sid in _SESSIONS:
        _SESSIONS[sid].clear()


def groq_chat(messages, max_tokens=2048, stream=False):
    """Call Groq chat completions with instant multi-model failover instead of blocking 60s sleeps."""
    last_err = None
    for round_idx in range(2):
        for model_id in GROQ_FALLBACK_MODELS:
            try:
                return client.chat.completions.create(
                    model=model_id,
                    messages=messages,
                    max_tokens=max_tokens,
                    stream=stream,
                )
            except Exception as e:
                last_err = e
                err_str = str(e).lower()
                if "rate_limit" in err_str or "429" in err_str or "tokens" in err_str:
                    print(f"[Groq rate limit on {model_id} — switching model]")
                    continue
                raise
        if round_idx == 0:
            time.sleep(1.5)
    raise Exception(f"Groq API failed across fallback models: {last_err}")


def truncate_history(history, max_chars=3500):
    total, trimmed = 0, []
    for msg in reversed(history):
        total += len(msg["content"])
        if total > max_chars:
            break
        trimmed.insert(0, msg)
    return trimmed


_ANAPHORA_RE = re.compile(
    r"\b(it|its|they|them|their|this|that|these|those|above|previous|former|latter|same|both)\b",
    re.IGNORECASE,
)


def _needs_history_rewrite(query: str) -> bool:
    """Only rewrite follow-ups that actually depend on prior turns, skipping extra latency on self-contained queries."""
    words = query.strip().split()
    return len(words) <= 5 or bool(_ANAPHORA_RE.search(query))


def process_query(query: str, session_id: str = "default") -> tuple[str, list[str]]:
    """Single Groq call — rewrites context-dependent follow-ups + generates variants."""
    sess_history = get_history(session_id)
    if not sess_history or not _needs_history_rewrite(query):
        return query, [query]

    context = "\n".join([f"{m['role']}: {m['content']}" for m in sess_history[-4:]])
    prompt = f"""Given this conversation:
{context}

For this follow-up: "{query}"

Return ONLY this JSON:
{{"standalone": "rewritten standalone question using exact terms/tables/figures from context", "variants": ["variant1", "variant2"]}}"""

    try:
        res = groq_chat(
            [{"role": "user", "content": prompt}],
            max_tokens=200
        )
        raw = res.choices[0].message.content.strip()
        m = re.search(r"\{[\s\S]*\}", raw)
        data = json.loads(m.group(0) if m else raw)
        standalone = data.get("standalone", query)
        variants = data.get("variants", [query])
        return standalone, [standalone] + variants
    except Exception:
        return query, [query]


def _collect_visual_evidence(rag_chunks: list[dict], standalone: str, collection_name: str, max_images: int = 2) -> tuple[list[dict], list[str]]:
    """Select verified local image crops for retrieved visual chunks."""
    if not ENABLE_VISUAL_RAG or not rag_chunks:
        return [], []

    visual_intent = is_visual_query(standalone)
    top3_types = [((c.get("metadata") or {}).get("chunk_type") or "text") for c in rag_chunks[:3]]
    # Only attach VLM images for explicit visual queries or when visual chunks clearly dominate top results.
    visual_dominant = (top3_types[0] == "visual") and (top3_types.count("visual") >= 2 or len(top3_types) == 1)
    if not (visual_intent or visual_dominant):
        return [], []

    # Allow up to 3 visuals when comparing multiple figures side by side.
    if any(w in standalone.lower() for w in ("compare", "comparison", "versus", "vs", "both")):
        max_images = 3

    sources = []
    abs_paths = []
    seen = set()
    for chunk in rag_chunks:
        meta = chunk.get("metadata") or {}
        if meta.get("chunk_type") != "visual":
            continue
        rel_path = str(meta.get("image_path") or "").strip()
        if not rel_path or rel_path in seen:
            continue
        abs_path = resolve_visual_abs_path(rel_path)
        if not abs_path or not os.path.exists(abs_path):
            continue
        seen.add(rel_path)
        abs_paths.append(abs_path)
        sources.append(
            {
                "collection": collection_name,
                "filename": os.path.basename(rel_path),
                "page": meta.get("page_num", 1),
                "figure_label": meta.get("figure_label", ""),
                "visual_type": meta.get("visual_type", "figure"),
                "title": meta.get("visual_title", ""),
            }
        )
        if len(abs_paths) >= max_images:
            break

    return sources, abs_paths


def build_context_with_visuals(query: str, collection_name: str, session_id: str = "default"):
    standalone, variants = process_query(query, session_id=session_id)
    route = classify_query(standalone)
    print(f"[Route: {route}]")

    table_context = ""
    rag_chunks = []
    crag_status = "confident"
    table_results = []

    run_sql = route in ("structured", "hybrid")
    run_rag = route in ("unstructured", "hybrid")

    if run_sql and run_rag:
        with ThreadPoolExecutor(max_workers=2) as pool:
            sql_fut = pool.submit(query_table, standalone, collection_name)
            rag_fut = pool.submit(retrieve, standalone, collection_name, variants)
            table_results = sql_fut.result()
            rag_chunks, crag_status = rag_fut.result()
    elif run_sql:
        table_results = query_table(standalone, collection_name)
    elif run_rag:
        rag_chunks, crag_status = retrieve(standalone, collection_name, variants)

    if table_results:
        grouped = defaultdict(list)
        for r in table_results[:20]:
            unit = r.get("unit") or ""
            key = (r.get("table_name") or "Document Table", r["row_label"], unit)
            grouped[key].append(f"{r['col_label']}: {r['value']}")
        rows = "\n".join([
            f"- [{tbl[:75]}]{f' (unit: {unit})' if unit and unit != 'unknown' else ''} {metric}: {', '.join(values)}"
            for (tbl, metric, unit), values in grouped.items()
        ])
        table_context = f"""EXTRACTED TABLE DATA FROM DOCUMENT:
{rows}

Note: Only cite rows whose [table] title matches the question's target metric, table, or figure. 'Change' column shows year-over-year percentage growth."""

        if "operating margin" in query.lower():
            print(f"\n[OPERATING MARGIN DEBUG - table_context]\n{table_context[:500]}\n")

        if "tax rate" in query.lower():
            print(f"\n[TAX RATE DEBUG]\n{table_context}\n")

    if run_rag:
        print(f"[CRAG status: {crag_status}]")

    visual_sources, visual_image_paths = _collect_visual_evidence(rag_chunks, standalone, collection_name)

    context_parts = []
    if table_context:
        context_parts.append(table_context)
    if rag_chunks:
        rag_text = "\n\n".join(
            [f"[Source {i+1}]\n{c['text'][:2200]}" for i, c in enumerate(rag_chunks)]
        )
        context_parts.append(f"DOCUMENT CONTEXT:\n{rag_text}")

    full_context = "\n\n".join(context_parts) if context_parts else "No context available."

    confidence_note = ""
    if crag_status == "corrected":
        confidence_note = "\nNote: Retrieved context was corrected — answer with appropriate caution."
    elif crag_status == "insufficient":
        confidence_note = "\nNote: Context may be incomplete — clearly state if information is uncertain."

    visual_rules = ""
    if visual_image_paths:
        visual_labels = ", ".join(
            f"{v['figure_label']} (Page {v['page']})" for v in visual_sources
        )
        visual_rules = f"""
7. STRICT VISUAL & CHART/DIAGRAM GROUNDING (Attached images: {visual_labels}):
   - Inspect the attached figure/chart/diagram image(s) directly alongside Extracted Chart Data Table, VERIFIED CHART STATS, Diagram Graph (Mermaid), and OCR Labels.
   - Read axis values, legends, colors, box text, node names, and arrow directions verbatim from the attached image; cite the exact figure and page number (e.g. [Figure 2, Page 5]).
   - For diagrams/flowcharts: trace every node and arrow strictly as drawn in plain natural language — NEVER invent components not visibly labeled in the image, and NEVER mention internal "Mermaid syntax" or synthetic node IDs like "(node A)".
   - Never guess blurred or unlabeled values — state clearly if a specific tick/label/component is not visible."""

    system = f"""You are an expert document and visual data analyst. Answer accurately using ONLY the context and attached images below.

{full_context}
{confidence_note}

ANSWERING RULES:
1. NUMERICAL AND COMPARISON QUESTIONS: Verify source labels carefully across EXTRACTED TABLE DATA and VERIFIED CHART STATS.
   - Only use an EXTRACTED TABLE DATA row if its `[table]` header matches what the user asked about — NEVER mix values from a different table (e.g. Table 2) into a Figure-specific question (e.g. Figure 1)
   - For growth/change questions: read the 'Change' column directly — do not calculate from raw figures
   - State exact values, units, and years; never invent or calculate when Change% is already provided
2. METADATA QUESTIONS (address, phone, auditor, exchange, ticker): Check COVER PAGE sections first.
3. LIST QUESTIONS (services, products, risks): Enumerate ALL items, use bullet points.
4. EXPLANATION QUESTIONS (why, how, what caused): Use DOCUMENT CONTEXT sections.
5. COMPARISON QUESTIONS: Use Change% from EXTRACTED TABLE DATA when matching.
6. OUT OF SCOPE: Say "not in document" ONLY if completely absent from ALL text context and attached images.{visual_rules}
FORMAT & PRESENTATION:
   - For multi-part, analytical, visual, or comparison answers, begin with a concise 1–2 sentence blockquote: `> **Key Takeaway:** <direct answer>`. (Skip for simple 1-line factual lookups.)
   - Use clean `###` subheadings instead of huge `#` H1 titles or plain bold standalone header lines.
   - Use crisp, concise Markdown tables for comparisons or multi-panel breakdowns (keep cells short — no raw hyphen bullet lists inside table cells).
   - For workflows or diagram explanations, structure into numbered **Stage / Step** sections showing transitions (`Component A` → `Component B`).
   - Highlight exact metrics and figures in **bold** so the answer is scannable in seconds.
   - NEVER use emojis or pictographs (such as `1️⃣`, `✅`, `📊`, `🔍`, `📄`) anywhere in your response. Use clean plain typography only.
NEVER ignore matching EXTRACTED TABLE DATA or VERIFIED CHART STATS when relevant."""

    messages = [{"role": "system", "content": system}]
    messages += truncate_history(get_history(session_id))
    messages.append({"role": "user", "content": query})
    return messages, standalone, context_parts, visual_sources, visual_image_paths


def build_context(query: str, collection_name: str, session_id: str = "default"):
    messages, standalone, context_parts, _, _ = build_context_with_visuals(
        query, collection_name, session_id=session_id
    )
    return messages, standalone, context_parts


def ask(query: str, collection_name: str = "documents", session_id: str = "default") -> str:
    messages, standalone, _ = build_context(query, collection_name, session_id=session_id)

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

    sess_history = get_history(session_id)
    sess_history.append({"role": "user", "content": query})
    sess_history.append({"role": "assistant", "content": full_response})
    return full_response


def prepare_ask_stream(query: str, collection_name: str = "documents", session_id: str = "default"):
    """Build context + visual evidence and return (token_generator, visual_sources)."""
    messages, _, _, visual_sources, visual_image_paths = build_context_with_visuals(
        query, collection_name, session_id=session_id
    )

    def _stream():
        full_response = ""
        used_vlm = False

        if visual_image_paths and os.getenv("OPENROUTER_API_KEY") and not is_vlm_in_cooldown():
            try:
                for token in stream_vlm(messages, image_paths=visual_image_paths, max_tokens=2048):
                    used_vlm = True
                    full_response += token
                    yield token
            except Exception as exc:
                print(f"[Visual VLM stream fallback to Groq: {exc}]")

        if not used_vlm:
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

        sess_history = get_history(session_id)
        sess_history.append({"role": "user", "content": query})
        sess_history.append({"role": "assistant", "content": full_response})

    return _stream(), visual_sources


def ask_streaming(query: str, collection_name: str = "documents", session_id: str = "default"):
    stream_gen, _ = prepare_ask_stream(query, collection_name=collection_name, session_id=session_id)
    for token in stream_gen:
        yield token


if __name__ == "__main__":
    print("RAG Assistant ready. Type 'exit' to quit, 'reset' to clear memory.\n")
    while True:
        query = input("You: ").strip()
        if query.lower() == "exit": break
        if query.lower() == "reset":
            clear_history("default")
            print("Memory cleared.\n")
            continue
        if query: ask(query)
        print()