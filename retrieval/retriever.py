import sys, os, pickle, re, json, tempfile
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, r"C:\advanced-rag")

from groq import Groq
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from flashrank import Ranker, RerankRequest
from ingestion.embedder import get_collection
from llm.classifier import is_visual_query
from config import DENSE_TOP_K, SPARSE_TOP_K, RERANK_TOP_K

load_dotenv()
_reranker = None
_groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def get_reranker() -> Ranker:
    """Lazily load the FlashRank cross-encoder into a writable cache directory."""
    global _reranker
    if _reranker is None:
        cache_dir = os.getenv("FLASHRANK_CACHE_DIR", tempfile.gettempdir())
        os.makedirs(cache_dir, exist_ok=True)
        _reranker = Ranker(cache_dir=cache_dir)
    return _reranker


def get_bm25_path(collection_name: str) -> str:
    cache_dir = os.getenv("BM25_CACHE_DIR", os.path.dirname(__file__))
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"bm25_{collection_name}.pkl")


def build_and_save_bm25(collection):
    all_docs = collection.get(include=["documents", "metadatas"])
    corpus = [doc.split() for doc in all_docs["documents"]]
    bm25 = BM25Okapi(corpus)
    with open(get_bm25_path(collection.name), "wb") as f:
        pickle.dump({"bm25": bm25, "docs": all_docs}, f)
    return bm25, all_docs


def load_bm25(collection):
    path = get_bm25_path(collection.name)
    if os.path.exists(path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        return data["bm25"], data["docs"]
    return build_and_save_bm25(collection)


def dense_search_batch(queries: list[str], collection, k: int = DENSE_TOP_K) -> list[dict]:
    """Run a single batched Chroma query across all query variants to avoid serial Ollama calls."""
    clean_queries = [q for q in queries if q and q.strip()]
    if not clean_queries:
        return []
    results = collection.query(query_texts=clean_queries, n_results=k)
    chunks = []
    docs_lists = results.get("documents") or []
    metas_lists = results.get("metadatas") or []
    for q_idx, docs in enumerate(docs_lists):
        metas = metas_lists[q_idx] if q_idx < len(metas_lists) else [{} for _ in docs]
        for i, doc_text in enumerate(docs):
            meta = metas[i] if i < len(metas) else {}
            chunks.append({"text": doc_text, "metadata": meta, "source": "dense"})
    return chunks


def dense_search(query, collection, k=DENSE_TOP_K):
    return dense_search_batch([query], collection, k=k)


def bm25_search(query, bm25, all_docs, k=SPARSE_TOP_K):
    q_lower = query.lower()
    tokens = re.sub(r'[^\w\s]', ' ', q_lower).split()
    scores = bm25.get_scores(tokens)
    visual_intent = is_visual_query(query)
    table_intent = bool(re.search(r"\btable\b", q_lower))

    metadatas = all_docs.get("metadatas") or [{} for _ in all_docs["documents"]]
    for i, doc in enumerate(all_docs["documents"]):
        ctype = (metadatas[i] or {}).get("chunk_type", "")
        if doc.startswith(("COVER PAGE", "DOCUMENT METADATA", "DOCUMENT SIGNATURES")):
            scores[i] *= 1.5
        elif visual_intent and ctype == "visual":
            scores[i] *= 1.45
        elif table_intent and ctype == "table":
            scores[i] *= 1.55

    top_k = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [
        {"text": all_docs["documents"][i], "metadata": metadatas[i], "source": "bm25"}
        for i in top_k
    ]


def reciprocal_rank_fusion(dense, sparse):
    scores, all_chunks = {}, {}
    for rank, chunk in enumerate(dense + sparse):
        key = chunk["text"][:100]
        scores[key] = scores.get(key, 0) + 1 / (60 + rank + 1)
        all_chunks[key] = chunk
    return [all_chunks[k] for k, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


def rerank(query, chunks, top_k=RERANK_TOP_K):
    """Rerank chunks and return (chunks, max_relevance_score) for CRAG."""
    if not chunks:
        return [], 0.0
    try:
        passages = [{"id": i, "text": c["text"]} for i, c in enumerate(chunks)]
        results = get_reranker().rerank(RerankRequest(query=query, passages=passages))
        top = sorted(results, key=lambda x: x["score"], reverse=True)[:top_k]
        top_chunks = [chunks[r["id"]] for r in top]
        max_score = top[0]["score"] if top else 0.0
        return top_chunks, max_score
    except Exception as exc:
        print(f"[Reranker fallback to RRF order: {exc}]")
        return chunks[:top_k], 0.5


def should_use_hyde(query: str) -> bool:
    """Only trigger HyDE for short or vague queries — saves API calls."""
    words = query.strip().split()
    if len(words) <= 4:
        return True
    vague = ["tell me", "what about", "explain", "describe", "overview", "summarize"]
    return any(t in query.lower() for t in vague)


def hyde_search(query: str, collection, k: int = DENSE_TOP_K) -> list[dict]:
    """Generate hypothetical answer, embed it, search with it."""
    prompt = f"""Write a detailed paragraph that would answer this question if it appeared in a financial or business document.
Write it as if extracted from the document — formal, factual, detailed.
Question: "{query}"
Write ONLY the hypothetical answer paragraph, nothing else."""
    try:
        res = _groq_client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200
        )
        hypothetical = res.choices[0].message.content.strip()
        print(f"[HyDE: {hypothetical[:80]}...]")
        results = collection.query(query_texts=[hypothetical], n_results=k)
        return [
            {"text": results["documents"][0][i], "metadata": results["metadatas"][0][i], "source": "hyde"}
            for i in range(len(results["documents"][0]))
        ]
    except Exception as e:
        print(f"[HyDE failed: {e}]")
        return dense_search(query, collection, k)


def corrective_retrieve(chunks: list[dict], max_score: float, query: str, collection_name: str) -> tuple[list[dict], str]:
    """
    CRAG decision using FlashRank scores — zero extra API calls.
    confident  → score >= 0.7, good chunks
    corrected  → score 0.3-0.7, acceptable
    insufficient → score < 0.3, warn LLM
    """
    if max_score >= 0.7:
        return chunks, "confident"
    elif max_score >= 0.3:
        return chunks, "corrected"
    else:
        return chunks, "insufficient"


def retrieve(query: str, collection_name: str, query_variants: list[str] = None) -> tuple[list[dict], str]:
    """
    Full retrieval pipeline returning (chunks, crag_status).
    query_variants: pre-computed from process_query() in generator.
    """
    collection = get_collection(collection_name)
    bm25, all_docs = load_bm25(collection)

    variants = list(dict.fromkeys(q for q in (query_variants or [query]) if q and q.strip())) or [query]
    all_dense, all_sparse = [], []
    visual_intent = is_visual_query(query)
    has_table_num = bool(re.search(r"\btable\s*[-.:#]?\s*\d+\b", query.lower()))

    # Batch dense variants into one Chroma/Ollama call while running BM25 + optional HyDE concurrently.
    def _run_bm25():
        res = []
        for q in variants:
            res.extend(bm25_search(q, bm25, all_docs))
        return res

    with ThreadPoolExecutor(max_workers=3) as pool:
        dense_fut = pool.submit(dense_search_batch, variants, collection)
        bm25_fut = pool.submit(_run_bm25)
        hyde_fut = (
            pool.submit(hyde_search, query, collection)
            if (not visual_intent and not has_table_num and should_use_hyde(query))
            else None
        )
        all_dense.extend(dense_fut.result())
        all_sparse.extend(bm25_fut.result())
        if hyde_fut is not None:
            all_dense.extend(hyde_fut.result())

    # Financial keyword fallback
    fin_keywords = ["net income", "net profit", "total assets", "provision for income taxes"]
    for i, doc in enumerate(all_docs["documents"]):
        if any(kw in doc.lower() for kw in fin_keywords) and any(
            kw in query.lower() for kw in ["profit", "income", "tax", "assets"]
        ):
            all_sparse.append({
                "text": all_docs["documents"][i],
                "metadata": all_docs["metadatas"][i],
                "source": "keyword"
            })

    # Metadata direct injection
    meta_triggers = ["address", "phone", "telephone", "exchange", "listed",
                     "auditor", "incorporated", "headquarters", "ticker", "isin"]
    meta_chunks = []
    if any(t in query.lower() for t in meta_triggers):
        for i, doc in enumerate(all_docs["documents"]):
            if doc.startswith("DOCUMENT METADATA") and any(
                t in doc.lower() for t in meta_triggers if t in query.lower()
            ):
                meta_chunks.append({
                    "text": all_docs["documents"][i],
                    "metadata": all_docs["metadatas"][i],
                    "source": "metadata"
                })

    # Deduplicate
    seen = set()
    dense_deduped, sparse_deduped = [], []
    for chunk in all_dense:
        key = chunk["text"][:100]
        if key not in seen:
            seen.add(key)
            dense_deduped.append(chunk)
    for chunk in all_sparse:
        key = chunk["text"][:100]
        if key not in seen:
            seen.add(key)
            sparse_deduped.append(chunk)

    merged = reciprocal_rank_fusion(dense_deduped, sparse_deduped)
    reranked, max_score = rerank(query, merged)

    # CRAG decision
    final_chunks, crag_status = corrective_retrieve(reranked, max_score, query, collection_name)
    print(f"[CRAG: {crag_status} | score: {max_score:.3f}]")

    # Inject metadata, targeted table chunks, and targeted visual chunks at front
    table_chunks = []
    table_nums = re.findall(r"\btable\s*[-.:#]?\s*(\d+)\b", query.lower())
    visual_chunks = []
    fig_nums = re.findall(r"\b(?:fig(?:ure)?|chart|diagram|exhibit|graph|plot)\s*[-.:#]?\s*(\d+)\b", query.lower())
    page_nums = re.findall(r"\bpage\s*(\d+)\b", query.lower())
    metadatas = all_docs.get("metadatas") or [{} for _ in all_docs["documents"]]

    if table_nums:
        for i, doc in enumerate(all_docs["documents"]):
            meta = metadatas[i] or {}
            ctype = meta.get("chunk_type", "")
            tbl_lbl = str(meta.get("table_label", "")).lower()
            doc_lower = doc.lower()
            exact_lbl = any(re.search(rf"\btable\s*{n}\b", tbl_lbl) for n in table_nums)
            mentions_tbl = any(re.search(rf"\btable\s*{n}\b", doc_lower) for n in table_nums)
            if exact_lbl and ctype == "table":
                table_chunks.insert(0, {"text": doc, "metadata": meta, "source": "table_exact"})
            elif mentions_tbl:
                table_chunks.append({"text": doc, "metadata": meta, "source": "table_mention"})

    if visual_intent or fig_nums or page_nums:
        for i, doc in enumerate(all_docs["documents"]):
            meta = metadatas[i] or {}
            if meta.get("chunk_type") != "visual":
                continue
            label_lower = str(meta.get("figure_label", "")).lower()
            pno = str(meta.get("page_num", ""))
            exact_fig = bool(fig_nums and any(re.search(rf"\b{n}\b", label_lower) for n in fig_nums))
            exact_page = bool(page_nums and pno in page_nums)
            if exact_fig or exact_page:
                visual_chunks.insert(0, {"text": doc, "metadata": meta, "source": "visual_exact"})
            elif visual_intent:
                visual_chunks.append({"text": doc, "metadata": meta, "source": "visual_intent"})

    final = []
    seen_final = set()
    # Keep directly matched table & visual chunks ahead of reranked prose
    for chunk in meta_chunks[:3] + table_chunks[:3] + visual_chunks[:3] + final_chunks:
        key = chunk["text"][:100]
        if key not in seen_final:
            seen_final.add(key)
            final.append(chunk)

    return final[:RERANK_TOP_K + 3], crag_status