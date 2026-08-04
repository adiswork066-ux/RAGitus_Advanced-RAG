import sys, os
sys.path.insert(0, r"C:\advanced-rag")

from groq import Groq
from dotenv import load_dotenv
from loguru import logger
from config import LOG_DIR

load_dotenv()
logger.add(os.path.join(LOG_DIR, "crag.log"), rotation="10 MB")
client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def score_chunks(query: str, chunks: list[dict]) -> list[dict]:
    """
    Score each retrieved chunk for relevance to the query.
    Returns chunks with relevance scores attached.
    """
    if not chunks:
        return []

    scored = []
    for chunk in chunks:
        prompt = f"""Rate how relevant this document chunk is to answering the question.
Question: "{query}"
Chunk: "{chunk['text'][:500]}"

Return ONLY a number from 0 to 10 where:
0-3 = not relevant
4-6 = somewhat relevant  
7-10 = highly relevant

Return ONLY the number."""

        try:
            res = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=5
            )
            score = float(res.choices[0].message.content.strip())
            chunk["relevance_score"] = score
        except:
            chunk["relevance_score"] = 5.0  # neutral default

        scored.append(chunk)

    return scored


def corrective_retrieve(query: str, collection_name: str) -> tuple[list[dict], str]:
    """
    CRAG pipeline:
    1. Retrieve chunks
    2. Score relevance
    3. If high relevance → use as-is
    4. If low relevance → rewrite query and re-retrieve
    5. If still low → flag as insufficient

    Returns (chunks, retrieval_status)
    status: "confident" | "corrected" | "insufficient"
    """
    from retrieval.retriever import retrieve

    # Initial retrieval
    chunks = retrieve(query, collection_name)
    scored = score_chunks(query, chunks)

    if not scored:
        return [], "insufficient"

    avg_score = sum(c["relevance_score"] for c in scored) / len(scored)
    max_score = max(c["relevance_score"] for c in scored)
    logger.info(f"CRAG scores — avg: {avg_score:.1f}, max: {max_score:.1f}")

    # High confidence — use directly
    if max_score >= 7:
        high_quality = [c for c in scored if c["relevance_score"] >= 5]
        logger.info(f"CRAG: confident ({len(high_quality)} good chunks)")
        return high_quality, "confident"

    # Low confidence — rewrite query and re-retrieve
    logger.info("CRAG: low relevance — rewriting query and re-retrieving")
    rewritten = rewrite_for_crag(query)
    new_chunks = retrieve(rewritten, collection_name)
    new_scored = score_chunks(rewritten, new_chunks)

    if not new_scored:
        return scored, "insufficient"

    new_max = max(c["relevance_score"] for c in new_scored)

    if new_max >= 5:
        logger.info(f"CRAG: corrected retrieval successful (max score: {new_max:.1f})")
        return new_scored, "corrected"
    else:
        logger.info("CRAG: insufficient — returning best available")
        # Return best chunks from both attempts
        all_chunks = scored + new_scored
        all_chunks.sort(key=lambda x: x["relevance_score"], reverse=True)
        return all_chunks[:6], "insufficient"


def rewrite_for_crag(query: str) -> str:
    """Rewrite query specifically for CRAG re-retrieval."""
    prompt = f"""The following query failed to retrieve relevant documents.
Rewrite it using different keywords that are more likely to appear in the document.
Original query: "{query}"
Return ONLY the rewritten query."""

    try:
        res = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=60
        )
        return res.choices[0].message.content.strip()
    except:
        return query