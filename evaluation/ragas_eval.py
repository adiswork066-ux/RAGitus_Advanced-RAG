import sys, os, json, time, re
sys.path.insert(0, r"C:\advanced-rag")
sys.path.insert(0, r"C:\advanced-rag\llm")

import requests
from groq import Groq
from dotenv import load_dotenv
from loguru import logger
from config import LOG_DIR

load_dotenv()
logger.add(os.path.join(LOG_DIR, "eval.log"), rotation="10 MB")

# ── Judge model configuration ────────────────────────────────────────────
# The RAG pipeline itself still generates answers with Groq (llama-3.3-70b),
# but the JUDGE should ideally be a different model family to avoid the
# pipeline grading its own homework — correlated blind spots go undetected
# when the same model both answers and scores.
#
# Default judge: NVIDIA NIM running DeepSeek V4 Pro.
#   - Confirmed working end-to-end on this account (verified via direct
#     PowerShell test before wiring in) — unlike Cerebras (402 on every
#     model) and Gemini (AQ.-key auth rejected account-wide as of this
#     writing), this one actually returns real responses.
#   - Different model family from the Llama-based generator (genuine
#     independence for judge scoring, not grading its own homework)
#   - OpenAI-compatible endpoint, ~1,000 free inference credits on signup
#   - Free-tier limit is ~40 RPM per NVIDIA's docs — paced conservatively
#     below to stay well under that
#
# Set EVAL_JUDGE_PROVIDER to "openrouter" (default), "nvidia", "groq",
# "cerebras", or "gemini". NVIDIA/Cerebras/Gemini paths are kept as options
# but have each hit account-specific blockers on this setup (NVIDIA 429s
# under load, Cerebras 402 on zai-glm-4.7, Gemini auth-key rejection) — see
# their call functions below. OpenRouter is now the default because it
# fronts multiple free-tier models behind one key, so a single model being
# delisted or rate-limited doesn't take the whole eval down — see
# OPENROUTER_MODELS below for the fallback chain.
JUDGE_PROVIDER = os.getenv("EVAL_JUDGE_PROVIDER", "openrouter")

GROQ_MODEL = "llama-3.3-70b-versatile"

NVIDIA_MODEL = "deepseek-ai/deepseek-v4-pro"
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

CEREBRAS_MODEL = "zai-glm-4.7"
CEREBRAS_API_KEY = os.getenv("CEREBRAS_API_KEY")
CEREBRAS_URL = "https://api.cerebras.ai/v1/chat/completions"

GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"

# OpenRouter: tried in order per call. "openrouter/free" is OpenRouter's own
# auto-router — it resolves server-side to whatever free model is actually
# live right now, so it isn't affected by individual free IDs rotating out
# (confirmed this is a real, frequent problem: DeepSeek's and Mistral's free
# variants have both been pulled and re-added multiple times in 2026). The
# two pinned IDs after it are a secondary attempt in case the auto-router
# itself is ever down, but "openrouter/free" should resolve almost all
# requests on its own.
OPENROUTER_MODELS = [
    "openrouter/free",
    "openai/gpt-oss-120b:free",
    "z-ai/glm-4.5-air:free",
]
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Pace judge calls to stay under each provider's free-tier RPM.
# NVIDIA bumped from 1.6 -> 3.0s: 1.6s was still tripping 429s in practice,
# so this backs off further even though it's under NVIDIA's documented ~40 RPM.
# OpenRouter's free tier is ~20 RPM account-wide (shared across all models
# in OPENROUTER_MODELS, since it's one key) — paced conservatively under that.
_DELAY_BY_PROVIDER = {"openrouter": 3.5, "nvidia": 3.0, "cerebras": 2.2, "gemini": 4.5, "groq": 1.0}
JUDGE_CALL_DELAY = _DELAY_BY_PROVIDER.get(JUDGE_PROVIDER, 2.0)

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

if JUDGE_PROVIDER == "openrouter" and not OPENROUTER_API_KEY:
    logger.warning("EVAL_JUDGE_PROVIDER=openrouter but OPENROUTER_API_KEY is not set — falling back to Groq as judge.")
    JUDGE_PROVIDER = "groq"
    JUDGE_CALL_DELAY = _DELAY_BY_PROVIDER["groq"]
elif JUDGE_PROVIDER == "nvidia" and not NVIDIA_API_KEY:
    logger.warning("EVAL_JUDGE_PROVIDER=nvidia but NVIDIA_API_KEY is not set — falling back to Groq as judge.")
    JUDGE_PROVIDER = "groq"
    JUDGE_CALL_DELAY = _DELAY_BY_PROVIDER["groq"]
elif JUDGE_PROVIDER == "cerebras" and not CEREBRAS_API_KEY:
    logger.warning("EVAL_JUDGE_PROVIDER=cerebras but CEREBRAS_API_KEY is not set — falling back to Groq as judge.")
    JUDGE_PROVIDER = "groq"
    JUDGE_CALL_DELAY = _DELAY_BY_PROVIDER["groq"]
elif JUDGE_PROVIDER == "gemini" and not GEMINI_API_KEY:
    logger.warning("EVAL_JUDGE_PROVIDER=gemini but GEMINI_API_KEY is not set — falling back to Groq as judge.")
    JUDGE_PROVIDER = "groq"
    JUDGE_CALL_DELAY = _DELAY_BY_PROVIDER["groq"]

TEST_SET = [
    {
        "question": "What was Apple's net income in 2025?",
        "ground_truth": "Apple's net income in 2025 was $112,010 million."
    },
    {
        "question": "What is the address of Apple's principal executive office?",
        "ground_truth": "One Apple Park Way, Cupertino, California 95014."
    },
    {
        "question": "What are Apple's main services?",
        "ground_truth": "Apple's services include Advertising, AppleCare, Cloud Services, Digital Content including App Store Apple Arcade Apple Music Apple News and Apple TV, and Payment Services including Apple Card and Apple Pay."
    },
    {
        "question": "Which geographic segment had the highest net sales growth in 2025?",
        "ground_truth": "Japan had the highest net sales growth in 2025 with a 15% increase."
    },
    {
        "question": "What was Apple's total net sales in 2025?",
        "ground_truth": "Apple's total net sales in 2025 were $416,161 million."
    },
    {
        "question": "Who are Apple's auditors?",
        "ground_truth": "Apple's auditors are Ernst and Young LLP."
    },
    {
        "question": "What was the provision for income taxes in 2025?",
        "ground_truth": "The provision for income taxes in 2025 was $20,719 million."
    },
    {
        "question": "What product category declined in net sales in 2025?",
        "ground_truth": "Wearables, Home and Accessories declined in net sales by 4% in 2025."
    },
    {
        "question": "What was Apple's research and development expense in 2025?",
        "ground_truth": "Apple's research and development expense in 2025 was $34,550 million."
    },
    {
        "question": "What stock exchange is Apple listed on?",
        "ground_truth": "Apple is listed on The Nasdaq Stock Market LLC."
    },
    {
        "question": "How many iPhones did Apple sell in 2025?",
        "ground_truth": "The document does not provide unit sales figures for iPhone. Only revenue figures are available."
    },
    {
        "question": "What was Apple's basic earnings per share in 2025?",
        "ground_truth": "Apple's basic earnings per share in 2025 was $7.49."
    },
]


# ── Judge call layer ─────────────────────────────────────────────────────

def _groq_call(prompt: str, retries: int = 3) -> tuple[str, bool]:
    """Groq call with rate-limit retry. Returns (raw_text, is_fallback)."""
    for attempt in range(retries):
        try:
            res = groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=120,
                temperature=0
            )
            return res.choices[0].message.content.strip(), False
        except Exception as e:
            err = str(e).lower()
            if "rate_limit" in err or "429" in err:
                wait = 60 * (attempt + 1)
                print(f"  [Groq rate limit — waiting {wait}s...]")
                time.sleep(wait)
            else:
                logger.warning(f"Groq judge error: {e}")
                return "", True
    logger.warning(f"Groq judge exhausted {retries} retries — using fallback score.")
    return "", True


def _gemini_call(prompt: str, retries: int = 4) -> tuple[str, bool]:
    """
    Gemini call with rate-limit retry. Returns (raw_text, is_fallback).

    Google is mid-migration from "Standard" API keys (AIzaSy... prefix) to
    "Auth" keys (AQ. prefix) as of mid-2026 — Standard keys stop working
    entirely around September 2026, so an AQ. key is the current normal,
    not a mistake. Auth keys are documented to work with the native
    generativelanguage.googleapis.com endpoint, but reports are mixed on
    whether they need to go in the x-goog-api-key header vs. the ?key=
    query param depending on account/project state — so this tries the
    header first (the more commonly recommended path for Auth keys) and
    falls back to the query param on a 401/403, rather than assuming
    either one works universally.
    """
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 200},
    }

    def _try(use_header: bool):
        if use_header:
            headers = {"Content-Type": "application/json", "x-goog-api-key": GEMINI_API_KEY}
            params = {}
        else:
            headers = {"Content-Type": "application/json"}
            params = {"key": GEMINI_API_KEY}
        return requests.post(GEMINI_URL, headers=headers, params=params, json=payload, timeout=30)

    for attempt in range(retries):
        try:
            resp = _try(use_header=True)
            if resp.status_code in (401, 403):
                # Auth-key-via-header rejected on this account — try the
                # legacy query-param style before giving up the attempt.
                resp = _try(use_header=False)

            if resp.status_code == 429:
                wait = 20 * (attempt + 1)
                print(f"  [Gemini rate limit — waiting {wait}s...]")
                time.sleep(wait)
                continue
            if resp.status_code == 404:
                logger.warning(
                    f"Gemini 404 on attempt {attempt + 1}/{retries} — check GEMINI_MODEL "
                    f"('{GEMINI_MODEL}') is valid for the API version in GEMINI_URL "
                    f"('{GEMINI_URL}'). Response: {resp.text[:300]}"
                )
                time.sleep(3)
                continue

            resp.raise_for_status()
            data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            return text, False
        except Exception as e:
            logger.warning(f"Gemini judge error (attempt {attempt + 1}/{retries}): {e}")
            time.sleep(3)
    logger.warning(f"Gemini judge exhausted {retries} retries — using fallback score.")
    return "", True


def _cerebras_call(prompt: str, retries: int = 3) -> tuple[str, bool]:
    """Cerebras call (OpenAI-compatible chat completions). Returns (raw_text, is_fallback)."""
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {CEREBRAS_API_KEY}",
    }
    payload = {
        "model": CEREBRAS_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 200,
    }
    for attempt in range(retries):
        try:
            resp = requests.post(CEREBRAS_URL, headers=headers, json=payload, timeout=30)
            if resp.status_code == 429:
                wait = 15 * (attempt + 1)
                print(f"  [Cerebras rate limit — waiting {wait}s...]")
                time.sleep(wait)
                continue
            if resp.status_code == 402:
                logger.warning(
                    f"Cerebras 402 Payment Required for model '{CEREBRAS_MODEL}' — this model "
                    "requires billing enabled on this account, it is not actually free-tier "
                    "despite appearing in /v1/models. Retrying will not help; switch "
                    "CEREBRAS_MODEL or EVAL_JUDGE_PROVIDER instead."
                )
                break
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"].strip()
            return text, False
        except Exception as e:
            logger.warning(f"Cerebras judge error (attempt {attempt + 1}/{retries}): {e}")
            time.sleep(2)
    logger.warning(f"Cerebras judge exhausted {retries} retries — using fallback score.")
    return "", True


def _openrouter_call(prompt: str, retries_per_model: int = 2) -> tuple[str, bool, str]:
    """
    OpenRouter call (OpenAI-compatible chat completions).
    Returns (raw_text, is_fallback, model_used).

    Walks OPENROUTER_MODELS in order. A 429 gets a couple of short retries
    on the SAME model (OpenRouter's free-tier RPM limit is account-wide,
    not per-model, so switching models won't dodge it — only waiting will).
    A 402/404 (model delisted or requires billing) moves immediately to the
    next model in the chain, since retrying that model won't help. Only
    returns is_fallback=True if every model in the chain is exhausted —
    model_used is "" in that case since nothing actually answered.
    """
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
    }
    for model in OPENROUTER_MODELS:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 200,
        }
        for attempt in range(retries_per_model):
            try:
                resp = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=30)
                if resp.status_code == 429:
                    wait = 15 * (attempt + 1)
                    print(f"  [OpenRouter rate limit on {model} — waiting {wait}s...]")
                    time.sleep(wait)
                    continue
                if resp.status_code in (402, 404):
                    logger.warning(
                        f"OpenRouter {resp.status_code} for model '{model}' — "
                        f"{'billing required' if resp.status_code == 402 else 'model unavailable/delisted'}, "
                        "moving to next model in OPENROUTER_MODELS."
                    )
                    break  # move to next model, don't waste retries here
                resp.raise_for_status()
                data = resp.json()
                text = data["choices"][0]["message"]["content"].strip()
                # openrouter/free resolves server-side to whatever model actually
                # answered — surface that real model id when the API reports it,
                # rather than just logging the router alias we requested.
                resolved_model = data.get("model", model)
                return text, False, resolved_model
            except Exception as e:
                logger.warning(f"OpenRouter judge error on {model} (attempt {attempt + 1}/{retries_per_model}): {e}")
                time.sleep(2)
    logger.warning("OpenRouter judge exhausted every model in OPENROUTER_MODELS — using fallback score.")
    return "", True, ""


def _nvidia_call(prompt: str, retries: int = 5) -> tuple[str, bool]:
    """
    NVIDIA NIM call (OpenAI-compatible chat completions). Returns (raw_text, is_fallback).

    Retries bumped 3 -> 5 with exponential backoff (30, 60, 120, 240, 480s)
    on 429s, replacing the old linear backoff (15, 30, 45s) which wasn't
    giving the free-tier rate limit enough room to reset between attempts.
    """
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
    }
    payload = {
        "model": NVIDIA_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 200,
    }
    for attempt in range(retries):
        try:
            resp = requests.post(NVIDIA_URL, headers=headers, json=payload, timeout=30)
            if resp.status_code == 429:
                wait = 30 * (2 ** attempt)  # exponential: 30, 60, 120, 240, 480
                print(f"  [NVIDIA rate limit — waiting {wait}s...]")
                time.sleep(wait)
                continue
            if resp.status_code == 402:
                logger.warning(
                    f"NVIDIA 402 — free inference credits likely exhausted for model "
                    f"'{NVIDIA_MODEL}'. Retrying will not help this run."
                )
                break
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"].strip()
            return text, False
        except Exception as e:
            logger.warning(f"NVIDIA judge error (attempt {attempt + 1}/{retries}): {e}")
            time.sleep(2)
    logger.warning(f"NVIDIA judge exhausted {retries} retries — using fallback score.")
    return "", True


def judge_call(prompt: str) -> tuple[str, bool, str]:
    """
    Routes to the configured judge provider.
    Returns (raw_text, is_fallback, source) — source identifies which
    provider/model actually produced the score, for auditing which calls
    came from the primary judge vs. a cross-provider backstop.

    When JUDGE_PROVIDER is "openrouter" and every model in OPENROUTER_MODELS
    fails (observed in practice: brief free-tier outage/throttling windows
    that take out several consecutive calls at once, not just isolated
    429s), we fall through to Groq for that single call rather than
    returning a placeholder 0.5. This is a last-resort backstop, not a
    provider swap — it only fires when OpenRouter has already been fully
    exhausted, so it costs nothing on the common path and only matters
    during the outage windows that were producing all-four-metrics
    fallbacks on the same question.
    """
    if JUDGE_PROVIDER == "openrouter":
        raw, failed, model_used = _openrouter_call(prompt)
        if failed:
            logger.warning("OpenRouter exhausted for this call — falling back to Groq as a last resort.")
            raw2, failed2 = _groq_call(prompt)
            source = "groq (openrouter exhausted)" if not failed2 else ""
            return raw2, failed2, source
        return raw, failed, f"openrouter:{model_used}"
    if JUDGE_PROVIDER == "nvidia":
        raw, failed = _nvidia_call(prompt)
        return raw, failed, ("nvidia" if not failed else "")
    if JUDGE_PROVIDER == "cerebras":
        raw, failed = _cerebras_call(prompt)
        return raw, failed, ("cerebras" if not failed else "")
    if JUDGE_PROVIDER == "gemini":
        raw, failed = _gemini_call(prompt)
        return raw, failed, ("gemini" if not failed else "")
    raw, failed = _groq_call(prompt)
    return raw, failed, ("groq" if not failed else "")


def parse_score(raw: str) -> float:
    """
    Safely parse a 0.0-1.0 score out of judge output that may include brief
    reasoning text before/after the number (judges are prompted to reason
    briefly then give a final score — see prompts below).
    """
    if not raw:
        return None
    # Prefer a labeled "SCORE: x.x" if present
    labeled = re.search(r'SCORE\s*[:=]\s*(\d+\.?\d*)', raw, re.IGNORECASE)
    if labeled:
        val = float(labeled.group(1))
        return min(1.0, max(0.0, val if val <= 1.0 else val / 10.0))

    try:
        val = float(raw.replace(",", ".").strip())
        return min(1.0, max(0.0, val))
    except ValueError:
        pass

    nums = re.findall(r'\d+\.?\d*', raw)
    if nums:
        val = float(nums[-1])  # last number is usually the final score after reasoning
        return min(1.0, max(0.0, val if val <= 1.0 else val / 10.0))
    return None


def score_with_fallback(prompt: str, fallback_value: float = 0.5) -> tuple[float, bool, str, str]:
    """
    Calls the judge, parses the score, and tracks whether a fallback value
    had to be used (either the call failed, or parsing failed). Returns
    (score, was_fallback, raw_response, source) so callers can log/audit
    real vs. placeholder scores, and which provider/model produced each
    real score, instead of silently mixing them.
    """
    raw, call_failed, source = judge_call(prompt)
    if call_failed:
        return fallback_value, True, raw, "none (fallback placeholder)"
    parsed = parse_score(raw)
    if parsed is None:
        logger.warning(f"Could not parse score from judge output: {raw!r}")
        return fallback_value, True, raw, source
    return parsed, False, raw, source


# ── Metric scorers (each returns (score, was_fallback, raw_reasoning)) ───

def score_faithfulness(question: str, answer: str, contexts: list[str]) -> tuple[float, bool, str, str]:
    """Are all claims in the answer grounded in the context? 1.0 = fully grounded."""
    ctx = "\n\n---\n\n".join(contexts[:5])[:3000]
    prompt = f"""You are an expert evaluator for RAG systems.

TASK: Score how faithfully the answer is grounded in the provided context.

Question: {question}

Retrieved Context:
{ctx}

Answer: {answer}

SCORING RULES:
- 1.0: Every factual claim in the answer is directly supported by the context
- 0.8: Most claims supported, minor inference allowed
- 0.5: Some claims supported, some not verifiable from context
- 0.2: Few claims supported by context
- 0.0: Answer contradicts context or is entirely unsupported

Give one brief sentence of reasoning, then end your response with exactly:
SCORE: <number between 0.0 and 1.0>"""
    return score_with_fallback(prompt)


def score_answer_relevancy(question: str, answer: str) -> tuple[float, bool, str, str]:
    """Does the answer address the question asked? 1.0 = perfectly addresses it."""
    prompt = f"""You are an expert evaluator for RAG systems.

TASK: Score how well the answer addresses the question.

Question: {question}
Answer: {answer}

SCORING RULES:
- 1.0: Answer directly and completely addresses the question
- 0.8: Answer addresses the question with minor omissions
- 0.5: Answer partially addresses the question
- 0.2: Answer is tangentially related but misses the point
- 0.0: Answer does not address the question at all

Note: "This information is not in the document" is a valid, high-relevancy answer
if the question asks for information that is genuinely unavailable.

Give one brief sentence of reasoning, then end your response with exactly:
SCORE: <number between 0.0 and 1.0>"""
    return score_with_fallback(prompt)


def score_context_recall(ground_truth: str, contexts: list[str]) -> tuple[float, bool, str, str]:
    """Does the retrieved context contain info needed to answer correctly?"""
    ctx = "\n\n---\n\n".join(contexts[:5])[:3000]
    prompt = f"""You are an expert evaluator for RAG systems.

TASK: Score whether the retrieved context contains the information needed to produce the expected answer.

Expected Answer: {ground_truth}

Retrieved Context:
{ctx}

SCORING RULES:
- 1.0: Context contains all information needed to produce the expected answer
- 0.8: Context contains most needed information
- 0.5: Context contains some needed information
- 0.2: Context contains little relevant information
- 0.0: Context contains none of the information needed

Give one brief sentence of reasoning, then end your response with exactly:
SCORE: <number between 0.0 and 1.0>"""
    return score_with_fallback(prompt)


def score_context_precision(question: str, contexts: list[str]) -> tuple[float, bool, list]:
    """
    What fraction of retrieved chunks are actually relevant? Returns
    (precision, any_fallback_used, per_chunk_details) — per_chunk_details
    lets you audit exactly which chunks were judged irrelevant and why.
    """
    if not contexts:
        return 0.0, False, []

    relevant = 0
    any_fallback = False
    details = []
    for ctx in contexts:
        prompt = f"""Is this context chunk useful for answering the question?

Question: {question}
Context chunk: {ctx[:600]}

Respond with one brief phrase of reasoning, then end with exactly:
SCORE: 1
or
SCORE: 0"""
        score, was_fallback, raw, source = score_with_fallback(prompt)
        any_fallback = any_fallback or was_fallback
        is_relevant = score >= 0.5
        if is_relevant:
            relevant += 1
        details.append({
            "chunk_preview": ctx[:150],
            "relevant": is_relevant,
            "fallback": was_fallback,
            "judge_source": source,
        })
        time.sleep(JUDGE_CALL_DELAY)

    return round(relevant / len(contexts), 3), any_fallback, details


# ── Pipeline runner ───────────────────────────────────────────────────────

def run_pipeline(question: str, collection: str = "10-k-2025-as-filed") -> tuple[str, list[str]]:
    """
    Run the full RAG pipeline and return (answer, contexts) where `contexts`
    is the EXACT context the generator saw — not a separately re-fetched
    approximation of it. Previously this function retrieved context twice
    (once for scoring, once inside build_context() for generation), so the
    judges could be scoring against different context than what the model
    actually used. build_context() is now expected to return the resolved
    context list as its second value; if it doesn't (or returns something
    unexpected), we fall back to manual retrieval and log that this run's
    context is an approximation, so it's visible in the results rather than
    silently assumed correct.
    """
    from llm.generator import build_context, groq_chat, process_query
    from llm.classifier import classify_query
    from ingestion.table_extractor import query_table
    from retrieval.retriever import retrieve

    contexts = []
    context_is_approximate = False

    try:
        result = build_context(question, collection)
        messages = result[0]
        resolved_context = result[2] if len(result) > 2 else []

        if resolved_context:
            # Normalize whatever build_context returns into a flat list of strings
            for item in resolved_context:
                if isinstance(item, str):
                    contexts.append(item)
                elif isinstance(item, dict):
                    text = item.get("text") or item.get("content") or json.dumps(item)
                    contexts.append(text)
                else:
                    contexts.append(str(item))
        else:
            context_is_approximate = True
            logger.warning(
                f"build_context() returned no usable context for question: '{question}' — "
                "falling back to manual retrieval for scoring, which may not exactly "
                "match what the generator saw."
            )
    except Exception as e:
        context_is_approximate = True
        logger.exception(f"build_context() failed — falling back to manual retrieval for scoring. Error: {e}")
        messages = None

    if context_is_approximate:
        # Best-effort manual reconstruction, clearly flagged as approximate
        try:
            standalone, _ = process_query(question)
            route = classify_query(standalone)
            if route in ("structured", "hybrid"):
                table_results = query_table(standalone, collection)
                if table_results:
                    table_ctx = "\n".join([
                        f"{r['row_label']} | {r['col_label']} | {r['value']}"
                        for r in table_results[:20]
                    ])
                    contexts.append(f"STRUCTURED TABLE DATA:\n{table_ctx}")
        except Exception as e:
            logger.warning(f"Fallback SQLite context error: {e}")

        try:
            chunks, _ = retrieve(question, collection)
            contexts += [c["text"] for c in chunks[:5]]
        except Exception as e:
            logger.warning(f"Fallback RAG context error: {e}")

    if not contexts:
        contexts = ["No context retrieved"]

    # Generate the answer. If build_context() already succeeded above we
    # reuse `messages`; otherwise we can't generate a real answer at all,
    # since we have no prompt to send — that's a genuine pipeline failure,
    # not something to paper over with a placeholder.
    if messages is None:
        answer = "Pipeline error: build_context() failed, no messages available for generation."
        logger.error(answer)
        return answer, contexts

    try:
        res = groq_chat(messages, max_tokens=600)
        answer = res.choices[0].message.content.strip()
    except Exception as e:
        answer = f"Pipeline error: {e}"
        logger.error(f"Generation error: {e}")

    return answer, contexts


# ── Evaluation loop ───────────────────────────────────────────────────────

def run_evaluation(collection: str = "10-k-2025-as-filed"):
    judge_model_name = {
        "openrouter": " -> ".join(OPENROUTER_MODELS),
        "nvidia": NVIDIA_MODEL,
        "cerebras": CEREBRAS_MODEL,
        "gemini": GEMINI_MODEL,
        "groq": GROQ_MODEL,
    }.get(JUDGE_PROVIDER, "unknown")

    print(f"\nRAG Evaluation — {len(TEST_SET)} questions on '{collection}'")
    print(f"Judge provider: {JUDGE_PROVIDER} ({judge_model_name})")
    print("=" * 60)

    all_scores = {
        "faithfulness": [],
        "answer_relevancy": [],
        "context_recall": [],
        "context_precision": [],
    }
    fallback_counts = {
        "faithfulness": 0,
        "answer_relevancy": 0,
        "context_recall": 0,
        "context_precision": 0,
        "pipeline_errors": 0,
    }
    per_question = []

    for i, item in enumerate(TEST_SET):
        q = item["question"]
        gt = item["ground_truth"]

        print(f"\n[{i + 1}/{len(TEST_SET)}] {q[:65]}...")

        answer, contexts = run_pipeline(q, collection)
        pipeline_errored = answer.startswith("Pipeline error:")
        if pipeline_errored:
            fallback_counts["pipeline_errors"] += 1

        print(f"  Answer   : {answer[:100]}{'...' if len(answer) > 100 else ''}")
        print(f"  Contexts : {len(contexts)} chunks")

        f, f_fb, f_raw, f_src = score_faithfulness(q, answer, contexts)
        time.sleep(JUDGE_CALL_DELAY)
        ar, ar_fb, ar_raw, ar_src = score_answer_relevancy(q, answer)
        time.sleep(JUDGE_CALL_DELAY)
        cr, cr_fb, cr_raw, cr_src = score_context_recall(gt, contexts)
        time.sleep(JUDGE_CALL_DELAY)
        cp, cp_fb, cp_details = score_context_precision(q, contexts)

        if f_fb: fallback_counts["faithfulness"] += 1
        if ar_fb: fallback_counts["answer_relevancy"] += 1
        if cr_fb: fallback_counts["context_recall"] += 1
        if cp_fb: fallback_counts["context_precision"] += 1

        all_scores["faithfulness"].append(f)
        all_scores["answer_relevancy"].append(ar)
        all_scores["context_recall"].append(cr)
        all_scores["context_precision"].append(cp)

        fb_flags = "".join([
            "F" if f_fb else "",
            "A" if ar_fb else "",
            "R" if cr_fb else "",
            "P" if cp_fb else "",
        ])
        fb_note = f" [FALLBACK: {fb_flags}]" if fb_flags else ""
        print(f"  Scores   : F={f:.2f} | AR={ar:.2f} | CR={cr:.2f} | CP={cp:.2f}{fb_note}")

        per_question.append({
            "question": q,
            "ground_truth": gt,
            "answer": answer,
            "pipeline_errored": pipeline_errored,
            "num_contexts": len(contexts),
            "faithfulness": f,
            "faithfulness_fallback": f_fb,
            "faithfulness_reasoning": f_raw,
            "faithfulness_source": f_src,
            "answer_relevancy": ar,
            "answer_relevancy_fallback": ar_fb,
            "answer_relevancy_reasoning": ar_raw,
            "answer_relevancy_source": ar_src,
            "context_recall": cr,
            "context_recall_fallback": cr_fb,
            "context_recall_reasoning": cr_raw,
            "context_recall_source": cr_src,
            "context_precision": cp,
            "context_precision_fallback": cp_fb,
            "context_precision_chunk_details": cp_details,
        })

        time.sleep(5)  # rate limit buffer between questions

    avg = {k: round(sum(v) / len(v), 3) for k, v in all_scores.items()}
    overall = round(sum(avg.values()) / 4, 3)

    total_fallbacks = sum(v for k, v in fallback_counts.items() if k != "pipeline_errors")
    total_judge_calls = len(TEST_SET) * 3 + sum(pq["num_contexts"] for pq in per_question)

    print("\n" + "=" * 60)
    print("FINAL EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Faithfulness:      {avg['faithfulness']:.3f}")
    print(f"  Answer Relevancy:  {avg['answer_relevancy']:.3f}")
    print(f"  Context Recall:    {avg['context_recall']:.3f}")
    print(f"  Context Precision: {avg['context_precision']:.3f}")
    print(f"  Overall Score:     {overall:.3f}")
    print("-" * 60)
    print(f"  Pipeline errors:   {fallback_counts['pipeline_errors']} / {len(TEST_SET)} questions")
    print(f"  Fallback scores:   {total_fallbacks} (out of ~{total_judge_calls} judge calls)")
    if total_fallbacks > 0:
        print("  ⚠ Some metrics above include fallback placeholder scores (0.5).")
        print("    See per_question[*].*_fallback in the saved JSON to audit which ones.")
    print("=" * 60)

    output = {
        "collection": collection,
        "judge_provider": JUDGE_PROVIDER,
        "num_questions": len(TEST_SET),
        "metrics": avg,
        "overall": overall,
        "fallback_counts": fallback_counts,
        "per_question": per_question,
    }
    path = os.path.join(os.path.dirname(__file__), "eval_results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nDetailed results saved to: {path}")

    return output


if __name__ == "__main__":
    run_evaluation()