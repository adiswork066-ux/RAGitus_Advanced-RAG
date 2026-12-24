import base64
import io
import json
import os
import threading
import time
import requests
from dotenv import load_dotenv
from loguru import logger
from PIL import Image

from config import LOG_DIR, OPENROUTER_API_URL, VLM_FALLBACK_MODELS, VLM_MODEL

load_dotenv()
logger.add(os.path.join(LOG_DIR, "vlm.log"), rotation="10 MB")

_HTTP_SESSION = requests.Session()
_VLM_LOCK = threading.Lock()
_VLM_COOLDOWN_UNTIL = 0.0
_COOLDOWN_SECONDS = 900


def is_vlm_in_cooldown() -> bool:
    """Return True when OpenRouter free daily quota is known to be exhausted."""
    return time.monotonic() < _VLM_COOLDOWN_UNTIL


def _mark_cooldown_if_daily_limit(status_code: int, body: str) -> bool:
    """Trip an in-memory cooldown when daily free-tier credits are exhausted."""
    global _VLM_COOLDOWN_UNTIL
    lower = (body or "").lower()
    if status_code == 429 and ("free-models-per-day" in lower or "add 10 credits" in lower):
        with _VLM_LOCK:
            _VLM_COOLDOWN_UNTIL = time.monotonic() + _COOLDOWN_SECONDS
        logger.warning(f"OpenRouter daily free quota exhausted; cooling down VLM calls for {_COOLDOWN_SECONDS}s")
        return True
    return False


def encode_image_data_url(image_path: str, max_dim: int = 1400) -> str:
    """Load an image file, resize only if oversized, and return a base64 PNG/JPEG data URI."""
    with Image.open(image_path) as img:
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGB")
        elif img.mode == "RGBA":
            bg = Image.new("RGB", img.size, (255, 255, 255))
            bg.paste(img, mask=img.split()[3])
            img = bg

        w, h = img.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        # PNG preserves crisp axis numbers and thin chart/diagram lines without JPEG artifacts.
        img.save(buf, format="PNG", optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"


def attach_images_to_messages(messages: list[dict], image_paths: list[str], max_dim: int = 1400) -> list[dict]:
    """Attach local image paths as multimodal OpenAI-compatible image_url parts to the last user message."""
    if not image_paths:
        return messages

    encoded = []
    for path in image_paths:
        if path and os.path.exists(path):
            try:
                encoded.append(encode_image_data_url(path, max_dim=max_dim))
            except Exception as exc:
                logger.warning(f"Failed to encode visual '{path}': {exc}")

    if not encoded:
        return messages

    patched = [dict(m) for m in messages]
    for idx in range(len(patched) - 1, -1, -1):
        if patched[idx].get("role") == "user":
            text_content = patched[idx].get("content", "")
            parts = []
            if isinstance(text_content, list):
                parts.extend(text_content)
            else:
                parts.append({"type": "text", "text": str(text_content)})
            for url in encoded:
                parts.append({"type": "image_url", "image_url": {"url": url}})
            patched[idx]["content"] = parts
            break
    return patched


def _model_candidates() -> list[str]:
    seen = set()
    ordered = []
    for model in [VLM_MODEL] + list(VLM_FALLBACK_MODELS):
        if model and model not in seen:
            seen.add(model)
            ordered.append(model)
    return ordered


def _build_payload(
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    stream: bool,
    disable_reasoning: bool,
) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }
    if disable_reasoning and "nemotron" in model.lower():
        payload["reasoning"] = {"enabled": False}
    return payload


def _post_openrouter(api_key: str, payload: dict, timeout, stream: bool):
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    return _HTTP_SESSION.post(
        OPENROUTER_API_URL,
        headers=headers,
        json=payload,
        timeout=timeout,
        stream=stream,
    )


def call_vlm(
    messages: list[dict],
    image_paths: list[str] | None = None,
    max_tokens: int = 900,
    temperature: float = 0.1,
    timeout: int = 20,
    total_budget: float = 35.0,
) -> tuple[str, str]:
    """Call OpenRouter VLM with fast-mode reasoning control, cooldown, and model fallback."""
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set.")
    if is_vlm_in_cooldown():
        raise RuntimeError("OpenRouter VLM skipped during daily-quota cooldown.")

    multimodal_messages = attach_images_to_messages(messages, image_paths or [])
    last_err = None
    deadline = time.monotonic() + total_budget

    for model in _model_candidates():
        remaining = deadline - time.monotonic()
        if remaining < 4.0:
            last_err = last_err or "VLM total timeout budget exhausted"
            break
        per_req_timeout = (6, max(5, min(timeout, int(remaining))))
        payload = _build_payload(
            model=model,
            messages=multimodal_messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=False,
            disable_reasoning=True,
        )
        try:
            resp = _post_openrouter(api_key, payload, timeout=per_req_timeout, stream=False)
            if resp.status_code == 400 and "reasoning" in payload:
                payload.pop("reasoning", None)
                resp = _post_openrouter(api_key, payload, timeout=per_req_timeout, stream=False)

            if not resp.ok:
                err_body = resp.text[:220]
                last_err = f"{model} HTTP {resp.status_code}: {err_body}"
                logger.warning(f"VLM fallback triggered ({last_err})")
                if _mark_cooldown_if_daily_limit(resp.status_code, err_body) and (
                    ":free" in model or model == "openrouter/free"
                ):
                    break
                continue

            data = resp.json()
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = (msg.get("content") or "").strip()
            if content:
                return content, data.get("model") or model

            last_err = f"{model} returned empty content"
            logger.warning(last_err)
        except Exception as exc:
            last_err = f"{model}: {exc}"
            logger.warning(f"VLM call error ({last_err})")

    raise RuntimeError(f"All OpenRouter VLM candidates failed: {last_err}")


def stream_vlm(
    messages: list[dict],
    image_paths: list[str] | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.1,
    timeout: int = 15,
    total_budget: float = 25.0,
):
    """Stream tokens from OpenRouter VLM within a bounded budget before falling back to Groq."""
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set.")
    if is_vlm_in_cooldown():
        raise RuntimeError("OpenRouter VLM skipped during daily-quota cooldown.")

    multimodal_messages = attach_images_to_messages(messages, image_paths or [])
    last_err = None
    deadline = time.monotonic() + total_budget

    for model in _model_candidates():
        remaining = deadline - time.monotonic()
        if remaining < 4.0:
            last_err = last_err or "VLM stream budget exhausted"
            break
        per_req_timeout = (6, max(5, min(timeout, int(remaining))))
        payload = _build_payload(
            model=model,
            messages=multimodal_messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
            disable_reasoning=True,
        )

        def _open_stream(req_payload):
            return _post_openrouter(api_key, req_payload, timeout=per_req_timeout, stream=True)

        try:
            resp = _open_stream(payload)
            if resp.status_code == 400 and "reasoning" in payload:
                resp.close()
                payload.pop("reasoning", None)
                resp = _open_stream(payload)

            with resp:
                if not resp.ok:
                    err_body = resp.text[:220]
                    last_err = f"{model} HTTP {resp.status_code}: {err_body}"
                    logger.warning(f"VLM stream fallback ({last_err})")
                    if _mark_cooldown_if_daily_limit(resp.status_code, err_body) and model.endswith(":free"):
                        break
                    continue

                emitted_any = False
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not emitted_any and time.monotonic() > deadline:
                        last_err = f"{model} timed out waiting for first content token"
                        break
                    if not raw_line:
                        continue
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    chunk_str = line[5:].strip()
                    if chunk_str == "[DONE]":
                        break
                    try:
                        event = json.loads(chunk_str)
                    except json.JSONDecodeError:
                        continue
                    delta = ((event.get("choices") or [{}])[0].get("delta") or {})
                    token = delta.get("content")
                    if token:
                        emitted_any = True
                        yield token

                if emitted_any:
                    return
                last_err = f"{model} stream yielded no content tokens"
                logger.warning(last_err)
        except Exception as exc:
            last_err = f"{model} stream error: {exc}"
            logger.warning(last_err)

    raise RuntimeError(f"All OpenRouter VLM streams failed: {last_err}")
