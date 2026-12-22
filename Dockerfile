# syntax=docker/dockerfile:1

FROM python:3.14.5-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.docker.txt .
RUN pip install --upgrade pip "setuptools>=78.1.1" && pip install -r requirements.docker.txt


FROM python:3.14.5-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PATH="/opt/venv/bin:$PATH" \
    FLASHRANK_CACHE_DIR=/app/.cache/flashrank

WORKDIR /app

RUN apt-get update && apt-get upgrade -y --no-install-recommends \
    && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && /usr/local/bin/python -m pip install --no-cache-dir --upgrade "setuptools>=78.1.1"

RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --create-home --shell /usr/sbin/nologin appuser

COPY --from=builder /opt/venv /opt/venv

COPY --chown=appuser:appgroup config.py ./
COPY --chown=appuser:appgroup api ./api
COPY --chown=appuser:appgroup ingestion ./ingestion
COPY --chown=appuser:appgroup retrieval ./retrieval
COPY --chown=appuser:appgroup llm ./llm
COPY --chown=appuser:appgroup ui ./ui

RUN mkdir -p /app/data/pdfs /app/data/visuals /app/vectorstore/chroma_db /app/logs /app/.cache/flashrank /home/appuser/.cache/chroma \
    && chown -R appuser:appgroup /app/data /app/vectorstore /app/logs /app/.cache /home/appuser/.cache

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
