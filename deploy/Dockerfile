# NeuroRoute backend image (FastAPI + embedded Qdrant + ONNX/semantic pre-router).
# Build from the repository root:  docker compose -f deploy/docker-compose.yml build
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/opt/fastembed \
    NEUROROUTE_ENV=production \
    NEUROROUTE_STATE_DIR=/app/state

WORKDIR /app

COPY backend/requirements.lock backend/requirements.lock
RUN pip install --no-cache-dir -r backend/requirements.lock

COPY backend/ backend/
COPY eval/calibration.jsonl eval/test.jsonl eval/
COPY deploy/entrypoint.sh /usr/local/bin/neuroroute-entrypoint
RUN chmod +x /usr/local/bin/neuroroute-entrypoint \
    && rm -rf backend/tests backend/data/qdrant_db backend/data/traces.db

# Bake the embedding model into the image so the first request is not a cold download.
RUN python -c "from backend.app.config import load_config; \
from semantic_router.encoders import BM25Encoder, FastEmbedEncoder; \
FastEmbedEncoder(name=load_config().router.embedding_model); BM25Encoder()"

RUN useradd --create-home --uid 10001 neuroroute \
    && mkdir -p /app/state && chown -R neuroroute /app/state /opt/fastembed
USER neuroroute

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/health', timeout=4)"

ENTRYPOINT ["neuroroute-entrypoint"]
CMD ["uvicorn", "backend.app.main:app","--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers"]
