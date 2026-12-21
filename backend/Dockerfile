# Ultra-slim Dockerfile for Railway
FROM python:3.11-slim

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 curl ffmpeg tesseract-ocr tesseract-ocr-eng \
    libcairo2 libpango-1.0-0 libpangocairo-1.0-0 libpangoft2-1.0-0 \
    libgdk-pixbuf-2.0-0 libffi-dev fonts-liberation \
    && rm -rf /var/lib/apt/lists/*

# Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# spaCy model for query router comparison detection + metadata filter extraction
# (~13MB, shared via CoW with --preload).
#
# PINNED VERSION: Must match Dockerfile.worker and SPACY_CORE_MODEL_VERSION
# in backend/app/platform/constants/ner_labels.py.
# Both API and celery-worker must use the identical model binary so that
# entity labels extracted at query time match those stored in Qdrant
# during enrichment. If these diverge, metadata filters silently fail.
RUN pip install --no-cache-dir https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl

# Copy app
COPY . .

# Run as non-root user for security
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# No heavy ML models downloaded at build time — all large models run on dedicated workers:
#   NER (en_leepi_ner) → celery-worker (Dockerfile.worker)
#   FastFit (doc_classifier_fastfit) → celery-worker (Dockerfile.worker)
#   Cross-Encoder (jina-reranker-v2) → reranker-worker (reranker_service/Dockerfile)
# API loads at runtime: DocLing (pip), spaCy en_core_web_sm (13MB, query router)

# Environment variables
ENV PYTHONUNBUFFERED=1 \
    ENVIRONMENT=production

# Run Alembic migrations then start the server.
# Gunicorn master process auto-restarts workers on SIGSEGV (exit 139).
# --max-requests recycles workers proactively to prevent memory leaks.
# Shell form required for Railway PORT variable expansion.
CMD python scripts/init_db.py && gunicorn app.main:app \
    -w ${GUNICORN_WORKERS:-2} \
    -k uvicorn.workers.UvicornWorker \
    --preload \
    --bind 0.0.0.0:${PORT:-8000} \
    --max-requests ${GUNICORN_MAX_REQUESTS:-5000} \
    --max-requests-jitter 500 \
    --timeout ${GUNICORN_TIMEOUT:-180} \
    --graceful-timeout 30 \
    --forwarded-allow-ips='*'
