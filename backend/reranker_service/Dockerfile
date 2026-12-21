FROM python:3.11-slim

WORKDIR /app

# Install system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps — CPU-only PyTorch for smaller image
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Pre-download cross-encoder models at build time (~500MB each)
RUN pip install --no-cache-dir einops>=0.7.0 \
    && python -c "from sentence_transformers import CrossEncoder; CrossEncoder('jinaai/jina-reranker-v2-base-multilingual', trust_remote_code=True)" \
    && python -c "from sentence_transformers import CrossEncoder; CrossEncoder('BAAI/bge-reranker-v2-m3')"

# Copy service code (build context is reranker_service/)
COPY __init__.py /app/reranker_service/__init__.py
COPY app.py /app/reranker_service/app.py

# PyTorch CPU thread tuning — prevents Docker default of 1 thread
ENV OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCH_NUM_THREADS=4
# chunk_size=1000 chars ≈ 250+ tokens — must exceed that to avoid truncation
ENV CROSS_ENCODER_MAX_LENGTH=512

EXPOSE 8000

# 2 gunicorn workers with --preload for CoW model sharing (~600MB total vs ~1GB)
# Model loaded once in master, shared read-only across forked workers
# Railway sets $PORT dynamically; fall back to 8000 for local dev
CMD ["sh", "-c", "gunicorn reranker_service.app:app --bind 0.0.0.0:${PORT:-8000} --workers 2 --preload --timeout 120 --worker-class uvicorn.workers.UvicornWorker"]
