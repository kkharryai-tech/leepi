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

# Pre-download embedding model at build time (~80MB) — avoids cold starts
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy service code (build context is agent_service/)
COPY agent_service/ /app/agent_service/

# Non-root user for security
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# 2 workers with --preload for CoW embedding model sharing
# --timeout 300 (5min) because Gemini video processing can be slow
CMD ["sh", "-c", "gunicorn agent_service.app:app --bind 0.0.0.0:${PORT:-8000} --workers 2 --preload --timeout 300 --worker-class uvicorn.workers.UvicornWorker"]
