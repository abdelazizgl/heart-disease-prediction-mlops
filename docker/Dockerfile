# ── Stage 1: Base image ──────────────────────────────────────────────────────
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# ── Stage 2: Install Python dependencies ─────────────────────────────────────
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# ── Stage 3: Copy application code ───────────────────────────────────────────
COPY src/serving/api.py src/serving/api.py
COPY src/features/feature_engineering.py src/features/feature_engineering.py
COPY models/ models/
COPY config/ config/

# Create necessary directories
RUN mkdir -p data/raw data/processed data/features reports

# ── Stage 4: Expose port and run ──────────────────────────────────────────────
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# Run FastAPI server
CMD ["uvicorn", "src.serving.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
