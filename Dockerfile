FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# Install minimal system dependencies for builds/healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to keep image compact for 8GB RAM environments
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY pyproject.toml README.md* ./
COPY src ./src

RUN pip install --no-cache-dir .

# Ensure data directories exist for persistent mounts
RUN mkdir -p /app/data/raw /app/data/processed /app/data/chroma /app/eval/results

EXPOSE 8000 8501

CMD ["uvicorn", "docintel.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
