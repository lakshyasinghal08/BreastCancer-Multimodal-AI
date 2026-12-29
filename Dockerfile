# Production Docker image for MammoSense FastAPI + PyTorch CPU Inference API
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MAMMOSENSE_ENV=production \
    MAMMOSENSE_HOST=0.0.0.0 \
    MAMMOSENSE_DEVICE=cpu \
    MPLCONFIGDIR=/tmp/matplotlib \
    TORCH_HOME=/tmp/torch

WORKDIR /app

# Install CPU-only PyTorch first to avoid multi-GB CUDA dependencies
RUN pip install --upgrade pip setuptools wheel && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install -r backend/requirements.txt

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY backend/ ./backend/
COPY configs/ ./configs/
COPY outputs/splits/ ./outputs/splits/
COPY outputs/final_experiments/ ./outputs/final_experiments/

# Install src + backend as first-class packages with zero sys.path hacks
RUN pip install --no-deps --no-build-isolation .

EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
