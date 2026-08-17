# syntax=docker/dockerfile:1
# Submission / hidden-eval image: HGB + MiniLM + MobileNet baked in. Pass 2 off by default.
FROM python:3.11-slim-bookworm

ARG BUILD_PASS2=0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface \
    TRANSFORMERS_CACHE=/cache/huggingface \
    TORCH_HOME=/cache/torch \
    STAGE1_PASS2=0 \
    HF_HUB_OFFLINE=0

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts

# Trained boundary model (must exist in build context — see README submission checklist).
COPY models/boundary_hgb.joblib ./models/boundary_hgb.joblib

RUN pip install --upgrade pip \
 && pip install -e . \
 && pip install "uvicorn[standard]>=0.30.0"

# Embedders for offline serve after build (needs network once at `docker build`).
RUN python scripts/download_models_serve.py \
 && if [ "$BUILD_PASS2" = "1" ]; then python scripts/download_models.py; fi \
 && echo "HF cache ready"

ENV HF_HUB_OFFLINE=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
