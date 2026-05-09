# ===========================================================================
# Dockerfile — Offline Bilingual (Persian/English) OCR Pipeline
# ===========================================================================
#
# Base:    PyTorch 2.1.0, CUDA 12.1, cuDNN 8, Python 3.10 (Ubuntu 22.04)
# App:     Qwen2-VL VLM + pdfplumber + pdf2image (poppler)
# Runtime: Non-root user, volume-mounted model weights
#
# Build:   docker compose build
# Run:     docker compose run ocr --input /data/input/doc.pdf \
#                                  --output /data/output/result.md
# ===========================================================================

# ---------------------------------------------------------------------------
# Stage 1: Base image with CUDA + Python
# ---------------------------------------------------------------------------
# Using the official PyTorch runtime image gives us:
#   - Python 3.10, pip, CUDA 12.1, cuDNN 8, torch + torchvision pre-installed
#   - Graceful CPU fallback when no NVIDIA GPU is present
# ---------------------------------------------------------------------------
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime AS base

# Prevent interactive prompts during apt-get
ENV DEBIAN_FRONTEND=noninteractive

# ---------------------------------------------------------------------------
# Stage 2: System dependencies
# ---------------------------------------------------------------------------
# poppler-utils is REQUIRED by pdf2image (wraps pdftoppm for PDF→image).
# libgl1 and libglib2 are needed by OpenCV (cv2) used in ocr_engine.py.
# ---------------------------------------------------------------------------
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        poppler-utils \
        libgl1-mesa-glx \
        libglib2.0-0 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# Stage 3: Application user (non-root for security)
# ---------------------------------------------------------------------------
# Create a dedicated user so the pipeline never runs as root.
# Pre-create the cache and output directories with correct ownership.
# ---------------------------------------------------------------------------
ARG APP_USER=appuser
ARG APP_UID=1000
ARG APP_GID=1000

RUN groupadd --gid ${APP_GID} ${APP_USER} && \
    useradd --uid ${APP_UID} --gid ${APP_GID} --create-home ${APP_USER}

# ---------------------------------------------------------------------------
# Stage 4: Hugging Face cache configuration
# ---------------------------------------------------------------------------
# HF_HOME controls where transformers downloads/caches model weights.
# This directory is volume-mounted at runtime so weights persist on the
# host and are NEVER baked into the image (~4 GB saved).
# ---------------------------------------------------------------------------
ENV HF_HOME=/app/.cache/huggingface
ENV TRANSFORMERS_OFFLINE=1
ENV HF_HUB_ENABLE_HF_TRANSFER=1

# ---------------------------------------------------------------------------
# Stage 5: Python dependencies (cached layer — changes infrequently)
# ---------------------------------------------------------------------------
WORKDIR /app

# Copy requirements first to maximise Docker layer cache hit rate.
# Only a change to requirements.txt will invalidate this expensive layer.
COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir opencv-python-headless accelerate qwen-vl-utils

# ---------------------------------------------------------------------------
# Stage 6: Application code (changes frequently — thin layer)
# ---------------------------------------------------------------------------
COPY . /app/

# Ensure the non-root user owns the entire application tree,
# including the cache directory mount-point and the output directory.
# NOTE: /data/output matches the volume mount in docker-compose.yml.
RUN mkdir -p ${HF_HOME} /data/output && \
    chown -R ${APP_USER}:${APP_USER} /app /data/output

# ---------------------------------------------------------------------------
# Stage 7: Runtime configuration
# ---------------------------------------------------------------------------
# Switch to non-root user for all subsequent commands
USER ${APP_USER}

# The entrypoint is the pipeline's CLI.  All docker run / compose arguments
# after the image name are forwarded as CLI args to main.py.
#
# Examples:
#   docker compose run ocr --input /data/input/doc.pdf --output /data/output/out.md
#   docker compose run ocr --input /data/input/scan.jpg --output /data/output/out.md -e pdfplumber
ENTRYPOINT ["python", "main.py"]

# Default: show help when no arguments are passed
CMD ["--help"]
