# Build from repository root:
# docker build --platform linux/amd64 -f docker/Dockerfile -t <image> .
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install \
    --index-url https://pypi.org/simple \
    --default-timeout=300 \
    --retries=10 \
    -r requirements.txt

COPY docker/README_IN_IMAGE.md /app/README.md
COPY src/model/ /app/src/
COPY docker/artifacts/ /app/artifacts/
COPY models/pause_adapter/ /app/models/pause_adapter/
COPY sample_out/figures/training_curve.png /app/evaluation/figures/training_curve.png
COPY app.py /app/app.py

ENV HOME=/tmp \
    HF_HOME=/tmp/hf \
    MPLCONFIGDIR=/tmp/mpl \
    XDG_CACHE_HOME=/tmp/cache \
    TORCH_HOME=/tmp/torch \
    NUMBA_CACHE_DIR=/tmp/numba \
    GRADIO_TEMP_DIR=/tmp/gradio \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DATA_DIR=/data \
    OUT_DIR=/out \
    PORT=7860

RUN useradd -m -u 10001 runner \
    && mkdir -p /out /data

USER runner

EXPOSE 7860
HEALTHCHECK --interval=10s --timeout=3s --start-period=90s --retries=6 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/', timeout=2)" || exit 1

ENTRYPOINT ["python", "/app/app.py"]
