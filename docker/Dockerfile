# Linux/amd64 only: the lab machines are x86.
# Built from the REPOSITORY ROOT, not from this folder:
#     docker build -f docker/Dockerfile -t <image> .
FROM --platform=linux/amd64 python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Everything the run needs is baked in. Nothing is downloaded at run time and
# the container never reaches the network.
COPY docker/README_IN_IMAGE.md /app/README.md
COPY src/model/ /app/src/
COPY docker/artifacts/ /app/artifacts/

# The grading machine mounts the root filesystem read-only; /tmp and /out are
# the only writable paths. Every library that wants a home directory or a
# cache is pointed at /tmp here, which is the single most common reason a
# container that works on a laptop dies on the grading machine.
ENV HOME=/tmp \
    MPLCONFIGDIR=/tmp/mpl \
    XDG_CACHE_HOME=/tmp/cache \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DATA_DIR=/data \
    OUT_DIR=/out

RUN useradd -m -u 10001 runner

# Create /out and /data now, owned by the runner. The graders mount over both,
# but one set of instructions starts the image with nothing mounted at all,
# and a non-root user cannot create a directory at the filesystem root. This
# makes the bare `docker run --rm <image>` work as well.
RUN mkdir -p /out /data && chown runner:runner /out /data

USER runner

ENTRYPOINT ["python", "/app/src/run.py"]
