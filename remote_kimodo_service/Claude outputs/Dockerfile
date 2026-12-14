# syntax=docker/dockerfile:1.7
#
# Kimodo service for the DGX Spark (`kaspar`: aarch64, GB10, CUDA 13). ONE container:
# kimodo_service.py with the Kimodo model and the LLM2Vec/Llama-3 text encoder both
# loaded in-process, exactly as the venv runs it today.
#
# It is requirements.txt's venv recipe inside an image. The service code is bind-mounted
# by docker-compose.yml, so `git pull` + `docker compose restart` picks up new code.
#
# Not upstream's Dockerfile (nvcr.io/nvidia/pytorch:24.10-py3): CUDA 12.6, older than the
# GB10; upstream MotionCorrection has no aarch64 support; its lockfile pins numpy<2.
#
# Build contexts (docker-compose.yml passes them):
#   .           this folder, only requirements.txt is used (see .dockerignore)
#   wheels      ~/wheels        the scenepic aarch64 wheel
#   kimodo_src  ~/kimodo-src    kimodo with the aarch64 MotionCorrection patches

FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    HOME=/tmp

# Python 3.12 (Ubuntu 24.04's) matches the cp312 scenepic wheel and the working venv.
# cmake + build-essential: kimodo's MotionCorrection C++ extension is compiled in step 3.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-dev build-essential cmake git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv \
    && pip install --upgrade pip setuptools wheel

# 1. torch FIRST: the PyPI CUDA 13 aarch64 build the working venv uses. The wheel brings
#    its own CUDA libraries; only the driver comes from the host (nvidia-container-toolkit).
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install torch==2.13.0 \
    && python -c "import torch; assert (torch.version.cuda or '').startswith('13'), torch.version.cuda"

# 2. scenepic from Malte's prebuilt wheel (PyPI has no aarch64 wheel; the sdist lacks scenepic.min.js).
RUN --mount=type=bind,from=wheels,target=/wheels \
    --mount=type=cache,target=/root/.cache/pip \
    pip install /wheels/scenepic-1.1.2-cp312-cp312-linux_aarch64.whl

# 3. kimodo from the aarch64-patched source, not the git URL.
COPY --from=kimodo_src . /opt/kimodo-src
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-build-isolation /opt/kimodo-src

# 4. the service's own pins (fastapi, uvicorn, pydantic, numpy).
COPY requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r /tmp/requirements.txt

# Fail the build, not the show, if a later step swapped in a CPU-only torch.
RUN python -c "import torch, kimodo, fastapi, uvicorn; assert torch.version.cuda, 'CPU-only torch'; print('ok', torch.__version__, torch.version.cuda)"

# Runtime: everything in this one process, nothing fetched at start once cached.
ENV HF_HOME=/opt/huggingface_cache \
    TEXT_ENCODER_MODE=local \
    LOCAL_CACHE=true

WORKDIR /app

# /health only answers once the model is loaded: `docker compose ps` then shows
# starting -> healthy, or unhealthy if the process hangs.
HEALTHCHECK --interval=10s --timeout=3s --start-period=5m --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9000/health', timeout=2)"

CMD ["python", "kimodo_service.py", "--host", "127.0.0.1", "--port", "9000"]
