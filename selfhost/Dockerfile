# GPU runtime for the official Wan2.2 TI2V-5B inference code.
# Build from the repository root: docker build -f selfhost/Dockerfile -t wan22-selfhost .
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-devel

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    WAN_ROOT=/workspace/Wan2.2 \
    WAN_CHECKPOINT_DIR=/workspace/models/Wan2.2-TI2V-5B \
    WAN_OUTPUT_DIR=/workspace/outputs \
    WAN_UPLOAD_DIR=/workspace/uploads

RUN apt-get update && apt-get install -y --no-install-recommends \
    git git-lfs ffmpeg build-essential ninja-build && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/Wan2.2
COPY . /workspace/Wan2.2

# flash-attn needs the already-installed PyTorch/CUDA toolchain at build time.
RUN pip install --upgrade pip setuptools wheel && \
    grep -v '^flash_attn$' requirements.txt > /tmp/requirements-no-flash-attn.txt && \
    pip install -r /tmp/requirements-no-flash-attn.txt && \
    pip install flash-attn --no-build-isolation && \
    pip install -r selfhost/requirements-api.txt

RUN mkdir -p /workspace/models /workspace/outputs /workspace/uploads
EXPOSE 8000

CMD ["uvicorn", "selfhost.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
