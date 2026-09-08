# Base image with CUDA + PyTorch already installed, matches L4 GPUs (Ada, supports bf16)
# FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime
FROM us-docker.pkg.dev/deeplearning-platform-release/gcr.io/huggingface-pytorch-training-cu121.2-3.transformers.4-42.ubuntu2204.py310

WORKDIR /app

# Forcing python to stream its logs, so that the error is visible even in case of a fatal crash
ENV PYTHONUNBUFFERED=1

# Asking pytorch to dynamically expand memory segments
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# System deps some of these libs occasionally want at build time
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*


# Copy requirements and install them
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy files
COPY model_objects.py .
COPY training_script.py .

# torchrun handles RANK / LOCAL_RANK / WORLD_SIZE for a single-node job.
# Set --nproc_per_node to match the GPU count on your chosen Vertex machine type
# (e.g. 4 for a machine with 4x L4). For multi-node jobs you'd instead need to
# parse Vertex's CLUSTER_SPEC env var into MASTER_ADDR/MASTER_PORT/RANK/WORLD_SIZE.
ENTRYPOINT ["torchrun", "--nproc_per_node=4", "training_script.py"]
