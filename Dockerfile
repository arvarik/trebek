FROM python:3.15-slim-trixie@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e

# Prevent prompts during apt installation and ensure unbuffered python output
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKDIR /app

# Install system dependencies and apply Debian security updates
# git is required for whisperx/pyannote dependencies, ffmpeg for audio extraction
RUN apt-get update && \
    apt-get upgrade -y && \
    apt-get install -y --no-install-recommends ffmpeg git && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Upgrade pip and install GPU transcription and speaker diarization dependencies
# (whisperx >=3.8 pulls PyTorch ~=2.8 with CUDA 12.8 runtime wheels on Linux x86_64)
RUN pip install --no-cache-dir --root-user-action=ignore --upgrade pip && \
    pip install --no-cache-dir --root-user-action=ignore whisperx pyannote.audio

# Install runtime dependencies from pyproject.toml without the package itself.
# This layer is cached as long as dependency versions don't change.
COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir --root-user-action=ignore pydantic pydantic-settings structlog google-genai rich

# Now copy the application source and install the package
COPY trebek/ ./trebek/
RUN pip install --no-cache-dir --root-user-action=ignore .

# We run as root by default to avoid permission issues when mounting host volumes
# like input_videos and trebek.db. Users mapping to network drives should ensure
# POSIX locking support for SQLite WAL mode.
ENTRYPOINT ["trebek"]
