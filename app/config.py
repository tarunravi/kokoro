# app/config.py
from pathlib import Path
import os

# Model ID - set via environment variable or use default
# Example: export MODEL_ID="hexgrad/Kokoro-82M" or your actual Kokoro model
MODEL_ID = os.getenv("MODEL_ID", "hexgrad/Kokoro-82M")

# Time (seconds) to keep model on GPU after last completed request
IDLE_TIMEOUT_SECONDS = 300  # 5 minutes

# How many requests can wait concurrently for GPU (beyond the running GPU request).
# If more than this many tasks are waiting, server returns HTTP 503 to avoid unbounded queue growth.
MAX_WAITING_REQUESTS = 50

# Time (seconds) to wait for the GPU lock to be acquired before giving up
GPU_LOCK_ACQUIRE_TIMEOUT = 10

# Per-inference timeout (sec). If generation takes longer, it will be cancelled
INFERENCE_TIMEOUT_SECONDS = 60

# If True, try to use 16-bit weights on GPU (float16)
USE_FLOAT16 = True

# Sample rate expected for output audio
SAMPLE_RATE = 24000

# Path to local cache dir for Transformers
HF_CACHE_DIR = str(Path.home() / ".cache" / "hf")
