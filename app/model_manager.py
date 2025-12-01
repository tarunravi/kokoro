# app/model_manager.py
"""
Responsible for safely loading the model, moving it between CPU/GPU, and
performing eviction on idle. Exposes a context manager for GPU residency.
"""
import asyncio
import traceback
from transformers import AutoModel, AutoTokenizer
import torch
from . import config, utils

# Shared model objects
tokenizer = None
model = None

# Residency state and synchronization
_residency_lock = asyncio.Lock()   # ensures atomic CPU/GPU move operations
_gpu_semaphore = asyncio.Semaphore(1)  # ensures only one active inference uses GPU residency at a time
_waiting_count_lock = asyncio.Lock()
_waiting_count = 0

# residency boolean and last completed request timestamp
_model_on_gpu = False
_last_completed_ts = utils.now_ts()

# Helper config getters
MODEL_ID = config.MODEL_ID
USE_FLOAT16 = config.USE_FLOAT16

# Public getters for state (read-only)
def is_model_on_gpu():
    return _model_on_gpu

def last_completed_ts():
    return _last_completed_ts

async def load_model_cpu():
    """
    Load model onto CPU memory. Idempotent if already in memory on CPU.
    Called at startup.
    """
    global tokenizer, model, _model_on_gpu
    if tokenizer is not None and model is not None:
        return
    
    dtype = torch.float16 if torch.cuda.is_available() and USE_FLOAT16 else torch.float32
    
    # Try using kokoro-tts package if available
    try:
        from kokoro_tts import Kokoro
        from huggingface_hub import snapshot_download
        import os
        import urllib.request
        
        print(f"[model_manager] Loading Kokoro model using kokoro-tts package: {MODEL_ID}")
        
        # Download model from Hugging Face for voices
        print(f"[model_manager] Downloading voices from Hugging Face...")
        model_dir = snapshot_download(MODEL_ID)
        voices_path = os.path.join(model_dir, "voices")
        print(f"[model_manager] Voices downloaded to: {voices_path}")
        
        # Download ONNX model and voices file from GitHub releases (kokoro-tts expects ONNX, not PyTorch)
        cache_dir = os.getenv("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
        onnx_dir = os.path.join(cache_dir, "kokoro-onnx")
        os.makedirs(onnx_dir, exist_ok=True)
        onnx_path = os.path.join(onnx_dir, "kokoro-v1.0.onnx")
        voices_file = os.path.join(onnx_dir, "voices-v1.0.bin")
        
        if not os.path.exists(onnx_path):
            print(f"[model_manager] Downloading ONNX model from GitHub releases...")
            urllib.request.urlretrieve(
                "https://github.com/nazdridoy/kokoro-tts/releases/download/v1.0.0/kokoro-v1.0.onnx",
                onnx_path
            )
            print(f"[model_manager] ONNX model downloaded to: {onnx_path}")
        else:
            print(f"[model_manager] Using cached ONNX model: {onnx_path}")
        
        if not os.path.exists(voices_file):
            print(f"[model_manager] Downloading voices file from GitHub releases...")
            urllib.request.urlretrieve(
                "https://github.com/nazdridoy/kokoro-tts/releases/download/v1.0.0/voices-v1.0.bin",
                voices_file
            )
            print(f"[model_manager] Voices file downloaded to: {voices_file}")
        else:
            print(f"[model_manager] Using cached voices file: {voices_file}")
        
        print(f"[model_manager] Initializing Kokoro with model_path={onnx_path}, voices_path={voices_file}")
        model = Kokoro(onnx_path, voices_file)
        
        tokenizer = None  # Kokoro handles tokenization internally
        _model_on_gpu = False
        print("[model_manager] Kokoro model loaded successfully!")
        return
    except ImportError as e:
        print(f"[model_manager] kokoro-tts package not found: {e}, trying transformers...")
    except Exception as e:
        print(f"[model_manager] kokoro-tts loading failed: {e}, trying transformers...")
        import traceback
        traceback.print_exc()
    
    # Fallback to transformers AutoModel
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True, trust_remote_code=True)
        model = AutoModel.from_pretrained(
            MODEL_ID,
            torch_dtype=dtype,
            device_map={"": "cpu"},
            trust_remote_code=True,
        )
    except Exception as e:
        print(f"[model_manager] Transformers loading failed: {e}")
        raise
    _model_on_gpu = False

async def safe_move_to_device(device: str):
    """
    Move model to device (cpu/cuda) in an atomic fashion.
    Uses _residency_lock to make transfers atomic and recoverable.
    On failure, reloads model from disk to get back to known-good state.
    """
    global model, _model_on_gpu
    async with _residency_lock:
        try:
            # If already on desired device, no-op
            target = device.lower()
            currently_on_gpu = _model_on_gpu
            if target == "cuda" and currently_on_gpu:
                return
            if target == "cpu" and not currently_on_gpu:
                return
            
            # Attempt to move
            torch_device = torch.device("cuda") if target == "cuda" else torch.device("cpu")
            if target == "cuda":
                print(f"[model_manager] Moving model from CPU to GPU")
            else:
                print(f"[model_manager] Moving model from GPU to CPU")
            model.to(torch_device)
            _model_on_gpu = (target == "cuda")
            if target == "cuda":
                print(f"[model_manager] Model moved to GPU successfully")
            else:
                print(f"[model_manager] Model moved to CPU successfully")
                
        except Exception as exc:
            # If anything goes wrong, try to recover by reloading the model
            try:
                print("[model_manager] Error moving model to device:", exc)
                traceback.print_exc()
                print("[model_manager] Reloading model from disk to recover.")
                
                utils.free_cuda_cache()
                
                # reload on CPU
                tokenizer_local = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
                dtype = torch.float16 if torch.cuda.is_available() and USE_FLOAT16 else torch.float32
                model_local = AutoModel.from_pretrained(
                    MODEL_ID,
                    torch_dtype=dtype,
                    device_map={"": "cpu"},
                )
                
                globals()["tokenizer"] = tokenizer_local
                globals()["model"] = model_local
                _model_on_gpu = False
            except Exception as exc2:
                print("[model_manager] Failed to reload model after transfer failure:", exc2)
                traceback.print_exc()
                raise

async def begin_gpu_session(max_waiting, acquire_timeout):
    """
    High-level helper for request lifecycle:
    - ensure waiting queue not full
    - acquire semaphore
    - if model not on GPU, move it (inside residency lock)
    returns True if session acquired, False if the server is busy
    Caller must call end_gpu_session() finally.
    """
    global _last_completed_ts, _model_on_gpu, _waiting_count
    
    # Check waiting queue
    async with _waiting_count_lock:
        if _waiting_count >= max_waiting:
            print(f"[model_manager] Queue full ({_waiting_count} waiting), rejecting request")
            return False
        _waiting_count += 1
        print(f"[model_manager] Request enqueued. Queue size: {_waiting_count}")
    
    try:
        # Acquire GPU semaphore with timeout
        try:
            await asyncio.wait_for(_gpu_semaphore.acquire(), timeout=acquire_timeout)
        except asyncio.TimeoutError:
            async with _waiting_count_lock:
                if _waiting_count > 0:
                    _waiting_count -= 1
            return False
        
        # Now we hold the semaphore; ensure residency
        if torch.cuda.is_available() and not _model_on_gpu:
            await safe_move_to_device("cuda")
        
        return True
    except Exception:
        try:
            await release_gpu_slot()
        except Exception:
            pass
        raise

async def release_gpu_slot():
    """Release the GPU semaphore and decrement waiting counter."""
    global _waiting_count
    try:
        _gpu_semaphore.release()
    except ValueError:
        pass
    
    async with _waiting_count_lock:
        if _waiting_count > 0:
            _waiting_count -= 1
            print(f"[model_manager] Request dequeued. Queue size: {_waiting_count}")

async def end_gpu_session(success: bool = True):
    """
    Mark a session done (release semaphore, update last_completed_ts).
    We do NOT automatically move the model to CPU here. Idle eviction will handle that.
    """
    global _last_completed_ts
    
    try:
        _gpu_semaphore.release()
    except ValueError:
        pass
    
    async with _waiting_count_lock:
        if _waiting_count > 0:
            _waiting_count -= 1
            print(f"[model_manager] Request dequeued. Queue size: {_waiting_count}")
    
    if success:
        _last_completed_ts = utils.now_ts()

async def idle_eviction_task(idle_timeout_seconds):
    """
    Background task that offloads model back to CPU after idle_timeout_seconds
    since the last *completed* request. Uses residency lock so it's atomic with move ops.
    """
    global _model_on_gpu
    
    while True:
        await asyncio.sleep(5)
        
        try:
            if _model_on_gpu:
                idle = utils.now_ts() - _last_completed_ts
                
                if idle >= idle_timeout_seconds:
                    async with _residency_lock:
                        # Double-check after acquiring lock
                        if _model_on_gpu and (utils.now_ts() - _last_completed_ts) >= idle_timeout_seconds:
                            print(f"[model_manager] Idle for {idle:.1f}s; moving model to CPU")
                            try:
                                model.to(torch.device("cpu"))
                            except Exception as e:
                                print("[model_manager] Eviction error:", e)
                            finally:
                                utils.free_cuda_cache()
                                _model_on_gpu = False
                                    
        except Exception as exc:
            print("[model_manager] Idle eviction loop error:", exc)
