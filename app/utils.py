# app/utils.py
import time
import gc
import torch

try:
    import pynvml
    NVML_AVAILABLE = True
    pynvml.nvmlInit()
except Exception:
    NVML_AVAILABLE = False

def free_cuda_cache():
    """
    Free CUDA caches and run GC. This helps reduce retained memory fragments.
    """
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    gc.collect()

def get_gpu_memory_info(device_index: int = 0):
    """
    Return (free_bytes, total_bytes) for a GPU device. Uses pynvml if available,
    otherwise falls back to best-effort torch APIs. If no GPU, returns (0,0).
    """
    if not torch.cuda.is_available():
        return 0, 0
    
    if NVML_AVAILABLE:
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return info.free, info.total
    
    try:
        # torch.cuda.mem_get_info exists in newer versions; fallback to reserved/allocated heuristics
        if hasattr(torch.cuda, "mem_get_info"):
            free, total = torch.cuda.mem_get_info(device_index)
            return free, total
        else:
            # Fallback approximate: total = device properties total memory, free = total - allocated
            props = torch.cuda.get_device_properties(device_index)
            total = props.total_memory
            allocated = torch.cuda.memory_allocated(device_index)
            reserved = torch.cuda.memory_reserved(device_index)
            free = total - max(allocated, reserved)
            return max(free, 0), total
    except Exception:
        return 0, 0

def now_ts():
    return time.time()



