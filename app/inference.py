# app/inference.py
import asyncio
import io
import traceback
from . import model_manager, config, utils
import soundfile as sf
import torch

INFERENCE_TIMEOUT = config.INFERENCE_TIMEOUT_SECONDS
SAMPLE_RATE = config.SAMPLE_RATE

async def generate_audio(request_text: str, voice: str = None, speed: float = 1.0):
    """
    High-level inference call:
    - Acquires GPU session (with waiting limits)
    - Runs a generate call within INFERENCE_TIMEOUT
    - Handles exceptions and ensures end_gpu_session is called
    Returns: (result_dict, status_code)
    """
    acquired = await model_manager.begin_gpu_session(
        max_waiting=config.MAX_WAITING_REQUESTS,
        acquire_timeout=config.GPU_LOCK_ACQUIRE_TIMEOUT,
    )
    
    if not acquired:
        # server busy
        return {"status": "busy", "reason": "Too many concurrent requests, try again later."}, 503
    
    success = False
    try:
        # Tokenizer and model are module-level objects
        tk = model_manager.tokenizer
        model = model_manager.model
        
        if model is None:
            return {"status": "error", "reason": "Model not loaded"}, 500
        
        device = "cuda" if model_manager.is_model_on_gpu() and torch.cuda.is_available() else "cpu"
        
        # wrap generation in asyncio.wait_for to implement per-inference timeout
        loop = asyncio.get_event_loop()
        
        # define a blocking call to run in executor if necessary
        def blocking_generate():
            # Check if this is a Kokoro model (has create method)
            if hasattr(model, 'create'):
                # Kokoro API - create(text, voice, speed, lang, phonemes, trim)
                # If no voice specified, get the first available voice
                selected_voice = voice
                if not selected_voice:
                    if hasattr(model, 'get_voices'):
                        available_voices = model.get_voices()
                        if available_voices:
                            selected_voice = available_voices[0]
                        else:
                            selected_voice = None  # Let Kokoro use default
                    else:
                        selected_voice = None  # Let Kokoro use default
                
                audio_array, sample_rate = model.create(
                    text=request_text,
                    voice=selected_voice,
                    speed=speed,
                    lang="en-us",
                    trim=True
                )
                # Convert numpy array to tensor
                import numpy as np
                out = torch.from_numpy(audio_array).float()
                return out, sample_rate
            elif hasattr(model, 'generate'):
                # Standard transformers
                if tk is not None:
                    inputs = tk(request_text, return_tensors="pt")
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    out = model.generate(**inputs, voice=voice, speed=speed)
                else:
                    out = model.generate(request_text, voice=voice, speed=speed)
                return out, SAMPLE_RATE
            else:
                raise ValueError("Model does not have create or generate method")
        
        # If model is on GPU and generate is fast, it may still be synchronous; run it safely in executor
        try:
            # run in default executor to avoid blocking event loop
            audio_tensor = await asyncio.wait_for(
                loop.run_in_executor(None, blocking_generate), 
                timeout=INFERENCE_TIMEOUT
            )
        except asyncio.TimeoutError:
            # inference timed out
            # best-effort: attempt to move model back to CPU to free GPU for other requests
            await model_manager.end_gpu_session(success=False)
            # we do not automatically offload the model here; eviction will evaluate
            return {"status": "error", "reason": "Inference timeout"}, 504
        
        # convert to WAV bytes
        wav_io = io.BytesIO()
        # Handle both Kokoro (returns tuple) and standard models
        if isinstance(audio_tensor, tuple):
            arr, sample_rate = audio_tensor
            if isinstance(arr, torch.Tensor):
                arr = arr.cpu().numpy()
        else:
            arr = audio_tensor.cpu().numpy() if isinstance(audio_tensor, torch.Tensor) else audio_tensor
            sample_rate = SAMPLE_RATE
        
        sf.write(wav_io, arr, sample_rate, format="WAV")
        wav_io.seek(0)
        
        success = True
        return {"status": "ok", "wav_bytes": wav_io.read()}, 200
        
    except Exception as exc:
        traceback.print_exc()
        return {"status": "error", "reason": str(exc)}, 500
    finally:
        try:
            await model_manager.end_gpu_session(success=success)
        except Exception:
            pass


