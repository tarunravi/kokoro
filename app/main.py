# app/main.py
import asyncio
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel
from . import config, model_manager, inference, utils
import uvicorn

app = FastAPI(title="Kokoro TTS Service")

class TTSRequest(BaseModel):
    text: str
    voice: str = None
    speed: float = 1.0

@app.on_event("startup")
async def startup():
    # Load model on CPU (non-blocking - server will start even if model fails)
    try:
        await model_manager.load_model_cpu()
        print("[startup] Model loaded on CPU successfully.")
    except Exception as e:
        print(f"[startup] Warning: Model loading failed: {e}")
        print("[startup] Server will start but TTS endpoint will return errors until model is loaded.")
    
    # Ensure GPU is clean at startup
    utils.free_cuda_cache()
    
    # start background eviction task
    asyncio.create_task(model_manager.idle_eviction_task(config.IDLE_TIMEOUT_SECONDS))
    
    print("[startup] Server started. Eviction watcher running.")

@app.post("/tts")
async def tts_endpoint(req: TTSRequest):
    # Basic validation
    if not req.text or not req.text.strip():
        raise HTTPException(status_code=400, detail="text is required")
    
    # Run generation
    result, status = await inference.generate_audio(req.text, voice=req.voice, speed=req.speed)
    
    if status != 200:
        raise HTTPException(status_code=status, detail=result.get("reason", "error"))
    
    # return raw wav bytes
    wav = result["wav_bytes"]
    return Response(content=wav, media_type="audio/wav")

@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "ok",
        "model_loaded": model_manager.tokenizer is not None and model_manager.model is not None,
        "model_on_gpu": model_manager.is_model_on_gpu()
    }

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8080, workers=1)
