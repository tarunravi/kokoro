# Kokoro TTS Service

Production-hardened FastAPI server for Kokoro text-to-speech with GPU management and idle eviction.

## Features

- **Atomic CPU/GPU transfers** - No half-loaded model states
- **Idle eviction** - Automatically offloads model to CPU after configurable timeout (default 5 minutes)
- **Bounded request queue** - Limits concurrent waiting requests to prevent unbounded growth
- **Per-inference timeout** - Kills runaway inferences
- **VRAM monitoring** - Uses `pynvml` for GPU memory checks when available
- **Safe reload-on-failure** - Recovers from transfer failures by reloading from disk

## Quick Start

### Local Development

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the server:
```bash
python -m app.main
# or
uvicorn app.main:app --host 0.0.0.0 --port 8080
```

The server will start on `http://localhost:8080`.

### Docker Deployment

Build and run with Docker:

```bash
docker-compose up --build
```

## Configuration

Edit `app/config.py` or set environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_ID` | `"rvc-remsky/Kokoro-82M"` | Hugging Face model identifier |
| `IDLE_TIMEOUT_SECONDS` | `300` | Seconds before evicting model to CPU |
| `MAX_WAITING_REQUESTS` | `50` | Max concurrent waiting requests |
| `GPU_LOCK_ACQUIRE_TIMEOUT` | `10` | Seconds to wait for GPU lock |
| `INFERENCE_TIMEOUT_SECONDS` | `60` | Per-inference timeout |
| `USE_FLOAT16` | `True` | Use 16-bit weights on GPU |
| `SAMPLE_RATE` | `24000` | Output audio sample rate |

## API Endpoints

### POST `/tts`

Generate speech from text.

**Request:**
```json
{
  "text": "Hello, world!",
  "voice": "optional_voice_id",
  "speed": 1.0
}
```

**Response:**
- `200 OK`: Returns WAV audio bytes (`audio/wav`)
- `400 Bad Request`: Invalid input
- `503 Service Unavailable`: Too many concurrent requests
- `504 Gateway Timeout`: Inference timeout
- `500 Internal Server Error`: Server error

### GET `/health`

Health check endpoint.

**Response:**
```json
{
  "status": "ok",
  "model_loaded": true,
  "model_on_gpu": false
}
```

## Architecture

### Model Lifecycle

1. **Startup**: Model loaded on CPU
2. **Request arrives**: Acquires GPU slot, moves model to GPU if needed
3. **Inference**: Runs generation with timeout protection
4. **Completion**: Updates last activity timestamp
5. **Idle eviction**: Background task moves model to CPU after timeout

## Production Considerations

### GPU Memory

- Pre-check VRAM before loading (uses `pynvml` if available)
- Automatic cleanup on failures
- Idle eviction frees GPU memory

### Scaling

- Run one worker per GPU (recommended)
- Use larger GPUs or model quantization for larger models
- Consider request batching for throughput

## Troubleshooting

### Model not loading

- Check Hugging Face access (may need `huggingface_hub` login)
- Verify GPU availability: `torch.cuda.is_available()`
- Check disk space for model cache

### GPU OOM errors

- Reduce `MAX_WAITING_REQUESTS`
- Enable `USE_FLOAT16` (if not already)
- Reduce `IDLE_TIMEOUT_SECONDS` for faster eviction
- Use smaller model or quantization

## Development

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run with auto-reload
uvicorn app.main:app --reload --host 0.0.0.0 --port 8080
```

### Testing

```bash
# Health check
curl http://localhost:8080/health

# Generate speech
curl -X POST http://localhost:8080/tts \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello, world!"}' \
  --output output.wav
```

## Notes

- The model API (`model.generate()`) may need adjustment based on the actual Kokoro model interface
- For Windows, `pynvml` is optional (falls back to PyTorch memory APIs)
