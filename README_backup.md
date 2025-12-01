# Kokoro TTS Service

Production-hardened FastAPI server for Kokoro text-to-speech with GPU management, idle eviction, and multi-node coordination via Redis.

## Features

- **Atomic CPU/GPU transfers** - No half-loaded model states
- **Idle eviction** - Automatically offloads model to CPU after configurable timeout (default 5 minutes)
- **Bounded request queue** - Limits concurrent waiting requests to prevent unbounded growth
- **Per-inference timeout** - Kills runaway inferences
- **VRAM monitoring** - Uses `pynvml` for GPU memory checks when available
- **Safe reload-on-failure** - Recovers from transfer failures by reloading from disk
- **Multi-node coordination** - Redis-based distributed locking for multi-node deployments
- **Single-node mode** - Works without Redis for simple deployments

## Quick Start

### Single-Node Mode (No Redis)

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

### Multi-Node Mode (With Redis)

1. Start Redis (using Docker Compose):
```bash
docker-compose up -d redis
```

2. Set environment variables:
```bash
export USE_REDIS_COORDINATOR=true
export REDIS_HOST=localhost
export REDIS_PORT=6379
```

3. Run multiple instances:
```bash
# Terminal 1
uvicorn app.main:app --host 0.0.0.0 --port 8080

# Terminal 2
uvicorn app.main:app --host 0.0.0.0 --port 8081
```

Only one node will hold the model on GPU at a time, coordinated via Redis.

### Docker Deployment

Build and run with Docker Compose (includes Redis):

```bash
docker-compose up --build
```

This starts both Redis and the Kokoro service. The service is configured to use Redis coordination automatically.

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
| `USE_REDIS_COORDINATOR` | `false` | Enable Redis-based multi-node coordination |
| `REDIS_HOST` | `localhost` | Redis host |
| `REDIS_PORT` | `6379` | Redis port |
| `REDIS_LOCK_TIMEOUT` | `600` | Redis lock expiration (seconds) |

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
  "model_on_gpu": false,
  "redis_enabled": false
}
```

## Architecture

### Single-Node Mode

- Each process manages its own model residency
- Uses asyncio locks and semaphores for thread safety
- Idle eviction runs in background task

### Multi-Node Mode (Redis)

- Redis provides distributed lock for GPU residency
- Only one node can hold the model on GPU at a time
- Lock is refreshed during active use and released on eviction
- Nodes coordinate automatically via Redis keys

### Model Lifecycle

1. **Startup**: Model loaded on CPU
2. **Request arrives**: Acquires GPU slot, moves model to GPU if needed
3. **Inference**: Runs generation with timeout protection
4. **Completion**: Updates last activity timestamp
5. **Idle eviction**: Background task moves model to CPU after timeout

## Production Considerations

### Multiple Workers / Multiple Machines

- **Single-node**: Run one worker per GPU (recommended)
- **Multi-node**: Use Redis coordinator (included)
- **Load balancer**: Route requests to healthy nodes

### GPU Memory

- Pre-check VRAM before loading (uses `pynvml` if available)
- Automatic cleanup on failures
- Idle eviction frees GPU memory

### Monitoring

Consider adding:
- Prometheus metrics (request count, queue length, GPU memory)
- Grafana dashboards
- Logging aggregation

### Scaling

- Horizontal: Add more nodes with Redis coordinator
- Vertical: Use larger GPUs or model quantization
- Batching: Implement request batching for throughput

## Troubleshooting

### Model not loading

- Check Hugging Face access (may need `huggingface_hub` login)
- Verify GPU availability: `torch.cuda.is_available()`
- Check disk space for model cache

### Redis connection errors

- Verify Redis is running: `redis-cli ping`
- Check `REDIS_HOST` and `REDIS_PORT` environment variables
- Ensure network connectivity between nodes and Redis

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

## License

[Add your license here]

## Notes

- The model API (`model.generate()`) may need adjustment based on the actual Kokoro model interface
- For Windows, `pynvml` is optional (falls back to PyTorch memory APIs)
- Redis coordinator requires Redis 6.0+ for atomic operations

