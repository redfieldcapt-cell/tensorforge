# API Reference

## Endpoints

### POST /v1/completions

Generate text completions.

**Request:**
```json
{
  "prompt": "Once upon a time",
  "max_tokens": 512,
  "temperature": 0.7,
  "top_p": 0.9,
  "stop": ["\n\n"]
}
```

**Response:**
```json
{
  "text": "...",
  "tokens": 150,
  "latency_ms": 2340.5,
  "tokens_per_second": 64.1
}
```

### POST /v1/chat/completions

OpenAI-compatible chat endpoint.

**Request:**
```json
{
  "model": "default",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello!"}
  ],
  "max_tokens": 256,
  "temperature": 0.7
}
```

### GET /health

Health check endpoint.

### GET /stats

Engine statistics.
