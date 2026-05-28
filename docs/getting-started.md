# Getting Started

## Installation

```bash
pip install tensorforge
```

## Serve your first model

```bash
forge serve --model meta-llama/Llama-3-8B --port 8000
```

## Query the API

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hello, I am", "max_tokens": 100}'
```

## Python SDK

```python
from tensorforge.inference.engine import InferenceEngine

engine = InferenceEngine("meta-llama/Llama-3-8B", dtype="float16")
engine.load()
result = engine.generate("The meaning of life is", max_tokens=200)
print(result.text)
```
