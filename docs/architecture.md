# Architecture

## System Overview

```
+-------------------+     +-------------------+     +-------------------+
|   CLI (forge)     |---->|  Inference Engine |---->|  GPU Hardware     |
+-------------------+     +-------------------+     +-------------------+
        |                         |                         |
        v                         v                         v
+-------------------+     +-------------------+     +-------------------+
|  Config Manager   |     |  Model Loader     |     |  Memory Pool      |
+-------------------+     +-------------------+     +-------------------+
        |                         |                         |
        v                         v                         v
+-------------------+     +-------------------+     +-------------------+
|  HTTP Server      |     |  Quantizer        |     |  GPU Monitor      |
+-------------------+     +-------------------+     +-------------------+
```

## Components

### Core Layer
- **GPUDevice**: Hardware abstraction and detection
- **MemoryPool**: VRAM allocation tracking
- **ComputeDType**: Data type management

### Inference Layer
- **ModelLoader**: HuggingFace model loading with caching
- **InferenceEngine**: Generation with streaming and batching
- **PagedKVCache**: Memory-efficient attention cache
- **Sampler**: Advanced sampling (top-k, top-p, repetition penalty)

### Serving Layer
- **FastAPI App**: OpenAI-compatible HTTP API
- **DynamicBatcher**: Request coalescing for throughput
- **RateLimiter**: Token bucket rate limiting

### Quantization Layer
- **GPTQ/AWQ**: Weight quantization
- **GGUF**: llama.cpp compatible export
- **LoRA Merge**: Adapter weight merging
- **QuantOptimizer**: Auto-format selection

### Monitoring Layer
- **GPUMonitor**: Real-time hardware metrics
- **MetricsExporter**: Prometheus integration
