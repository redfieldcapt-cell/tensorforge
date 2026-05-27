# TensorForge

[![CI](https://github.com/redfieldcapt-cell/tensorforge/actions/workflows/ci.yml/badge.svg)](https://github.com/redfieldcapt-cell/tensorforge/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

Open-source GPU inference platform for deploying and scaling
AI models on high-performance accelerators. Built with ROCm
and PyTorch for production-ready LLM serving, quantization,
and real-time monitoring.

## Why TensorForge?

- **Zero-config deployment** -- Serve any HuggingFace model in 1 command
- **Smart quantization** -- Auto-select best format (FP16/INT8/INT4/GPTQ/AWQ)
- **Production-ready** -- Built-in batching, streaming, health checks
- **Observable** -- Prometheus metrics, GPU dashboards, request tracing
- **Multi-GPU** -- Tensor parallelism across AMD Instinct GPUs

## Quick Start

```bash
pip install tensorforge
forge serve --model meta-llama/Llama-3-8B --port 8000
```

## License

MIT
