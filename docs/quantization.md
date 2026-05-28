# Quantization Guide

## Supported Formats

| Format | Bits | VRAM Savings | Quality | Speed |
|--------|------|-------------|---------|-------|
| FP16   | 16   | Baseline    | Best    | Base  |
| INT8   | 8    | ~50%        | Good    | 1.2x  |
| GPTQ   | 4    | ~70%        | Good    | 1.3x  |
| AWQ    | 4    | ~70%        | Better  | 1.4x  |
| GGUF   | 4-8  | Varies      | Good    | CPU OK|

## Auto-Selection

```python
from tensorforge.quantization.optimizer import QuantOptimizer

opt = QuantOptimizer()
recs = opt.recommend(params_b=7.0, vram_gb=24.0)
for r in recs:
    print(f"{r['name']}: ~{r['est_gb']}GB [{'' if r['fits'] else 'OVER'}]")
```

## Manual GPTQ

```python
from tensorforge.quantization.gptq import quantize_gptq, GPTQConfig

quantize_gptq(
    model_path="meta-llama/Llama-3-8B",
    output_path="./llama-8b-gptq-4bit",
    config=GPTQConfig(bits=4, group_size=128),
)
```

## GGUF Export

```python
from tensorforge.quantization.gguf import export_gguf

export_gguf(
    model_path="meta-llama/Llama-3-8B",
    output_path="./llama-8b-Q4_K_M.gguf",
    quant="Q4_K_M",
)
```

## LoRA Merging

```python
from tensorforge.quantization.lora import merge_lora

merge_lora(
    base_path="meta-llama/Llama-3-8B",
    lora_path="./my-lora-adapter",
    output_path="./merged-model",
)
```
