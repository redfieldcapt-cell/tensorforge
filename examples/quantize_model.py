#!/usr/bin/env python3
"""Example: Auto-quantize model for target VRAM."""

from tensorforge.quantization.optimizer import QuantOptimizer

optimizer = QuantOptimizer()

# Get recommendations for 24GB VRAM
recs = optimizer.recommend(params_b=7.0, vram_gb=24.0)
print("Recommendations for 7B model on 24GB:")
for r in recs:
    status = "FITS" if r["fits"] else "TOO BIG"
    print(f"  {r['name']}: ~{r['est_gb']}GB [{status}]")

# Auto quantize
result = optimizer.auto_quantize(
    model_path="meta-llama/Llama-3-8B",
    output_dir="./quantized",
    vram_gb=24.0,
    params_b=8.0,
)
print(f"\nQuantized: {result.path} ({result.format}, {result.bits}bit, {result.size_mb}MB)")
