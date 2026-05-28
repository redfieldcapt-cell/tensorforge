"""Quantization optimizer — auto-select best format."""

import logging
from pathlib import Path
from typing import Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class QuantResult:
    path: str
    format: str
    bits: int
    size_mb: float
    perplexity: Optional[float] = None

class QuantOptimizer:
    """Automatically select and apply best quantization for target VRAM."""

    FORMATS = [
        {"name": "gptq-4bit", "bits": 4, "vram_factor": 0.3},
        {"name": "awq-4bit", "bits": 4, "vram_factor": 0.3},
        {"name": "int8", "bits": 8, "vram_factor": 0.55},
        {"name": "fp16", "bits": 16, "vram_factor": 1.0},
    ]

    def recommend(self, params_b: float, vram_gb: float) -> list:
        scored = []
        for fmt in self.FORMATS:
            est_gb = params_b * fmt["vram_factor"]
            fits = est_gb <= vram_gb * 0.85
            scored.append({**fmt, "est_gb": round(est_gb, 1), "fits": fits})
        return sorted(scored, key=lambda x: (not x["fits"], x["bits"]))

    def auto_quantize(self, model_path: str, output_dir: str, vram_gb: float,
                      params_b: float, fmt: str = "auto") -> QuantResult:
        if fmt == "auto":
            recs = self.recommend(params_b, vram_gb)
            best = next((r for r in recs if r["fits"]), recs[-1])
            fmt = best["name"]

        out = str(Path(output_dir) / f"{Path(model_path).name}-{fmt}")
        logger.info(f"Quantizing: {model_path} -> {fmt}")

        if "gptq" in fmt:
            from tensorforge.quantization.gptq import quantize_gptq, GPTQConfig
            quantize_gptq(model_path, out, GPTQConfig(bits=4))
            return QuantResult(path=out, format="gptq", bits=4, size_mb=_dir_size_mb(out))
        elif "awq" in fmt:
            from tensorforge.quantization.awq import quantize_awq, AWQConfig
            quantize_awq(model_path, out, AWQConfig(bits=4))
            return QuantResult(path=out, format="awq", bits=4, size_mb=_dir_size_mb(out))
        else:
            return QuantResult(path=model_path, format="fp16", bits=16, size_mb=_dir_size_mb(model_path))

def _dir_size_mb(path):
    total = 0
    for f in Path(path).rglob("*"):
        if f.is_file(): total += f.stat().st_size
    return round(total / 1024 / 1024, 1)
