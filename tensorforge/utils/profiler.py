"""GPU memory and compute profiler."""

import time, logging, torch
from dataclasses import dataclass, field
from contextlib import contextmanager

logger = logging.getLogger(__name__)

@dataclass
class ProfileResult:
    name: str
    duration_ms: float
    gpu_mem_peak_mb: float
    gpu_mem_current_mb: float
    cpu_mem_mb: float

    def to_dict(self):
        return {"name": self.name, "duration_ms": round(self.duration_ms, 2),
                "gpu_peak_mb": round(self.gpu_mem_peak_mb, 2),
                "gpu_current_mb": round(self.gpu_mem_current_mb, 2),
                "cpu_mb": round(self.cpu_mem_mb, 2)}

class GPUProfiler:
    def __init__(self):
        self._results = []

    @contextmanager
    def profile(self, name: str):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            mem_before = torch.cuda.memory_allocated() / 1024 / 1024
        else:
            mem_before = 0

        start = time.perf_counter()
        yield
        elapsed = (time.perf_counter() - start) * 1000

        if torch.cuda.is_available():
            peak = torch.cuda.max_memory_allocated() / 1024 / 1024
            current = torch.cuda.memory_allocated() / 1024 / 1024
        else:
            peak = current = 0

        result = ProfileResult(name=name, duration_ms=elapsed,
                               gpu_mem_peak_mb=peak, gpu_mem_current_mb=current,
                               cpu_mem_mb=0)
        self._results.append(result)
        logger.info(f"Profile {name}: {elapsed:.1f}ms, GPU peak: {peak:.1f}MB")
        yield result

    @property
    def results(self):
        return self._results

    def summary(self):
        if not self._results: return {}
        return {"total_ms": sum(r.duration_ms for r in self._results),
                "peak_gpu_mb": max(r.gpu_mem_peak_mb for r in self._results),
                "operations": len(self._results)}
