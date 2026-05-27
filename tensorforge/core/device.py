"""GPU device detection and management."""

import subprocess, json, logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

@dataclass
class GPUDevice:
    index: int
    name: str
    vram_total_mb: int
    vram_used_mb: int
    vram_free_mb: int
    compute_units: int
    clock_mhz: int
    temperature_c: Optional[float] = None
    power_w: Optional[float] = None

    @property
    def vram_total_gb(self) -> float:
        return self.vram_total_mb / 1024

    @property
    def vram_usage_pct(self) -> float:
        return (self.vram_used_mb / self.vram_total_mb * 100) if self.vram_total_mb > 0 else 0.0

    def to_dict(self) -> dict:
        return {"index": self.index, "name": self.name,
                "vram_total_gb": round(self.vram_total_gb, 1),
                "vram_usage_pct": round(self.vram_usage_pct, 1),
                "compute_units": self.compute_units, "clock_mhz": self.clock_mhz,
                "temperature_c": self.temperature_c, "power_w": self.power_w}

def detect_gpus() -> list:
    devices = []
    try:
        r = subprocess.run(["rocm-smi", "--showallinfo", "--json"],
                           capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            data = json.loads(r.stdout)
            for key, info in sorted(data.items()):
                if not key.startswith("card"):
                    continue
                idx = int(key.replace("card", ""))
                devices.append(GPUDevice(
                    index=idx,
                    name=info.get("Card series", "Unknown"),
                    vram_total_mb=int(info.get("VRAM Total Memory (B)", 0)) // (1024*1024),
                    vram_used_mb=int(info.get("VRAM Total Used Memory (B)", 0)) // (1024*1024),
                    vram_free_mb=int(info.get("VRAM Total Free Memory (B)", 0)) // (1024*1024),
                    compute_units=int(info.get("Compute Unit Count", 0)),
                    clock_mhz=int(info.get("Max Graphics Clock (MHz)", 0)),
                ))
    except Exception:
        pass
    return devices
