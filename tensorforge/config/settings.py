"""Application settings."""

import yaml, logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)
CONFIG_DIR = Path.home() / ".config" / "tensorforge"

@dataclass
class ForgeConfig:
    device_id: int = 0
    memory_fraction: float = 0.9
    default_dtype: str = "float16"
    max_batch_size: int = 32
    max_seq_length: int = 4096
    cache_dir: str = str(Path.home() / ".cache" / "tensorforge")
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    cors_origins: list = field(default_factory=lambda: ["*"])
    metrics_enabled: bool = True
    metrics_port: int = 9090
    log_level: str = "INFO"

    def to_dict(self):
        return {"gpu": {"device_id": self.device_id, "memory_fraction": self.memory_fraction},
                "model": {"default_dtype": self.default_dtype, "max_batch_size": self.max_batch_size,
                          "max_seq_length": self.max_seq_length, "cache_dir": self.cache_dir},
                "server": {"host": self.host, "port": self.port, "workers": self.workers},
                "monitoring": {"metrics_port": self.metrics_port, "log_level": self.log_level}}

    @classmethod
    def from_dict(cls, d):
        g, m, s, mo = d.get("gpu",{}), d.get("model",{}), d.get("server",{}), d.get("monitoring",{})
        return cls(device_id=g.get("device_id",0), memory_fraction=g.get("memory_fraction",0.9),
                   default_dtype=m.get("default_dtype","float16"), max_batch_size=m.get("max_batch_size",32),
                   max_seq_length=m.get("max_seq_length",4096), cache_dir=m.get("cache_dir",cls.cache_dir),
                   host=s.get("host","0.0.0.0"), port=s.get("port",8000), workers=s.get("workers",1),
                   metrics_port=mo.get("metrics_port",9090), log_level=mo.get("log_level","INFO"))

def load_config(path=None):
    p = Path(path) if path else CONFIG_DIR / "config.yaml"
    if not p.exists():
        return ForgeConfig()
    try:
        with open(p) as f:
            return ForgeConfig.from_dict(yaml.safe_load(f) or {})
    except Exception:
        return ForgeConfig()

def save_config(cfg, path=None):
    p = Path(path) if path else CONFIG_DIR / "config.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        yaml.dump(cfg.to_dict(), f, default_flow_style=False)
