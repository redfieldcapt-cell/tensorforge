"""Real-time GPU metrics collection."""

import time, json, logging, threading
from typing import Optional, Callable
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class GPUMetrics:
    timestamp: float
    device_id: int
    gpu_util: float = 0.0
    mem_used_mb: int = 0
    mem_total_mb: int = 0
    temp_c: float = 0.0
    power_w: float = 0.0

    @property
    def mem_pct(self):
        return (self.mem_used_mb / self.mem_total_mb * 100) if self.mem_total_mb > 0 else 0.0

    def to_dict(self):
        return {"ts": self.timestamp, "gpu%": self.gpu_util,
                "mem%": round(self.mem_pct, 1), "temp": self.temp_c, "power": self.power_w}

class GPUMonitor:
    def __init__(self, device_id=0, interval=1.0, callback=None):
        self.device_id = device_id
        self.interval = interval
        self.callback = callback
        self._history = []
        self._running = False

    def start(self):
        self._running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self._running = False

    def _loop(self):
        while self._running:
            m = self._collect()
            if m:
                self._history.append(m)
                if self.callback:
                    try: self.callback(m)
                    except: pass
            time.sleep(self.interval)

    def _collect(self):
        try:
            r = __import__("subprocess").run(
                ["rocm-smi", "-d", str(self.device_id), "--showuse", "--showtemp", "--showpower", "--json"],
                capture_output=True, text=True, timeout=5)
            if r.returncode != 0: return None
            d = json.loads(r.stdout).get(f"card{self.device_id}", {})
            return GPUMetrics(timestamp=time.time(), device_id=self.device_id,
                gpu_util=_pf(d.get("GPU use (%)")),
                mem_used_mb=_pm(d.get("GPU Memory Used (B)")),
                mem_total_mb=_pm(d.get("GPU Memory Total (B)")),
                temp_c=_pf(d.get("Temperature (Sensor edge) (C)")),
                power_w=_pf(d.get("Average Graphics Package Power (W)")))
        except: return None

    @property
    def latest(self):
        return self._history[-1] if self._history else None

    def summary(self):
        if not self._history: return {}
        temps = [m.temp_c for m in self._history if m.temp_c > 0]
        return {"samples": len(self._history),
                "avg_gpu%": round(sum(m.gpu_util for m in self._history)/len(self._history), 1),
                "max_temp": max(temps) if temps else 0}

def _pf(v):
    try: return float(str(v).replace("%","").strip())
    except: return 0.0
def _pm(v):
    try: return int(v) // (1024*1024)
    except: return 0
