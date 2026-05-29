"""Simple terminal dashboard for GPU monitoring."""

import time, os, logging
from tensorforge.monitoring.gpu_monitor import GPUMonitor

logger = logging.getLogger(__name__)

class TerminalDashboard:
    def __init__(self, monitor: GPUMonitor, refresh_ms: int = 500):
        self.monitor = monitor
        self.refresh = refresh_ms / 1000

    def run(self):
        self.monitor.start()
        try:
            while True:
                self._render()
                time.sleep(self.refresh)
        except KeyboardInterrupt:
            self.monitor.stop()

    def _render(self):
        os.system("clear" if os.name != "nt" else "cls")
        m = self.monitor.latest
        if not m:
            print("Waiting for data...")
            return

        bar_len = 40
        gpu_fill = int(m.gpu_util / 100 * bar_len)
        mem_fill = int(m.mem_pct / 100 * bar_len)

        print("=" * 60)
        print("  TENSORFORGE GPU MONITOR")
        print("=" * 60)
        print(f"  Device: {m.device_id}")
        print(f"  GPU:    [{'='*gpu_fill}{' '*(bar_len-gpu_fill)}] {m.gpu_util:.1f}%")
        print(f"  MEM:    [{'='*mem_fill}{' '*(bar_len-mem_fill)}] {m.mem_used_mb}/{m.mem_total_mb}MB ({m.mem_pct:.1f}%)")
        print(f"  TEMP:   {m.temp_c:.1f}C")
        print(f"  POWER:  {m.power_w:.1f}W")
        print("=" * 60)

        s = self.monitor.summary()
        if s:
            print(f"  Samples: {s.get('samples', 0)} | Avg GPU: {s.get('avg_gpu%', 0)}% | Max Temp: {s.get('max_temp', 0)}C")
