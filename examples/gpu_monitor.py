#!/usr/bin/env python3
"""Example: Monitor GPU metrics in real-time."""

import time
from tensorforge.monitoring.gpu_monitor import GPUMonitor

def on_metrics(m):
    print(f"GPU{m.device_id}: {m.gpu_util:.1f}% | "
          f"MEM: {m.mem_used_mb}/{m.mem_total_mb}MB ({m.mem_pct:.1f}%) | "
          f"TEMP: {m.temp_c}C | PWR: {m.power_w}W")

monitor = GPUMonitor(device_id=0, interval=0.5, callback=on_metrics)
monitor.start()
try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    monitor.stop()
    print("\nSummary:", monitor.summary())
