import time
from tensorforge.monitoring.gpu_monitor import GPUMetrics

class TestGPUMetrics:
    def test_create(self):
        m = GPUMetrics(timestamp=time.time(), device_id=0,
                       gpu_util=75.0, mem_used_mb=8000, mem_total_mb=16000)
        assert m.mem_pct == 50.0

    def test_to_dict(self):
        m = GPUMetrics(timestamp=1.0, device_id=0, gpu_util=50.0,
                       mem_used_mb=100, mem_total_mb=200, temp_c=60.0)
        d = m.to_dict()
        assert d["gpu%"] == 50.0
        assert d["temp"] == 60.0

    def test_zero_mem(self):
        m = GPUMetrics(timestamp=1.0, device_id=0, mem_total_mb=0)
        assert m.mem_pct == 0.0
