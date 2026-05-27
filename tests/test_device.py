import pytest
from unittest.mock import patch
from tensorforge.core.device import GPUDevice

class TestGPUDevice:
    def test_vram_gb(self):
        g = GPUDevice(0, "Test", 16384, 0, 16384, 60, 1500)
        assert g.vram_total_gb == 16.0

    def test_usage_pct(self):
        g = GPUDevice(0, "Test", 1000, 500, 500, 60, 1500)
        assert g.vram_usage_pct == 50.0

    def test_zero(self):
        g = GPUDevice(0, "Test", 0, 0, 0, 0, 0)
        assert g.vram_usage_pct == 0.0
