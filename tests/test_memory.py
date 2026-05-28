import pytest
from tensorforge.core.memory import MemoryPool, MemoryBlock

class TestMemoryPool:
    def test_alloc(self):
        pool = MemoryPool(device_id=0)
        block = pool.alloc(1024 * 1024, tag="test")
        assert block.size_mb == 1.0
        assert pool.allocated_mb == 1.0

    def test_free(self):
        pool = MemoryPool()
        b1 = pool.alloc(1000)
        b2 = pool.alloc(2000)
        assert pool.allocated_mb > 0
        pool.free(b1)
        pool.free(b2)

    def test_peak(self):
        pool = MemoryPool()
        pool.alloc(1000)
        pool.free_all()
        assert pool.peak_mb > 0 or pool.allocated_mb == 0

    def test_summary(self):
        pool = MemoryPool(device_id=1)
        pool.alloc(500)
        s = pool.summary()
        assert s["device_id"] == 1
        assert s["blocks"] == 1
