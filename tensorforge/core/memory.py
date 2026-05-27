"""GPU memory pool manager."""

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class MemoryBlock:
    ptr: int
    size_bytes: int
    device_id: int
    tag: str = ""

    @property
    def size_mb(self) -> float:
        return self.size_bytes / (1024 * 1024)

class MemoryPool:
    def __init__(self, device_id: int = 0):
        self.device_id = device_id
        self._blocks = {}
        self._total = 0
        self._peak = 0
        self._next_id = 0

    def alloc(self, size_bytes: int, tag: str = "") -> MemoryBlock:
        block = MemoryBlock(ptr=self._next_id, size_bytes=size_bytes,
                           device_id=self.device_id, tag=tag)
        self._blocks[self._next_id] = block
        self._total += size_bytes
        self._peak = max(self._peak, self._total)
        self._next_id += 1
        return block

    def free(self, block: MemoryBlock):
        for bid, b in list(self._blocks.items()):
            if b.ptr == block.ptr:
                del self._blocks[bid]
                self._total -= block.size_bytes
                break

    def free_all(self):
        self._blocks.clear()
        self._total = 0

    @property
    def allocated_mb(self) -> float:
        return self._total / (1024 * 1024)

    def summary(self) -> dict:
        return {"device_id": self.device_id, "blocks": len(self._blocks),
                "allocated_mb": round(self.allocated_mb, 2), "peak_mb": round(self._peak / 1024 / 1024, 2)}
