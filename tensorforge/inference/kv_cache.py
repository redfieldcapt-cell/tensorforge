"""Paged KV-cache for efficient generation."""

import torch
from dataclasses import dataclass

@dataclass
class CacheConfig:
    max_seq: int = 4096
    num_layers: int = 32
    num_heads: int = 32
    head_dim: int = 128
    page_size: int = 256
    dtype: str = "float16"

class PagedKVCache:
    def __init__(self, config, device="cuda:0"):
        self.cfg = config
        self.device = device
        self._dtype = getattr(torch, config.dtype)
        self._npages = (config.max_seq + config.page_size - 1) // config.page_size
        self._pages = {}
        self._free = list(range(self._npages))
        self._map = {}

    def set(self, pos, key, value):
        lp = pos // self.cfg.page_size
        off = pos % self.cfg.page_size
        if lp not in self._map:
            if not self._free: return False
            phys = self._free.pop(0)
            self._map[lp] = phys
            shape = (self.cfg.num_layers, self.cfg.num_heads, self.cfg.page_size, self.cfg.head_dim)
            self._pages[phys] = (torch.zeros(shape, dtype=self._dtype, device=self.device),
                                 torch.zeros(shape, dtype=self._dtype, device=self.device))
        phys = self._map[lp]
        k, v = self._pages[phys]
        k[:, :, off:off+1, :] = key
        v[:, :, off:off+1, :] = value
        return True

    def get(self, pos):
        lp = pos // self.cfg.page_size
        off = pos % self.cfg.page_size
        if lp not in self._map: return None, None
        k, v = self._pages[self._map[lp]]
        return k[:, :, off:off+1, :], v[:, :, off:off+1, :]

    def clear(self):
        for lp in list(self._map): self._free.append(self._map.pop(lp))
        self._pages.clear()

    @property
    def utilization(self):
        return (self._npages - len(self._free)) / self._npages
