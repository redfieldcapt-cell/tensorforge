"""Data type management."""

import torch
from enum import Enum

class ComputeDType(str, Enum):
    FLOAT32 = "float32"
    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"
    INT8 = "int8"
    INT4 = "int4"

    @property
    def torch_dtype(self):
        return {"float32": torch.float32, "float16": torch.float16,
                "bfloat16": torch.bfloat16, "int8": torch.int8, "int4": torch.int8}[self.value]

    @property
    def is_quantized(self):
        return self.value in ("int8", "int4")

def auto_select_dtype(vram_gb: float, params_b: float):
    if vram_gb >= params_b * 2.4:
        return ComputeDType.FLOAT16
    elif vram_gb >= params_b * 1.2:
        return ComputeDType.INT8
    return ComputeDType.INT4
