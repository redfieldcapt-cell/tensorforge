import pytest
from tensorforge.core.dtype import ComputeDType, auto_select_dtype

class TestDType:
    def test_enum(self):
        assert ComputeDType.FLOAT16.value == "float16"
        assert ComputeDType.INT8.is_quantized
        assert not ComputeDType.FLOAT16.is_quantized

    def test_auto_select(self):
        assert auto_select_dtype(vram_gb=80, params_b=7) == ComputeDType.FLOAT16
        assert auto_select_dtype(vram_gb=24, params_b=13) == ComputeDType.INT8
        assert auto_select_dtype(vram_gb=8, params_b=13) == ComputeDType.INT4
