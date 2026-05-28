import pytest
from tensorforge.quantization.optimizer import QuantOptimizer

class TestQuantOptimizer:
    def test_recommend(self):
        opt = QuantOptimizer()
        recs = opt.recommend(7.0, 24.0)
        assert len(recs) > 0
        assert any(r["fits"] for r in recs)

    def test_recommend_small_vram(self):
        opt = QuantOptimizer()
        recs = opt.recommend(70.0, 8.0)
        assert not all(r["fits"] for r in recs)
