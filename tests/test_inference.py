import pytest
from unittest.mock import MagicMock, patch

class TestInferenceEngine:
    def test_not_loaded(self):
        from tensorforge.inference.engine import InferenceEngine
        engine = InferenceEngine("test-model")
        with pytest.raises(RuntimeError, match="Not loaded"):
            engine.generate("test")

    def test_stats_empty(self):
        from tensorforge.inference.engine import InferenceEngine
        engine = InferenceEngine("test-model")
        s = engine.stats
        assert s["model"] == "test-model"
        assert s["loaded"] == False
        assert s["requests"] == 0
