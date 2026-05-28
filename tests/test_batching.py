import pytest
from unittest.mock import MagicMock
from tensorforge.inference.batch import DynamicBatcher, BatchRequest

class TestBatchRequest:
    def test_create(self):
        req = BatchRequest(prompt="hello", max_tokens=100)
        assert req.prompt == "hello"
        assert req.max_tokens == 100
        assert req.result is None
