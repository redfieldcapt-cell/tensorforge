import pytest, tempfile, os
from tensorforge.utils.cache import ModelCache

class TestModelCache:
    def test_put_get(self):
        with tempfile.TemporaryDirectory() as d:
            cache = ModelCache(d)
            cache.put("test/model", "/path/to/model", 5000)
            assert cache.get("test/model") == "/path/to/model"

    def test_list(self):
        with tempfile.TemporaryDirectory() as d:
            cache = ModelCache(d)
            cache.put("m1", "/p1", 1000)
            cache.put("m2", "/p2", 2000)
            items = cache.list()
            assert len(items) == 2

    def test_missing(self):
        with tempfile.TemporaryDirectory() as d:
            cache = ModelCache(d)
            assert cache.get("nonexistent") is None
