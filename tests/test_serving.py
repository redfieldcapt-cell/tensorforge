import pytest
from unittest.mock import MagicMock

class TestSSEStream:
    def test_format_token(self):
        from tensorforge.serving.streaming import SSEStream
        s = SSEStream("test123", "test-model")
        result = s.format_token("hello")
        assert "data:" in result
        assert "hello" in result

    def test_format_final(self):
        from tensorforge.serving.streaming import SSEStream
        s = SSEStream("test123", "test-model")
        result = s.format_token("", finish_reason="stop")
        assert "stop" in result

class TestAuth:
    def test_create_key(self):
        from tensorforge.serving.auth import AuthManager
        mgr = AuthManager()
        key = mgr.create_key("test", rate_limit=100)
        assert key.name == "test"
        assert key.key.startswith("tf_")

    def test_validate(self):
        from tensorforge.serving.auth import AuthManager
        mgr = AuthManager()
        key = mgr.create_key("test")
        assert mgr.validate(key.key) is not None
        assert mgr.validate("invalid") is None

    def test_revoke(self):
        from tensorforge.serving.auth import AuthManager
        mgr = AuthManager()
        key = mgr.create_key("test")
        assert mgr.revoke(key.key)
        assert mgr.validate(key.key) is None
