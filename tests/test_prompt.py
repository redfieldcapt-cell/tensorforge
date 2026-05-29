import pytest
from tensorforge.inference.prompt import apply_template, list_templates

class TestPromptTemplates:
    def test_chat(self):
        msgs = [{"role": "user", "content": "hello"}]
        result = apply_template(msgs, "chat")
        assert "hello" in result

    def test_list(self):
        templates = list_templates()
        assert "chat" in templates
        assert "alpaca" in templates
        assert "llama3" in templates

    def test_empty(self):
        result = apply_template([], "chat")
        assert result == ""
