import pytest
from tensorforge.utils.validators import validate_model_name, parse_model_size, sanitize_prompt

class TestValidators:
    def test_model_name(self):
        assert validate_model_name("meta-llama/Llama-3-8B")
        assert validate_model_name("TheBloke/Llama-2-7B-GPTQ")
        assert not validate_model_name("invalid")
        assert not validate_model_name("")

    def test_parse_size(self):
        assert parse_model_size("Llama-3-8B") == 8.0
        assert parse_model_size("mistral-7B-v0.1") == 7.0
        assert parse_model_size("gpt-4") is None

    def test_sanitize(self):
        assert sanitize_prompt("  hello  ") == "hello"
        assert len(sanitize_prompt("x" * 100000, max_len=100)) == 100
