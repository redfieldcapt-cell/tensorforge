"""Input validation utilities."""

import re
from typing import Optional

def validate_model_name(name: str) -> bool:
    """Validate HuggingFace model name format."""
    return bool(re.match(r"^[a-zA-Z0-9_-]+/[a-zA-Z0-9_.-]+$", name))

def validate_port(port: int) -> bool:
    return 1 <= port <= 65535

def validate_dtype(dtype: str) -> bool:
    return dtype in ("float32", "float16", "bfloat16", "int8", "int4")

def sanitize_prompt(prompt: str, max_len: int = 32000) -> str:
    """Sanitize prompt input."""
    prompt = prompt.strip()
    if len(prompt) > max_len:
        prompt = prompt[:max_len]
    return prompt

def parse_model_size(name: str) -> Optional[float]:
    """Extract parameter count from model name (e.g., 'Llama-3-8B' -> 8.0)."""
    match = re.search(r"(\d+\.?\d*)[bB]", name)
    if match:
        return float(match.group(1))
    return None
