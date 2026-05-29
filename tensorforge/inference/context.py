"""Context window management."""

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class ContextWindow:
    max_tokens: int
    current_tokens: int = 0
    strategy: str = "sliding"

    @property
    def remaining(self) -> int:
        return self.max_tokens - self.current_tokens

    @property
    def utilization(self) -> float:
        return self.current_tokens / self.max_tokens if self.max_tokens > 0 else 0.0

def truncate_context(messages: list, max_tokens: int, strategy: str = "sliding") -> list:
    """Truncate conversation context to fit within token budget."""
    if strategy == "sliding":
        total = sum(len(m.get("content", "")) // 4 for m in messages)
        while total > max_tokens and len(messages) > 1:
            removed = messages.pop(0)
            total -= len(removed.get("content", "")) // 4
        return messages
    elif strategy == "keep_system":
        system = [m for m in messages if m.get("role") == "system"]
        other = [m for m in messages if m.get("role") != "system"]
        total = sum(len(m.get("content", "")) // 4 for m in system)
        while total + sum(len(m.get("content",""))//4 for m in other) > max_tokens and other:
            other.pop(0)
        return system + other
    return messages
