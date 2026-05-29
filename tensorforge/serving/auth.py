"""API authentication middleware."""

import time, logging, hashlib, secrets
from typing import Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

@dataclass
class APIKey:
    key: str
    name: str
    created: float = field(default_factory=time.time)
    requests: int = 0
    rate_limit: int = 1000  # per hour

    def check(self) -> bool:
        self.requests += 1
        return self.requests <= self.rate_limit

class AuthManager:
    def __init__(self):
        self._keys: dict[str, APIKey] = {}

    def create_key(self, name: str, rate_limit: int = 1000) -> APIKey:
        raw = f"tf_{secrets.token_hex(24)}"
        key = APIKey(key=raw, name=name, rate_limit=rate_limit)
        self._keys[raw] = key
        return key

    def validate(self, token: str) -> Optional[APIKey]:
        key = self._keys.get(token)
        if key and key.check():
            return key
        return None

    def revoke(self, token: str) -> bool:
        return self._keys.pop(token, None) is not None

    def list_keys(self) -> list:
        return [{"name": k.name, "requests": k.requests, "limit": k.rate_limit}
                for k in self._keys.values()]
