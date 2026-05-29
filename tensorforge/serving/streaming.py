"""SSE streaming response handler."""

import json, time, logging
from typing import Generator

logger = logging.getLogger(__name__)

class SSEStream:
    """Server-Sent Events stream for token streaming."""

    def __init__(self, request_id: str, model: str):
        self.request_id = request_id
        self.model = model
        self._created = int(time.time())

    def format_token(self, token: str, finish_reason: str = None) -> str:
        chunk = {
            "id": f"chatcmpl-{self.request_id}",
            "object": "chat.completion.chunk",
            "created": self._created,
            "model": self.model,
            "choices": [{
                "index": 0,
                "delta": {"content": token},
                "finish_reason": finish_reason,
            }]
        }
        return f"data: {json.dumps(chunk)}\n\n"

    def stream_tokens(self, gen: Generator[str, None, None]):
        for token in gen:
            yield self.format_token(token)
        yield self.format_token("", finish_reason="stop")
        yield "data: [DONE]\n\n"
