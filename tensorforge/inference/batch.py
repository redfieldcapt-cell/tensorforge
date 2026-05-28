"""Dynamic batching engine."""

import time, logging, threading, queue
from typing import Optional, Callable
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

@dataclass
class BatchRequest:
    prompt: str
    max_tokens: int = 512
    temperature: float = 0.7
    result: Optional[object] = None
    event: threading.Event = field(default_factory=threading.Event)
    error: Optional[Exception] = None

class DynamicBatcher:
    """Batch multiple requests for efficient GPU utilization."""

    def __init__(self, engine, max_batch=8, max_wait_ms=50):
        self.engine = engine
        self.max_batch = max_batch
        self.max_wait_ms = max_wait_ms
        self._queue = queue.Queue()
        self._running = False

    def start(self):
        self._running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self._running = False

    def submit(self, prompt, max_tokens=512, temperature=0.7):
        req = BatchRequest(prompt=prompt, max_tokens=max_tokens, temperature=temperature)
        self._queue.put(req)
        req.event.wait(timeout=120)
        if req.error: raise req.error
        return req.result

    def _loop(self):
        while self._running:
            batch = []
            try:
                first = self._queue.get(timeout=0.1)
                batch.append(first)
                deadline = time.time() + self.max_wait_ms / 1000
                while len(batch) < self.max_batch and time.time() < deadline:
                    try:
                        batch.append(self._queue.get(timeout=max(0, deadline - time.time())))
                    except queue.Empty:
                        break
            except queue.Empty:
                continue

            for req in batch:
                try:
                    req.result = self.engine.generate(req.prompt, req.max_tokens, req.temperature)
                except Exception as e:
                    req.error = e
                finally:
                    req.event.set()
