"""Rate limiting and request logging."""

import time, logging

logger = logging.getLogger(__name__)

class RateLimiter:
    def __init__(self, rpm=60, tpm=100000):
        self.rpm = rpm
        self.tpm = tpm
        self._req_times = []
        self._token_counts = []

    def check(self, tokens=0):
        now = time.time()
        cutoff = now - 60
        self._req_times = [t for t in self._req_times if t > cutoff]
        self._token_counts = [(t,c) for t,c in self._token_counts if t > cutoff]
        if len(self._req_times) >= self.rpm: return False
        if sum(c for _,c in self._token_counts) + tokens > self.tpm: return False
        self._req_times.append(now)
        if tokens > 0: self._token_counts.append((now, tokens))
        return True

class RequestLogger:
    def __init__(self):
        self._log = []

    def log(self, method, path, status, duration_ms, tokens=0):
        self._log.append({"t": time.time(), "m": method, "p": path,
                          "s": status, "ms": round(duration_ms, 2), "tok": tokens})
        if len(self._log) > 10000:
            self._log = self._log[-5000:]

    def recent(self, n=100):
        return self._log[-n:]

    def stats(self):
        if not self._log: return {}
        durs = [r["ms"] for r in self._log]
        return {"total": len(self._log), "avg_ms": round(sum(durs)/len(durs), 2)}
