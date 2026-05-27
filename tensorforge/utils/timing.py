"""Timing utilities."""

import time, functools, logging
from contextlib import contextmanager

logger = logging.getLogger(__name__)

@contextmanager
def timer(name="op"):
    s = time.perf_counter()
    yield
    logger.info(f"{name}: {(time.perf_counter()-s)*1000:.2f}ms")

def timed(fn):
    @functools.wraps(fn)
    def wrap(*a, **kw):
        s = time.perf_counter()
        r = fn(*a, **kw)
        logger.debug(f"{fn.__name__}: {(time.perf_counter()-s)*1000:.2f}ms")
        return r
    return wrap
