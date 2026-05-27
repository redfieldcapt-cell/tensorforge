"""Prometheus metrics exporter."""

import logging
logger = logging.getLogger(__name__)

try:
    from prometheus_client import Counter, Gauge, Histogram, start_http_server
    PROM = True
except ImportError:
    PROM = False

class MetricsExporter:
    def __init__(self, port=9090, prefix="tensorforge"):
        self.port = port
        self._started = False
        if not PROM: return
        self.reqs = Counter(f"{prefix}_requests_total", "Requests", ["ep", "status"])
        self.lat = Histogram(f"{prefix}_latency_seconds", "Latency", ["ep"],
                             buckets=[0.01, 0.05, 0.1, 0.5, 1.0, 5.0])
        self.toks = Counter(f"{prefix}_tokens_total", "Tokens", ["model"])
        self.gpu_util = Gauge(f"{prefix}_gpu_util", "GPU util", ["dev"])
        self.gpu_mem = Gauge(f"{prefix}_gpu_mem", "GPU mem", ["dev"])

    def start(self):
        if not PROM or self._started: return
        try:
            start_http_server(self.port)
            self._started = True
        except OSError as e:
            logger.error(f"Metrics failed: {e}")

    def record(self, ep, status, lat_s):
        if PROM:
            self.reqs.labels(ep=ep, status=status).inc()
            self.lat.labels(ep=ep).observe(lat_s)

    def update_gpu(self, dev, util, mem):
        if PROM:
            d = str(dev)
            self.gpu_util.labels(dev=d).set(util)
            self.gpu_mem.labels(dev=d).set(mem)
