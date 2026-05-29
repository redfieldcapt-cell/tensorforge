"""Model and tokenizer caching."""

import os, json, hashlib, logging
from pathlib import Path

logger = logging.getLogger(__name__)

CACHE_DIR = Path.home() / ".cache" / "tensorforge"

class ModelCache:
    def __init__(self, cache_dir: str = None):
        self.dir = Path(cache_dir or CACHE_DIR)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.dir / "index.json"
        self._index = self._load_index()

    def _load_index(self) -> dict:
        if self._index_path.exists():
            return json.loads(self._index_path.read_text())
        return {}

    def _save_index(self):
        self._index_path.write_text(json.dumps(self._index, indent=2))

    def get(self, model: str) -> str:
        return self._index.get(model, {}).get("path")

    def put(self, model: str, path: str, size_mb: float = 0):
        self._index[model] = {"path": path, "size_mb": size_mb}
        self._save_index()

    def list(self) -> list:
        return [{"name": k, **v} for k, v in self._index.items()]

    def clean(self, keep_gb: float = 50.0):
        total = sum(v.get("size_mb", 0) for v in self._index.values()) / 1024
        if total <= keep_gb:
            return
        sorted_items = sorted(self._index.items(), key=lambda x: x[1].get("size_mb", 0))
        while total > keep_gb and sorted_items:
            name, info = sorted_items.pop(0)
            path = Path(info["path"])
            if path.exists():
                import shutil
                shutil.rmtree(path)
            total -= info.get("size_mb", 0) / 1024
            del self._index[name]
        self._save_index()
