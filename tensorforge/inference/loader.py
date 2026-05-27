"""Model loader with HuggingFace integration."""

import os, logging
from pathlib import Path
from typing import Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class ModelInfo:
    name: str
    architecture: str
    dtype: str
    parameters: int
    quantization: Optional[str] = None
    max_seq_length: int = 4096

    @property
    def params_human(self):
        if self.parameters >= 1e9: return f"{self.parameters/1e9:.1f}B"
        return f"{self.parameters/1e6:.0f}M"

class ModelLoader:
    def __init__(self, cache_dir: str, device="cuda", dtype="float16"):
        self.cache_dir = cache_dir
        self.device = device
        self.dtype = dtype
        self._cache = {}

    def load(self, name, quantization=None, **kw):
        if name in self._cache:
            return self._cache[name]
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

        path = name if Path(name).exists() else self._download(name)
        config = AutoConfig.from_pretrained(path, trust_remote_code=True)
        load_kw = {"torch_dtype": getattr(torch, self.dtype), "device_map": "auto",
                   "trust_remote_code": True}

        if quantization == "int8":
            from transformers import BitsAndBytesConfig
            load_kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        elif quantization == "int4":
            from transformers import BitsAndBytesConfig
            load_kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=getattr(torch, self.dtype))

        model = AutoModelForCausalLM.from_pretrained(path, **load_kw)
        model.eval()
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        params = sum(p.numel() for p in model.parameters())
        info = ModelInfo(name=name, architecture=getattr(config,"model_type","unknown"),
                        dtype=self.dtype, parameters=params, quantization=quantization,
                        max_seq_length=getattr(config,"max_position_embeddings",4096))
        self._cache[name] = (model, tok, info)
        logger.info(f"Loaded {info.name} ({info.params_human})")
        return model, tok, info

    def _download(self, name):
        from huggingface_hub import snapshot_download
        local = os.path.join(self.cache_dir, name.replace("/","_"))
        if Path(local).exists(): return local
        return snapshot_download(repo_id=name, local_dir=local)

    def unload(self, name):
        import torch
        if name in self._cache:
            model, _, _ = self._cache.pop(name)
            del model
            torch.cuda.empty_cache()
