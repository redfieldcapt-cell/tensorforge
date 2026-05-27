"""Core inference engine."""

import time, logging, threading
from typing import Optional, Generator
from dataclasses import dataclass
import torch
from tensorforge.inference.loader import ModelLoader, ModelInfo

logger = logging.getLogger(__name__)

@dataclass
class GenResult:
    text: str
    tokens: int
    latency_ms: float
    tps: float
    finish_reason: str = "stop"

class InferenceEngine:
    def __init__(self, model_name, device_id=0, dtype="float16",
                 max_batch=8, quantization=None):
        self.model_name = model_name
        self.device_id = device_id
        self.dtype = dtype
        self.quantization = quantization
        self._loader = ModelLoader(cache_dir=str(__import__("pathlib").Path.home()/".cache/tensorforge"),
                                   dtype=dtype)
        self._model = None
        self._tok = None
        self._info = None
        self._loaded = False
        self._stats = {"requests": 0, "tokens": 0, "total_ms": 0.0}

    def load(self):
        model, tok, info = self._loader.load(self.model_name, self.quantization)
        self._model, self._tok, self._info = model, tok, info
        self._loaded = True
        logger.info(f"Engine ready: {info.name} ({info.params_human})")

    def generate(self, prompt, max_tokens=512, temperature=0.7,
                 top_p=0.9, stop=None):
        if not self._loaded:
            raise RuntimeError("Not loaded")
        start = time.perf_counter()
        inputs = self._tok(prompt, return_tensors="pt", truncation=True,
                           max_length=self._info.max_seq_length - max_tokens).to(self._model.device)
        input_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=max_tokens,
                temperature=max(temperature, 1e-7), top_p=top_p,
                do_sample=temperature > 0, pad_token_id=self._tok.pad_token_id)
        gen_ids = out[0][input_len:]
        text = self._tok.decode(gen_ids, skip_special_tokens=True)
        elapsed = (time.perf_counter() - start) * 1000
        n = len(gen_ids)
        tps = n / (elapsed / 1000) if elapsed > 0 else 0
        self._stats["requests"] += 1
        self._stats["tokens"] += n
        self._stats["total_ms"] += elapsed
        return GenResult(text=text, tokens=n, latency_ms=round(elapsed, 2), tps=round(tps, 2))

    def generate_stream(self, prompt, max_tokens=512, temperature=0.7):
        from transformers import TextIteratorStreamer
        inputs = self._tok(prompt, return_tensors="pt", truncation=True,
                           max_length=self._info.max_seq_length - max_tokens).to(self._model.device)
        streamer = TextIteratorStreamer(self._tok, skip_prompt=True, skip_special_tokens=True)
        kw = {**inputs, "max_new_tokens": max_tokens, "temperature": max(temperature, 1e-7),
              "do_sample": temperature > 0, "streamer": streamer}
        t = threading.Thread(target=self._model.generate, kwargs=kw)
        t.start()
        for tok in streamer:
            yield tok
        t.join()

    @property
    def stats(self):
        return {"model": self.model_name, "loaded": self._loaded, **self._stats}

    def unload(self):
        if self._loaded:
            self._loader.unload(self.model_name)
            self._model = self._tok = None
            self._loaded = False
