#!/usr/bin/env python3
"""Example: Multi-GPU tensor parallel inference."""

import torch
from tensorforge.inference.loader import ModelLoader

def multi_gpu_inference(model_name, gpu_ids=[0, 1]):
    devices = ",".join(str(g) for g in gpu_ids)
    loader = ModelLoader(cache_dir="~/.cache/tensorforge", dtype="float16")
    model, tok, info = loader.load(model_name, device_map="auto")
    print(f"Model loaded: {info.name} ({info.params_human})")
    print(f"GPU placement: {devices}")
    prompt = "The future of AI is"
    inputs = tok(prompt, return_tensors="pt").to("cuda:0")
    out = model.generate(**inputs, max_new_tokens=100, temperature=0.7)
    print(tok.decode(out[0], skip_special_tokens=True))

if __name__ == "__main__":
    multi_gpu_inference("meta-llama/Llama-3-8B")
