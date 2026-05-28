"""GGUF export support."""

import logging, subprocess, os
from pathlib import Path

logger = logging.getLogger(__name__)

def export_gguf(model_path: str, output_path: str, quant: str = "Q4_K_M"):
    logger.info(f"Exporting {model_path} -> GGUF ({quant})")
    script = Path(os.environ.get("LLAMA_CPP_PATH", "")) / "convert_hf_to_gguf.py"
    if not script.exists():
        raise FileNotFoundError("llama.cpp not found. Set LLAMA_CPP_PATH")
    subprocess.run(["python3", str(script), model_path, "--outfile", output_path,
                    "--outtype", quant], check=True)
    logger.info(f"Saved: {output_path}")
    return output_path

def load_gguf_model(path: str, n_ctx=4096, n_gpu_layers=-1):
    from llama_cpp import Llama
    model = Llama(model_path=path, n_ctx=n_ctx, n_gpu_layers=n_gpu_layers, verbose=False)
    return model
