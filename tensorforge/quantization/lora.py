"""LoRA adapter merging."""

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

def merge_lora(base_path: str, lora_path: str, output_path: str, dtype="float16"):
    """Merge LoRA weights into base model."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info(f"Merging LoRA: {base_path} + {lora_path}")
    base = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=getattr(torch, dtype),
                                                  device_map="cpu", trust_remote_code=True)
    model = PeftModel.from_pretrained(base, lora_path)
    model = model.merge_and_unload()

    Path(output_path).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_path)
    tok = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
    tok.save_pretrained(output_path)
    logger.info(f"Merged model saved to {output_path}")
    return output_path
