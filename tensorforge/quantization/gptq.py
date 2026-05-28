"""GPTQ quantization support."""

import logging
from pathlib import Path
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class GPTQConfig:
    bits: int = 4
    group_size: int = 128
    desc_act: bool = True
    sym: bool = False

def quantize_gptq(model_path: str, output_path: str, config: GPTQConfig = None):
    config = config or GPTQConfig()
    logger.info(f"GPTQ quantizing {model_path} -> {config.bits}bit")
    from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
    qcfg = BaseQuantizeConfig(bits=config.bits, group_size=config.group_size,
                              desc_act=config.desc_act, sym=config.sym)
    model = AutoGPTQForCausalLM.from_pretrained(model_path, qcfg)
    model.quantize([])
    model.save_quantized(output_path)
    logger.info(f"Saved to {output_path}")
    return output_path

def load_gptq_model(path: str, device="cuda"):
    from auto_gptq import AutoGPTQForCausalLM
    from transformers import AutoTokenizer
    model = AutoGPTQForCausalLM.from_quantized(path, device_map=device)
    tok = AutoTokenizer.from_pretrained(path)
    return model, tok
