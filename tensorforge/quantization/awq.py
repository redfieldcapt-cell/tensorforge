"""AWQ quantization support."""

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class AWQConfig:
    bits: int = 4
    group_size: int = 128
    zero_point: bool = True

def quantize_awq(model_path: str, output_path: str, config: AWQConfig = None):
    config = config or AWQConfig()
    logger.info(f"AWQ quantizing {model_path} -> {config.bits}bit")
    from awq import AutoAWQForCausalLM
    from transformers import AutoTokenizer
    model = AutoAWQForCausalLM.from_pretrained(model_path)
    tok = AutoTokenizer.from_pretrained(model_path)
    model.quantize(tok, quant_config={"zero_point": config.zero_point,
                                       "q_group_size": config.group_size,
                                       "w_bit": config.bits})
    model.save_quantized(output_path)
    tok.save_pretrained(output_path)
    logger.info(f"Saved to {output_path}")
    return output_path
