"""Prompt templates for common use cases."""

TEMPLATES = {
    "chat": {
        "system": "<|system|>\n{content}\n",
        "user": "<|user|>\n{content}\n",
        "assistant": "<|assistant|>\n",
    },
    "alpaca": {
        "prefix": "Below is an instruction that describes a task. Write a response.\n\n",
        "instruction": "### Instruction:\n{instruction}\n\n",
        "input": "### Input:\n{input}\n\n",
        "output": "### Response:\n",
    },
    "llama3": {
        "system": "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n{content}<|eot_id|>",
        "user": "<|start_header_id|>user<|end_header_id|>\n{content}<|eot_id|>",
        "assistant": "<|start_header_id|>assistant<|end_header_id|>\n",
    },
    "code": {
        "prefix": "You are an expert programmer. Write clean, efficient code.\n\n",
        "user": "```\n{instruction}\n```\n\n",
        "assistant": "```\n",
    },
}

def apply_template(messages: list, template: str = "chat") -> str:
    fmt = TEMPLATES.get(template, TEMPLATES["chat"])
    result = ""
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role in fmt:
            result += fmt[role].format(content=content)
        else:
            result += f"{role}: {content}\n"
    return result

def list_templates() -> list:
    return list(TEMPLATES.keys())
