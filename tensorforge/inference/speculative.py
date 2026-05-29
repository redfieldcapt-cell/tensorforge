"""Speculative decoding for faster generation."""

import torch
import logging

logger = logging.getLogger(__name__)

class SpeculativeDecoder:
    """Use a small draft model to propose tokens, verify with target model."""

    def __init__(self, target_model, draft_model, tokenizer, gamma=5):
        self.target = target_model
        self.draft = draft_model
        self.tok = tokenizer
        self.gamma = gamma

    def generate(self, prompt, max_tokens=256, temperature=0.7):
        inputs = self.tok(prompt, return_tensors="pt").to(self.target.device)
        input_ids = inputs["input_ids"]
        generated = input_ids.clone()

        tokens_generated = 0
        while tokens_generated < max_tokens:
            draft_tokens = self._draft_generate(generated, self.gamma)
            verified = self._verify(generated, draft_tokens, temperature)
            generated = torch.cat([generated, verified], dim=1)
            tokens_generated += verified.shape[1]
            if self.tok.eos_token_id in verified[0]:
                break

        return self.tok.decode(generated[0][input_ids.shape[1]:], skip_special_tokens=True)

    def _draft_generate(self, prefix, n):
        with torch.no_grad():
            out = self.draft.generate(prefix, max_new_tokens=n, do_sample=False,
                                       pad_token_id=self.tok.pad_token_id)
        return out[:, prefix.shape[1]:]

    def _verify(self, prefix, draft_tokens, temperature):
        with torch.no_grad():
            full = torch.cat([prefix, draft_tokens], dim=1)
            logits = self.target(full).logits[:, prefix.shape[1]-1:-1, :]
            probs = torch.softmax(logits / max(temperature, 1e-7), dim=-1)

        accepted = 0
        for i in range(draft_tokens.shape[1]):
            tok = draft_tokens[0, i].item()
            p_draft = probs[0, i, tok].item()
            if torch.rand(1).item() < min(1.0, p_draft * 1.2):
                accepted += 1
            else:
                break

        return draft_tokens[:, :max(accepted, 1)]
