"""Advanced sampling strategies."""

import torch
import torch.nn.functional as F

def top_k_top_p_filter(logits, top_k=50, top_p=0.9):
    if top_k > 0:
        indices = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices] = float("-inf")
    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = 0
        logits[sorted_idx[remove]] = float("-inf")
    return logits

def sample_token(logits, temperature=1.0, top_k=50, top_p=0.9, rep_penalty=1.0, prev=None):
    if rep_penalty != 1.0 and prev is not None:
        for tid in prev[0].unique():
            logits[0, tid] /= rep_penalty if logits[0, tid] > 0 else 1/rep_penalty
    logits = logits / max(temperature, 1e-7)
    logits = top_k_top_p_filter(logits, top_k, top_p)
    return torch.multinomial(F.softmax(logits, dim=-1), 1).item()
