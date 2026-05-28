import pytest
import torch
from tensorforge.inference.sampler import top_k_top_p_filter, sample_token

class TestSampler:
    def test_top_k(self):
        logits = torch.randn(1, 100)
        filtered = top_k_top_p_filter(logits.clone(), top_k=10, top_p=1.0)
        valid = (filtered[0] != float("-inf")).sum().item()
        assert valid <= 10

    def test_top_p(self):
        logits = torch.randn(1, 100)
        filtered = top_k_top_p_filter(logits.clone(), top_k=0, top_p=0.5)
        assert (filtered[0] == float("-inf")).sum().item() > 0

    def test_sample(self):
        logits = torch.randn(1, 100)
        tok = sample_token(logits, temperature=1.0, top_k=50, top_p=0.9)
        assert 0 <= tok < 100

    def test_greedy(self):
        logits = torch.zeros(1, 10)
        logits[0, 5] = 10.0
        tok = sample_token(logits, temperature=0.01, top_k=1)
        assert tok == 5
