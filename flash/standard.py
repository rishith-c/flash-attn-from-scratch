"""Standard attention: the O(N²) memory baseline.

Reference implementation. Matches the textbook formula:
    A = softmax(QK^T / sqrt(d_k)) V

The softmax intermediate `A` is N×N — for sequence length 8192, that's
67M entries (256 MB in fp32). This is the wall Flash Attention removes.
"""
from __future__ import annotations

import math
import torch


def standard_attention(
    q: torch.Tensor,  # (B, H, N, D)
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
) -> torch.Tensor:
    """Returns (B, H, N, D)."""
    d_k = q.shape[-1]
    scale = 1.0 / math.sqrt(d_k)
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B, H, N, N)
    if causal:
        N = scores.shape[-1]
        mask = torch.triu(torch.ones(N, N, device=scores.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    return torch.matmul(attn, v)


def standard_attention_with_lse(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (output, log_sum_exp) for backward verification.

    LSE per row is `log(sum_j exp(scores_ij))` — Flash Attention computes
    this as a side product of the streaming softmax.
    """
    d_k = q.shape[-1]
    scale = 1.0 / math.sqrt(d_k)
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    if causal:
        N = scores.shape[-1]
        mask = torch.triu(torch.ones(N, N, device=scores.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)  # (B, H, N)
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v)
    return out, lse
