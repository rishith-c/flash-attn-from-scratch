"""Flash Attention from scratch — online softmax + tiled computation.

Reference: Dao, Fu, Ermon, Rudra, Ré, "FlashAttention: Fast and
Memory-Efficient Exact Attention with IO-Awareness," NeurIPS 2022.

The trick: instead of materializing the N×N scores matrix, we tile Q
into blocks of size B_r and K/V into blocks of size B_c. We process
one Q-block at a time. For each Q-block, we walk through all K/V blocks
and accumulate the output via *online softmax* — a streaming update
formula that maintains running (m, ℓ, O) state per query row.

The key identity is:
    softmax([x; y]) = exp(x - new_max) · softmax_old / new_normalizer
                    + exp(y - new_max) · softmax_new / new_normalizer

So we can incrementally fold in each new K/V block without ever
materializing the full N×N matrix. Memory is O(B_r · B_c) per block
which is constant in N.

This implementation runs purely in PyTorch (no Triton, no CUDA kernels),
so it won't actually be *faster* than `F.scaled_dot_product_attention` on
GPU — but the *memory savings* are real and verifiable. The point is to
expose the algorithm, not to compete with hand-written kernels.
"""
from __future__ import annotations

import math

import torch


def flash_attention(
    q: torch.Tensor,           # (B, H, N, D)
    k: torch.Tensor,
    v: torch.Tensor,
    block_size_q: int = 64,
    block_size_kv: int = 64,
    causal: bool = False,
) -> torch.Tensor:
    """Tile-based exact attention with online softmax.

    Output is bit-identical to `standard_attention` modulo floating-point
    accumulation order (verified to within 1e-4 in tests).
    """
    B, H, N, D = q.shape
    scale = 1.0 / math.sqrt(D)
    device, dtype = q.device, q.dtype

    # Output accumulator
    O = torch.zeros_like(q)
    # Per-query running maximum (m) and exp-sum normalizer (ℓ)
    m = torch.full((B, H, N), float("-inf"), device=device, dtype=dtype)
    ell = torch.zeros((B, H, N), device=device, dtype=dtype)

    Tr = math.ceil(N / block_size_q)
    Tc = math.ceil(N / block_size_kv)

    for i in range(Tr):
        q_start = i * block_size_q
        q_end = min(q_start + block_size_q, N)
        Q_i = q[:, :, q_start:q_end, :]                 # (B, H, B_r, D)
        m_i = m[:, :, q_start:q_end]                    # (B, H, B_r)
        ell_i = ell[:, :, q_start:q_end]
        O_i = O[:, :, q_start:q_end, :]                 # (B, H, B_r, D)

        for j in range(Tc):
            k_start = j * block_size_kv
            k_end = min(k_start + block_size_kv, N)
            K_j = k[:, :, k_start:k_end, :]
            V_j = v[:, :, k_start:k_end, :]

            # Block scores
            S_ij = torch.matmul(Q_i, K_j.transpose(-2, -1)) * scale   # (B, H, B_r, B_c)
            if causal:
                # Mask out positions where k_pos > q_pos
                q_idx = torch.arange(q_start, q_end, device=device).view(-1, 1)
                k_idx = torch.arange(k_start, k_end, device=device).view(1, -1)
                mask = (k_idx > q_idx).expand(B, H, -1, -1)
                S_ij = S_ij.masked_fill(mask, float("-inf"))

            # Online softmax update
            m_block = S_ij.amax(dim=-1)  # (B, H, B_r) — block max
            m_new = torch.maximum(m_i, m_block)

            # Rescale prior accumulators by exp(old_max - new_max)
            alpha = torch.exp(m_i - m_new)               # prior scaling
            alpha = torch.where(torch.isnan(alpha), torch.zeros_like(alpha), alpha)

            # Exponentiated block scores under the new max
            P_ij = torch.exp(S_ij - m_new.unsqueeze(-1))
            P_ij = torch.where(torch.isnan(P_ij), torch.zeros_like(P_ij), P_ij)

            ell_new = alpha * ell_i + P_ij.sum(dim=-1)

            # Update accumulator: rescale + add new contribution
            O_i = (alpha.unsqueeze(-1)) * O_i + torch.matmul(P_ij, V_j)

            m_i = m_new
            ell_i = ell_new

        # After all K/V blocks, normalize: O_i /= ℓ_i
        O[:, :, q_start:q_end, :] = O_i / ell_i.unsqueeze(-1).clamp(min=1e-9)
        m[:, :, q_start:q_end] = m_i
        ell[:, :, q_start:q_end] = ell_i

    return O


def flash_attention_with_lse(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    block_size_q: int = 64, block_size_kv: int = 64, causal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Same as flash_attention, also returns LSE per query row.

    The LSE comes for free from the online softmax: at the end,
    LSE_i = m_i + log(ℓ_i).
    """
    B, H, N, D = q.shape
    scale = 1.0 / math.sqrt(D)
    device, dtype = q.device, q.dtype

    O = torch.zeros_like(q)
    m = torch.full((B, H, N), float("-inf"), device=device, dtype=dtype)
    ell = torch.zeros((B, H, N), device=device, dtype=dtype)

    Tr = math.ceil(N / block_size_q)
    Tc = math.ceil(N / block_size_kv)

    for i in range(Tr):
        q_start = i * block_size_q; q_end = min(q_start + block_size_q, N)
        Q_i = q[:, :, q_start:q_end, :]
        m_i = m[:, :, q_start:q_end]
        ell_i = ell[:, :, q_start:q_end]
        O_i = O[:, :, q_start:q_end, :]

        for j in range(Tc):
            k_start = j * block_size_kv; k_end = min(k_start + block_size_kv, N)
            K_j = k[:, :, k_start:k_end, :]; V_j = v[:, :, k_start:k_end, :]
            S_ij = torch.matmul(Q_i, K_j.transpose(-2, -1)) * scale
            if causal:
                q_idx = torch.arange(q_start, q_end, device=device).view(-1, 1)
                k_idx = torch.arange(k_start, k_end, device=device).view(1, -1)
                mask = (k_idx > q_idx).expand(B, H, -1, -1)
                S_ij = S_ij.masked_fill(mask, float("-inf"))
            m_block = S_ij.amax(dim=-1)
            m_new = torch.maximum(m_i, m_block)
            alpha = torch.exp(m_i - m_new)
            alpha = torch.where(torch.isnan(alpha), torch.zeros_like(alpha), alpha)
            P_ij = torch.exp(S_ij - m_new.unsqueeze(-1))
            P_ij = torch.where(torch.isnan(P_ij), torch.zeros_like(P_ij), P_ij)
            ell_new = alpha * ell_i + P_ij.sum(dim=-1)
            O_i = (alpha.unsqueeze(-1)) * O_i + torch.matmul(P_ij, V_j)
            m_i = m_new; ell_i = ell_new

        O[:, :, q_start:q_end, :] = O_i / ell_i.unsqueeze(-1).clamp(min=1e-9)
        m[:, :, q_start:q_end] = m_i
        ell[:, :, q_start:q_end] = ell_i

    lse = m + torch.log(ell.clamp(min=1e-9))  # (B, H, N)
    return O, lse
