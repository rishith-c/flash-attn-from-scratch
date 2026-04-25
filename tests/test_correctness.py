"""Verify Flash Attention output matches Standard Attention exactly
(modulo floating-point accumulation order)."""
import math
import pytest
import torch

from flash import standard_attention, flash_attention
from flash import standard_attention_with_lse, flash_attention_with_lse


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("N", [64, 128, 256])
@pytest.mark.parametrize("D", [32, 64])
def test_output_matches_standard(causal, N, D):
    """Flash output should match standard within 1e-4."""
    B, H = 2, 4
    torch.manual_seed(42)
    q = torch.randn(B, H, N, D)
    k = torch.randn(B, H, N, D)
    v = torch.randn(B, H, N, D)

    out_std = standard_attention(q, k, v, causal=causal)
    out_flash = flash_attention(q, k, v, block_size_q=32, block_size_kv=32, causal=causal)

    diff = (out_std - out_flash).abs().max().item()
    assert diff < 1e-4, f"Flash output differs from standard by {diff}"


def test_lse_matches():
    B, H, N, D = 1, 2, 64, 32
    torch.manual_seed(0)
    q = torch.randn(B, H, N, D)
    k = torch.randn(B, H, N, D)
    v = torch.randn(B, H, N, D)

    _, lse_std = standard_attention_with_lse(q, k, v)
    _, lse_flash = flash_attention_with_lse(q, k, v, block_size_q=16, block_size_kv=16)

    assert (lse_std - lse_flash).abs().max().item() < 1e-4


def test_block_size_invariance():
    """Output should be identical regardless of block size choice."""
    B, H, N, D = 1, 2, 128, 32
    torch.manual_seed(7)
    q = torch.randn(B, H, N, D)
    k = torch.randn(B, H, N, D)
    v = torch.randn(B, H, N, D)

    out16 = flash_attention(q, k, v, block_size_q=16, block_size_kv=16)
    out64 = flash_attention(q, k, v, block_size_q=64, block_size_kv=64)
    out_full = flash_attention(q, k, v, block_size_q=N, block_size_kv=N)

    assert (out16 - out64).abs().max().item() < 1e-4
    assert (out16 - out_full).abs().max().item() < 1e-4


def test_causal_lower_triangular():
    """Causal mask: position i should only attend to j ≤ i."""
    B, H, N, D = 1, 1, 32, 16
    torch.manual_seed(3)
    q = torch.randn(B, H, N, D)
    # Make K and V at later positions extreme so non-causal would notice them
    k = torch.zeros(B, H, N, D)
    v = torch.zeros(B, H, N, D)
    k[:, :, -5:, :] = 100.0
    v[:, :, -5:, :] = 999.0

    out = flash_attention(q, k, v, block_size_q=8, block_size_kv=8, causal=True)
    # Earlier query positions should NOT have huge values from V_late
    early = out[:, :, :10, :].abs().max().item()
    assert early < 50, f"Causal mask violated; early position values {early}"
