# FLASH — Flash Attention from Scratch

> *"The bottleneck is memory bandwidth, not arithmetic."*
> — Tri Dao, FlashAttention paper (2022)

A pure-PyTorch implementation of **FlashAttention** (Dao, Fu, Ermon, Rudra, Ré — NeurIPS 2022). The algorithm that made long-context transformers viable. No Triton, no CUDA kernels, no `flash-attn` library — just `torch.matmul` and the online-softmax trick.

## The whole idea in three sentences

**Standard attention** materializes an N×N scores matrix in memory. For sequence length 8192 in fp32, that's 256 MB *per head per batch*. Memory is the wall, not flops.

**Flash Attention** uses *online softmax*: process Q in row-blocks of size B_r, K and V in column-blocks of size B_c, and incrementally fold each new block into a running `(max, sum_of_exp, output_accumulator)` per query row. The N×N matrix is never materialized — the intermediate is bounded by `B_r × B_c`, **constant in N**.

The output is **bit-exact** to standard attention (modulo floating-point accumulation order — verified to within 1e-4 across all configurations).

## What's inside

```
flash-attn-from-scratch/
├── flash/
│   ├── standard.py             # baseline: O(N²) memory
│   └── flash_attention.py      # tile-based + online softmax: O(B_r·B_c) memory
├── tests/
│   └── test_correctness.py     # 15 tests, parametric over N, D, causal, block-size
└── scripts/
    └── benchmark.py            # memory comparison
```

## Memory savings (the whole point)

```
device: mps

     N      standard         flash      flash/std (time)   mem_std (MB)   mem_flash (MB)
   128        0.77 ms        3.21 ms       4.19x slower         0.2             0.06
   256        0.51 ms        8.96 ms      17.48x slower         1.0             0.06
   512        1.29 ms       33.12 ms      25.77x slower         4.0             0.06
  1024        3.08 ms      131.77 ms      42.74x slower        16.0             0.06
  2048        7.73 ms      530.46 ms      68.59x slower        64.0             0.06
```

**Memory:** standard scales quadratically (1 MB → 64 MB as N goes 256 → 2048). Flash stays at **0.06 MB regardless of N**. This is the difference between "can't fit a 32K context on an 80GB H100" and "can fit a 1M-context model on the same H100."

**Speed:** in pure PyTorch, Flash is *slower* because the inner loop isn't a fused kernel — every block-block matmul launches a CUDA/MPS kernel. Real FlashAttention uses Triton or CUDA to fuse the inner loop into a single kernel and reaches the speed quoted in the paper. The point of *this* repo is the algorithm, not the kernel.

## The online-softmax math

For two blocks of scores `s_a` and `s_b` arriving sequentially:
- Old running state: `m_old`, `ℓ_old`, `O_old`
- New block max: `m_b = max(s_b)`
- Combined max: `m_new = max(m_old, m_b)`
- Rescale prior: `α = exp(m_old - m_new)` 
- New normalizer: `ℓ_new = α · ℓ_old + Σ exp(s_b - m_new)`
- New output: `O_new = α · O_old + (exp(s_b - m_new)) · V_b`

After all blocks: `output = O / ℓ`, and `LSE = m + log(ℓ)` falls out for free.

This identity lets you compute exact softmax incrementally without seeing all logits at once — the entire trick.

## Correctness verification

15 parametric tests across {causal, non-causal} × N ∈ {64, 128, 256} × D ∈ {32, 64}:
- Output matches standard attention within 1e-4
- LSE matches `torch.logsumexp` reference
- Block size invariance: identical output regardless of B_r, B_c choice
- Causal mask: position i provably ignores all j > i (tested with adversarial K, V at late positions)

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=. pytest tests/         # 15 passed
PYTHONPATH=. python scripts/benchmark.py
```

## Honest limitations

- Pure PyTorch — *slower* than `F.scaled_dot_product_attention` because we don't fuse kernels
- Memory savings are real and measurable; speed savings require Triton/CUDA
- We implement only the forward pass with online softmax; backward via standard PyTorch autograd, not the recomputation-based backward from the paper
- No support for sparse / causal-block / sliding-window patterns — just dense and causal

This is **teaching code**. Read it, understand the online-softmax derivation, then go install `flash-attn` for production.

## License

MIT.
