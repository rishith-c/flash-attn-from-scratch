# FLASH: FlashAttention from Scratch

A pure-PyTorch implementation of FlashAttention (Dao et al., NeurIPS 2022), the algorithm that made long-context transformers practical. No Triton, no CUDA kernels, no `flash-attn` library. Just `torch.matmul` and the online-softmax trick.

## What problem does this solve

Standard attention computes an N x N scores matrix in memory. For a sequence of length 8192 in fp32, that is 256 MB per head per batch. Scale that across heads and batch elements and you hit GPU memory limits long before you run out of compute. The bottleneck is memory bandwidth, not arithmetic.

FlashAttention avoids materializing that N x N matrix entirely. It processes Q in row-blocks of size B_r, walks through K and V in column-blocks of size B_c, and incrementally folds each block into a running state using online softmax. The intermediate memory is bounded by B_r x B_c, which is constant regardless of sequence length. The output is numerically identical to standard attention (verified to within 1e-4 across all test configurations).

This repo exists as teaching code. It exposes the algorithm clearly enough that you can read it, understand the online-softmax derivation, and then go install `flash-attn` for production.

## How online softmax works

The core insight is that softmax can be computed incrementally without seeing all logits at once. For two blocks of scores `s_a` and `s_b` arriving one after another:

1. Track a running maximum `m`, a sum-of-exponentials `l`, and an output accumulator `O` per query row.
2. When a new block arrives, compute the new combined maximum `m_new = max(m_old, max(s_b))`.
3. Rescale the prior accumulator by `exp(m_old - m_new)` to account for the shifted maximum.
4. Add the new block's contribution: `exp(s_b - m_new) @ V_b`.
5. After all blocks, normalize: `output = O / l`.

The log-sum-exp (LSE) falls out for free as `m + log(l)`, which is useful for backward passes.

## How it works under the hood

The implementation lives in two files. `flash/standard.py` contains the baseline O(N^2) memory attention for comparison. `flash/flash_attention.py` contains the tiled, online-softmax version. Both support causal masking by zeroing out positions where the key index exceeds the query index within each block.

The benchmark script (`scripts/benchmark.py`) measures both memory and wall-clock time. The test suite (`tests/test_correctness.py`) runs 15 parametric tests across causal and non-causal modes, multiple sequence lengths, head dimensions, and block sizes.

## Memory savings

```
device: mps

     N      standard         flash      flash/std (time)   mem_std (MB)   mem_flash (MB)
   128        0.77 ms        3.21 ms       4.19x slower         0.2             0.06
   256        0.51 ms        8.96 ms      17.48x slower         1.0             0.06
   512        1.29 ms       33.12 ms      25.77x slower         4.0             0.06
  1024        3.08 ms      131.77 ms      42.74x slower        16.0             0.06
  2048        7.73 ms      530.46 ms      68.59x slower        64.0             0.06
```

Standard attention memory scales quadratically (1 MB at N=256, 64 MB at N=2048). Flash stays at 0.06 MB regardless of N. This is the difference between fitting a 32K context on an 80GB GPU and fitting a 1M context on the same hardware.

The pure-PyTorch Flash implementation is slower in wall-clock time because every block-block matmul launches a separate kernel. Real FlashAttention uses Triton or CUDA to fuse the inner loop into a single kernel. The point of this repo is the algorithm, not the kernel.

## Correctness

15 parametric tests across {causal, non-causal} x N in {64, 128, 256} x D in {32, 64}:

- Output matches standard attention within 1e-4
- LSE matches `torch.logsumexp` reference
- Block size invariance: identical output regardless of B_r, B_c choice
- Causal mask: position i provably ignores all j > i (tested with adversarial K, V at late positions)

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # just torch>=2.0
PYTHONPATH=. pytest tests/           # 15 tests
PYTHONPATH=. python scripts/benchmark.py
```

Runs on macOS (MPS), Linux (CUDA), or CPU. No GPU required.

## Project structure

```
flash-attn-from-scratch/
  flash/
    standard.py             # baseline O(N^2) memory attention
    flash_attention.py      # tiled online-softmax attention, O(B_r * B_c) memory
  tests/
    test_correctness.py     # 15 parametric tests for output and LSE correctness
  scripts/
    benchmark.py            # memory and timing comparison
  requirements.txt          # torch>=2.0
```

## Screenshots / Demo

<!-- Add screenshot: benchmark output table showing memory comparison across sequence lengths -->
<!-- Add screenshot: side-by-side memory usage graph, standard vs flash -->

## Limitations

- Pure PyTorch, so it is slower than `F.scaled_dot_product_attention` because kernels are not fused
- Memory savings are real and measurable. Speed savings require Triton or CUDA kernels.
- Only the forward pass uses online softmax. The backward pass uses standard PyTorch autograd, not the recomputation-based backward from the paper.
- No support for sparse, causal-block, or sliding-window patterns. Only dense and causal modes.

## License

MIT.
