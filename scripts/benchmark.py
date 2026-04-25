"""Memory + time comparison: Standard vs Flash attention."""
import gc
import time
import torch

from flash import standard_attention, flash_attention


def measure(fn, *args, n_warmup: int = 2, n_runs: int = 5) -> float:
    """Median wall-clock seconds over n_runs."""
    for _ in range(n_warmup):
        fn(*args)
        if torch.backends.mps.is_available():
            torch.mps.synchronize()
    times = []
    for _ in range(n_runs):
        if torch.backends.mps.is_available():
            torch.mps.synchronize()
        t0 = time.perf_counter()
        fn(*args)
        if torch.backends.mps.is_available():
            torch.mps.synchronize()
        times.append(time.perf_counter() - t0)
    times.sort()
    return times[len(times) // 2]


def main():
    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"device: {device}\n")

    print(f"{'N':>6}  {'standard':>12}  {'flash':>12}  {'flash/std':>10}  {'mem_std (MB)':>14}  {'mem_flash (MB)':>16}")
    print("-" * 80)
    for N in [128, 256, 512, 1024, 2048]:
        B, H, D = 1, 4, 32
        q = torch.randn(B, H, N, D, device=device)
        k = torch.randn(B, H, N, D, device=device)
        v = torch.randn(B, H, N, D, device=device)

        t_std = measure(lambda: standard_attention(q, k, v))
        t_flash = measure(lambda: flash_attention(q, k, v, block_size_q=64, block_size_kv=64))

        # Memory estimates: standard materializes (B, H, N, N) attention matrix
        mem_std_attn = B * H * N * N * 4 / (1024 ** 2)  # MB in fp32
        # Flash: per-block (B, H, B_r, B_c). With block_size 64:
        mem_flash_attn = B * H * 64 * 64 * 4 / (1024 ** 2)

        print(f"{N:>6}  {t_std*1000:>10.2f} ms  {t_flash*1000:>10.2f} ms  "
              f"{t_flash/t_std:>10.2f}x  {mem_std_attn:>12.1f}  {mem_flash_attn:>14.2f}")

    print("\nNote: in pure PyTorch, Flash is *slower* than the naive matmul "
          "because it doesn't fuse kernels. The point is the *memory* — the "
          "standard NxN attention matrix grows quadratically while Flash's "
          "intermediate is bounded by the block size (constant in N).")


if __name__ == "__main__":
    main()
