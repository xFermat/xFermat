# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "numpy"]
# ///
"""1.58-bit ternary (T-MAC LUT) vs FP16 inference benchmark on a 2000x2000 layer."""

import time
import torch
import torch.nn.functional as F

DIM, BATCH, GROUP, WARMUP, ITERS = 2000, 8, 5, 20, 300


def ram_bytes(*tensors: torch.Tensor) -> int:
    """Return exact resident memory footprint in bytes."""
    return sum(t.numel() * t.element_size() for t in tensors)


def quantize_ternary_158(w_fp16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize FP16 weights to {-1, 0, +1} and base-3 pack 5 trits per uint8 byte."""
    w32 = w_fp16.float()
    thresh = (2.0 / 3.0) * w32.abs().mean(dim=0, keepdim=True)
    trits = (w32 > thresh).to(torch.int8) - (w32 < -thresh).to(torch.int8)
    t32 = trits.float()
    scale = ((w32 * t32).sum(dim=0) / t32.square().sum(dim=0).clamp(min=1.0)).to(torch.float16)
    idx = (trits + 1).to(torch.int64).view(DIM // GROUP, GROUP, DIM)
    pows = (3 ** torch.arange(GROUP, dtype=torch.int64)).view(1, GROUP, 1)
    w_packed = (idx * pows).sum(dim=1).to(torch.uint8).contiguous()
    return w_packed, scale, trits


@torch.compile
def fp16_matmul(x: torch.Tensor, w_fp16: torch.Tensor) -> torch.Tensor:
    """Compiled dense FP16 matrix multiplication baseline."""
    return torch.matmul(x, w_fp16)


@torch.compile
def ternary_lut5_matmul(x: torch.Tensor, w_packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Multiply-free 1.58-bit inference via addition-only 243-entry LUT per 5 inputs."""
    bsz, n_grp = x.shape[0], DIM // GROUP
    xg = x.float().view(bsz, n_grp, GROUP)
    z = torch.zeros_like(xg[..., 0])
    p0, p1, p2, p3, p4 = (torch.stack([-xg[..., i], z, xg[..., i]], dim=-1) for i in range(GROUP))
    a, b = ((u.unsqueeze(-2) + v.unsqueeze(-1)).reshape(bsz, n_grp, 9) for u, v in ((p0, p1), (p2, p3)))
    ab = (a.unsqueeze(-2) + b.unsqueeze(-1)).reshape(bsz, n_grp, 81)
    lut = (ab.unsqueeze(-2) + p4.unsqueeze(-1)).reshape(bsz, n_grp, 243)
    idx = w_packed.to(torch.int64).unsqueeze(0).expand(bsz, n_grp, DIM)
    return (torch.gather(lut, 2, idx).sum(dim=1) * scale.float()).to(torch.float16)


def benchmark_latency_ms(fn, *args: torch.Tensor) -> float:
    """Measure mean per-inference latency in milliseconds after warmup."""
    with torch.inference_mode():
        for _ in range(WARMUP):
            _ = fn(*args)
        t0 = time.perf_counter()
        for _ in range(ITERS):
            _ = fn(*args)
        return (time.perf_counter() - t0) * 1000.0 / ITERS


def cosine_accuracy_pct(fn, x_batches: torch.Tensor, y_ref: torch.Tensor, *args: torch.Tensor) -> float:
    """Compute cosine similarity (%) against exact FP32 reference across 64 inputs."""
    with torch.inference_mode():
        y_pred = torch.cat([fn(xb, *args).float() for xb in x_batches], dim=0)
    return F.cosine_similarity(y_pred.flatten(), y_ref.flatten(), dim=0).item() * 100.0


def main() -> None:
    """Run end-to-end FP16 vs 1.58-bit ternary inference benchmark and print comparison."""
    torch.manual_seed(42)
    w_fp16 = torch.empty((DIM, DIM), dtype=torch.float16).uniform_(-1.0, 1.0)
    w_packed, scale, trits = quantize_ternary_158(w_fp16)
    x_bench = torch.randn(BATCH, DIM, dtype=torch.float16)
    x_eval = torch.randn(8, BATCH, DIM, dtype=torch.float16)
    y_ref = x_eval.reshape(-1, DIM).float() @ w_fp16.float()

    fp16_bytes, tern_bytes = ram_bytes(w_fp16), ram_bytes(w_packed, scale)
    fp16_ms = benchmark_latency_ms(fp16_matmul, x_bench, w_fp16)
    tern_ms = benchmark_latency_ms(ternary_lut5_matmul, x_bench, w_packed, scale)
    fp16_acc = cosine_accuracy_pct(fp16_matmul, x_eval, y_ref, w_fp16)
    tern_acc = cosine_accuracy_pct(ternary_lut5_matmul, x_eval, y_ref, w_packed, scale)
    ram_saved = 100.0 * (1.0 - tern_bytes / fp16_bytes)
    lat_saved = 100.0 * (1.0 - tern_ms / fp16_ms)
    zero_pct = 100.0 * (trits == 0).float().mean().item()
    assert ram_saved > 80.0 and lat_saved > 0.0 and tern_acc >= 90.0

    print(f"=== PyTorch 2000x2000 Inference Engine Benchmark (batch={BATCH}, 1.58-bit T-MAC LUT) ===")
    print(f"{'Metric':<26} | {'FP16 Baseline':<24} | {'1.58-Bit Ternary':<24} | {'Delta / Impact'}")
    print("-" * 100)
    print(f"{'Weight Storage':<26} | {'(2000,2000) fp16':<24} | {'(400,2000) u8+fp16':<24} | {8*tern_bytes/DIM**2:.3f} bits/weight")
    print(f"{'Inner-Loop Compute':<26} | {'Dense FP16 Mul-Add':<24} | {'Add-Only 243-LUT':<24} | {zero_pct:.1f}% zero weights")
    print(f"{'Exact Weight RAM':<26} | {f'{fp16_bytes/1024:.1f} KB ({fp16_bytes:,} B)':<24} | {f'{tern_bytes/1024:.1f} KB ({tern_bytes:,} B)':<24} | -{ram_saved:.2f}% RAM")
    print(f"{'Inference Latency':<26} | {f'{fp16_ms:.3f} ms':<24} | {f'{tern_ms:.3f} ms':<24} | -{lat_saved:.2f}% ({fp16_ms/tern_ms:.2f}x faster)")
    print(f"{'Output Accuracy (CosSim)':<26} | {f'{fp16_acc:.3f}%':<24} | {f'{tern_acc:.3f}%':<24} | >=90% target met")


if __name__ == "__main__":
    main()
