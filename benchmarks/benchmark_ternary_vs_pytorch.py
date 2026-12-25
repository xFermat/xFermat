"""Head-to-head comparison of Fermat v0.2 GPU ternary/2-bit methods vs PyTorch benchmark.py."""

from __future__ import annotations

import json
import pathlib
import time

import mlx.core as mx
import numpy as np

from fermat.structured import HadamardQuantLinear
from fermat.ternary import OzakiHadamardTernaryLinear

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "benchmarks" / "ternary_vs_pytorch.json"


def _cos_sim_pct(a: mx.array, b: mx.array) -> float:
    a32, b32 = a.astype(mx.float32), b.astype(mx.float32)
    val = mx.sum(a32 * b32) / (mx.sqrt(mx.sum(a32 * a32)) * mx.sqrt(mx.sum(b32 * b32)))
    mx.eval(val)
    return float(val.item()) * 100.0


def _bench_fn(fn, warmup: int = 20, iters: int = 200) -> float:
    for _ in range(warmup):
        mx.eval(fn())
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        mx.eval(fn())
    mx.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def main() -> None:
    DIM, BATCH = 2000, 8
    rng = np.random.default_rng(42)

    w_unif = mx.array(rng.uniform(-1.0, 1.0, size=(DIM, DIM)).astype(np.float16))
    w_out_np = rng.standard_normal((DIM, DIM)).astype(np.float32) * 0.05
    w_out_np[rng.integers(0, DIM, DIM), np.arange(DIM)] += rng.choice([-6.0, 6.0], DIM)
    w_out = mx.array(w_out_np.astype(np.float16))

    x_bench = mx.array(rng.standard_normal((BATCH, DIM)).astype(np.float16))
    x_eval = mx.array(rng.standard_normal((64, DIM)).astype(np.float16))
    y_ref_unif = x_eval.astype(mx.float32) @ w_unif.astype(mx.float32)
    y_ref_out = x_eval.astype(mx.float32) @ w_out.astype(mx.float32)
    mx.eval(w_unif, w_out, x_bench, x_eval, y_ref_unif, y_ref_out)

    fp16_bytes = DIM * DIM * 2
    fp16_gpu_ms = _bench_fn(lambda: mx.matmul(x_bench, w_unif))

    # 1. Fermat Metal SRAM 1.58-bit Ternary (1-slice, auto-Hadamard)
    t1_unif = OzakiHadamardTernaryLinear.from_linear(w_unif, weight_in_out=True, num_slices=1, hadamard="auto")
    t1_out = OzakiHadamardTernaryLinear.from_linear(w_out, weight_in_out=True, num_slices=1, hadamard="auto")
    # Also measure naive unrotated 1-slice on outlier matrix to quantify outlier collapse
    t1_out_naive = OzakiHadamardTernaryLinear.from_linear(w_out, weight_in_out=True, num_slices=1, hadamard=False)

    # 2. Fermat 2-Slice Ozaki-Residual Ternary (auto-Hadamard)
    t2_unif = OzakiHadamardTernaryLinear.from_linear(w_unif, weight_in_out=True, num_slices=2, hadamard="auto")
    t2_out = OzakiHadamardTernaryLinear.from_linear(w_out, weight_in_out=True, num_slices=2, hadamard="auto")

    # 3. Fermat Hadamard 2-bit SIMD Quantized (two_sided=False, 2000 -> 2048 padded)
    q2_unif = HadamardQuantLinear.from_linear(w_unif.T.astype(mx.float32), bits=2, group_size=64, two_sided=False)
    q2_out = HadamardQuantLinear.from_linear(w_out.T.astype(mx.float32), bits=2, group_size=64, two_sided=False)

    results = {
        "shape": f"{DIM}x{DIM} (batch={BATCH})",
        "pytorch_benchmark_py_reference": {
            "fp16_cpu_ms": 10.210,
            "ternary_cpu_lut5_ms": 4.201,
            "ram_saved_pct": 89.95,
            "uniform_cos_pct": 94.267,
            "outlier_cos_pct": round(_cos_sim_pct(t1_out_naive(x_eval), y_ref_out), 3),
        },
        "m2_gpu_fp16": {
            "bytes": fp16_bytes,
            "latency_ms": round(fp16_gpu_ms, 4),
        },
        "fermat_metal_1slice_ternary": {
            "bytes_uniform": t1_unif.quantized_bytes,
            "ram_saved_pct": round(100.0 * (1.0 - t1_unif.quantized_bytes / fp16_bytes), 2),
            "latency_ms": round(_bench_fn(lambda: t1_unif(x_bench)), 4),
            "uniform_cos_pct": round(_cos_sim_pct(t1_unif(x_eval), y_ref_unif), 3),
            "outlier_cos_pct": round(_cos_sim_pct(t1_out(x_eval), y_ref_out), 3),
        },
        "fermat_metal_2slice_ozaki_ternary": {
            "bytes_uniform": t2_unif.quantized_bytes,
            "ram_saved_pct": round(100.0 * (1.0 - t2_unif.quantized_bytes / fp16_bytes), 2),
            "latency_ms": round(_bench_fn(lambda: t2_unif(x_bench)), 4),
            "uniform_cos_pct": round(_cos_sim_pct(t2_unif(x_eval), y_ref_unif), 3),
            "outlier_cos_pct": round(_cos_sim_pct(t2_out(x_eval), y_ref_out), 3),
        },
        "fermat_hadamard_2bit_simd": {
            "bytes": q2_unif.quantized_bytes,
            "ram_saved_pct": round(100.0 * (1.0 - q2_unif.quantized_bytes / fp16_bytes), 2),
            "latency_ms": round(_bench_fn(lambda: q2_unif(x_bench.astype(mx.float32))), 4),
            "uniform_cos_pct": round(_cos_sim_pct(q2_unif(x_eval.astype(mx.float32)), y_ref_unif), 3),
            "outlier_cos_pct": round(_cos_sim_pct(q2_out(x_eval.astype(mx.float32)), y_ref_out), 3),
        },
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
