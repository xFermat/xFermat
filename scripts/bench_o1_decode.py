"""Benchmark O(1) hybrid Mamba-2 SSD + 1/4 FlashAttention decode scaling vs all-Flash KV cache.

Fair apples-to-apples comparison: both ``flash_only`` and ``hybrid_3_1`` use
``PreallocatedKVCache(step=256)`` and ``attn_backend="auto"`` (dispatching to
``mx.fast.scaled_dot_product_attention``) under uncompiled eager dispatch.
"""

from __future__ import annotations

import gc
import json
import pathlib
import time
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten

from fermat import FermatConfig, FermatModel
from fermat.model import PreallocatedKVCache, _extract_cache_arrays


def _eval_cache(logits: mx.array, cache: list[Any]) -> None:
    arrays = _extract_cache_arrays(cache)
    mx.eval(logits, *arrays)


def _cache_kb_breakdown(cache: list[Any]) -> tuple[float, float]:
    """Return (cache_kb_allocated, cache_kb_used) across SSD states and PreallocatedKVCache."""
    alloc_bytes = 0
    used_bytes = 0
    for item in cache:
        if isinstance(item, PreallocatedKVCache):
            alloc_bytes += item.nbytes_allocated
            used_bytes += item.nbytes_used
        elif item is not None:
            b = sum(int(v.nbytes) for _, v in tree_flatten(item) if isinstance(v, mx.array))
            alloc_bytes += b
            used_bytes += b
    return alloc_bytes / 1024.0, used_bytes / 1024.0


def benchmark_model_at_length(
    mixer_type: str,
    seq_len: int,
    decode_steps: int = 64,
) -> dict[str, float]:
    mx.random.seed(42)
    cfg = FermatConfig(
        d_model=256,
        d_ff=512,
        n_layers=4,
        n_heads=4,
        out_dim=1024,
        vocab_size=1024,
        ssd_state_dim=16,
        ssd_chunk_size=64,
        ssd_d_conv=4,
        projection_type="monarch",
        mixer_type=mixer_type,  # type: ignore[arg-type]
        attn_backend="auto",
        causal=True,
    )
    model = FermatModel(cfg)
    mx.eval(model.parameters())

    prompt = mx.random.randint(0, 1024, shape=(1, seq_len))
    tok = mx.array([[17]], dtype=mx.int32)

    # Warmup prefill + 4 decode steps to exclude one-time Metal compilation
    w_logits, w_cache = model.forward_with_cache(prompt, preallocate_cache=True)
    _eval_cache(w_logits, w_cache)
    for _ in range(4):
        w_logits, w_cache = model.forward_with_cache(tok, w_cache, preallocate_cache=True)
        _eval_cache(w_logits, w_cache)
    mx.synchronize()
    del w_logits, w_cache

    t0 = time.perf_counter()
    logits, cache = model.forward_with_cache(prompt, preallocate_cache=True)
    _eval_cache(logits, cache)
    mx.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0
    alloc_kb, used_kb = _cache_kb_breakdown(cache)

    next_tok = mx.argmax(logits[:, -1, :], axis=-1)[:, None]
    mx.eval(next_tok)
    mx.synchronize()
    t1 = time.perf_counter()
    for _ in range(decode_steps):
        step_logits, cache = model.forward_with_cache(next_tok, cache, preallocate_cache=True)
        next_tok = mx.argmax(step_logits[:, -1, :], axis=-1)[:, None]
        mx.eval(next_tok, *_extract_cache_arrays(cache))
    mx.synchronize()
    decode_total_s = max(time.perf_counter() - t1, 1e-9)

    decode_ms_per_tok = (decode_total_s * 1000.0) / decode_steps
    decode_tok_s = decode_steps / decode_total_s
    alloc_kb_after, used_kb_after = _cache_kb_breakdown(cache)

    del model, cache, logits, prompt, next_tok
    gc.collect()
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()

    return {
        "prefill_ms": round(prefill_ms, 2),
        "cache_kb_allocated": round(alloc_kb, 1),
        "cache_kb_used": round(used_kb, 1),
        "decode_ms_per_tok": round(decode_ms_per_tok, 2),
        "decode_tok_s": round(decode_tok_s, 1),
        "cache_kb_allocated_after_decode": round(alloc_kb_after, 1),
        "cache_kb_used_after_decode": round(used_kb_after, 1),
    }


def main() -> None:
    lengths = (512, 1024, 2048, 4096, 8192)
    decode_steps = 64
    results: dict[str, object] = {
        "device": str(mx.default_device()),
        "dispatch_mode": "uncompiled_eager",
        "kv_cache": "PreallocatedKVCache(step=256)",
        "attn_backend": "auto (mx.fast.scaled_dot_product_attention)",
        "config": {
            "d_model": 256,
            "d_ff": 512,
            "n_layers": 4,
            "n_heads": 4,
            "ssd_state_dim": 16,
            "ssd_chunk_size": 64,
            "ssd_d_conv": 4,
            "vocab_size": 1024,
            "decode_steps": decode_steps,
        },
        "lengths": {},
    }

    print(f"=== Fair O(1) Hybrid SSD+SDPA vs All-SDPA PreallocatedKVCache ({results['device']}, eager) ===")
    print(
        f"{'L':>6} | {'Flash Used/Alloc':>17} | {'Hybrid Used/Alloc':>18} | "
        f"{'Used Ratio':>10} | {'Flash Dec':>10} | {'Hybrid Dec':>10} | {'Speedup':>7}"
    )
    print("-" * 96)

    lengths_map: dict[str, dict[str, object]] = {}
    for seq_len in lengths:
        flash = benchmark_model_at_length("flash", seq_len, decode_steps=decode_steps)
        hybrid = benchmark_model_at_length("hybrid_ssd_flash", seq_len, decode_steps=decode_steps)
        used_red = flash["cache_kb_used"] / max(hybrid["cache_kb_used"], 1e-6)
        alloc_red = flash["cache_kb_allocated"] / max(hybrid["cache_kb_allocated"], 1e-6)
        dec_speedup = hybrid["decode_tok_s"] / max(flash["decode_tok_s"], 1e-6)
        lengths_map[f"L={seq_len}"] = {
            "flash_only": flash,
            "hybrid_3_1": hybrid,
            "cache_used_reduction_x": round(used_red, 2),
            "cache_allocated_reduction_x": round(alloc_red, 2),
            "decode_speedup_x": round(dec_speedup, 2),
        }
        print(
            f"{seq_len:>6} | {flash['cache_kb_used']:>7.1f}/{flash['cache_kb_allocated']:<7.1f}KB | "
            f"{hybrid['cache_kb_used']:>7.1f}/{hybrid['cache_kb_allocated']:<8.1f}KB | "
            f"{used_red:>9.2f}x | {flash['decode_tok_s']:>6.1f} t/s | {hybrid['decode_tok_s']:>6.1f} t/s | {dec_speedup:>6.2f}x"
        )

    results["lengths"] = lengths_map
    out_path = pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "o1_decode_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved O(1) decode scaling results to {out_path}")


if __name__ == "__main__":
    main()
