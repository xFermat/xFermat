"""Controlled scratch-training quality & retrieval benchmark for FermatModel architectures.

Trains 4 matched configurations from scratch on Apple Silicon GPU with identical
hyperparameters (d_model=128, n_layers=4, n_heads=4, d_ff=256, ssd_state_dim=16,
ssd_d_conv=4, vocab_size=200, use_rope=True) on a combined causal next-token Markov +
Zoology Multi-Query Associative Recall (MQAR) haystack task across L=128..384.
"""

from __future__ import annotations

import gc
import json
import math
import pathlib
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fermat import FermatConfig, FermatModel  # noqa: E402
from fermat.model import PreallocatedKVCache  # noqa: E402

OUT_PATH = ROOT / "benchmarks" / "hybrid_quality_results.json"


def _sinusoidal_pe(max_len: int, d_model: int, scale: float = 0.05) -> mx.array:
    pos = np.arange(max_len)[:, None]
    div = np.exp(np.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
    pe = np.zeros((max_len, d_model), dtype=np.float32)
    pe[:, 0::2] = np.sin(pos * div)
    pe[:, 1::2] = np.cos(pos * div)
    return mx.array(pe[None, :, :] * scale)


def make_haystack_mqar_dataset(
    seed: int,
    n_seqs: int,
    seq_len: int,
    n_needles: int = 6,
    n_keys: int = 16,
    n_vals: int = 8,
) -> tuple[mx.array, mx.array]:
    """Generate causal Markov sequence + Zoology shared-key multi-query associative recall.

    Token layout (vocab_size=200):
      0         : BOS
      3         : Recall delimiter before query block
      16..16+K  : Associative key tokens
      64..64+V  : Needle value tokens
      128..191  : Structured cyclic Markov haystack tokens
    """
    rng = np.random.default_rng(seed)
    seqs = np.zeros((n_seqs, seq_len), dtype=np.int32)
    q_mask = np.zeros((n_seqs, seq_len - 1), dtype=np.float32)

    for b in range(n_seqs):
        cur = int(rng.integers(0, 64))
        step = int(rng.choice([1, 2, 3]))
        for t in range(seq_len):
            if t % 32 == 0:
                step = int(rng.choice([1, 2, 3]))
            cur = (cur + step) % 64
            seqs[b, t] = 128 + cur
        seqs[b, 0] = 0

        keys = rng.choice(np.arange(16, 16 + n_keys), size=n_needles, replace=False)
        vals = rng.integers(64, 64 + n_vals, size=n_needles)
        max_pos = seq_len - n_needles * 2 - 4
        positions = np.sort(rng.choice(np.arange(2, max_pos - 2, 3), size=n_needles, replace=False))
        for p, k, v in zip(positions, keys, vals):
            seqs[b, p] = int(k)
            seqs[b, p + 1] = int(v)

        q_start = seq_len - n_needles * 2 - 1
        seqs[b, q_start - 1] = 3
        q_order = rng.permutation(n_needles)
        for j, qi in enumerate(q_order):
            pos = q_start + j * 2
            seqs[b, pos] = int(keys[qi])
            seqs[b, pos + 1] = int(vals[qi])
            q_mask[b, pos] = 1.0

    return mx.array(seqs), mx.array(q_mask)


def _measure_cache_kb_L512(model: FermatModel, pe: mx.array) -> dict[str, float]:
    probe_ids = mx.zeros((1, 512), dtype=mx.int32)
    h_in = model.token_embed(probe_ids) + pe[:, :512, :]
    _, cache = model.forward_with_cache(h_in, preallocate_cache=True)
    alloc_b = 0
    used_b = 0
    for item in cache:
        if isinstance(item, PreallocatedKVCache):
            alloc_b += item.nbytes_allocated
            used_b += item.nbytes_used
        elif item is not None:
            b = sum(int(v.nbytes) for _, v in tree_flatten(item) if isinstance(v, mx.array))
            alloc_b += b
            used_b += b
    return {
        "cache_kb_allocated_L512": round(alloc_b / 1024.0, 1),
        "cache_kb_used_L512": round(used_b / 1024.0, 1),
    }


def _evaluate_split(
    model: FermatModel,
    pe: mx.array,
    x: mx.array,
    q_mask: mx.array,
) -> dict[str, float]:
    L = int(x.shape[1]) - 1
    h_in = model.token_embed(x[:, :-1]) + pe[:, :L, :]
    logits = model(h_in)
    ce = nn.losses.cross_entropy(logits, x[:, 1:], reduction="none")
    val_loss = float(mx.mean(ce).item())
    recall_ce = float((mx.sum(ce * q_mask) / mx.maximum(mx.sum(q_mask), 1.0)).item())
    preds = mx.argmax(logits, axis=-1)
    recall_acc = float((mx.sum((preds == x[:, 1:]) * q_mask) / mx.maximum(mx.sum(q_mask), 1.0)).item()) * 100.0
    mx.eval()
    return {
        "val_loss": round(val_loss, 4),
        "val_ppl": round(math.exp(min(val_loss, 20.0)), 3),
        "recall_ce": round(recall_ce, 4),
        "recall_acc_pct": round(recall_acc, 2),
    }


def main() -> None:
    d_model = 128
    n_layers = 4
    n_heads = 4
    d_ff = 256
    ssd_state_dim = 16
    ssd_d_conv = 4
    vocab_size = 200
    steps = 700
    batch_size = 32

    pe = _sinusoidal_pe(512, d_model, scale=0.05)
    mx.eval(pe)

    tr_x, tr_m = make_haystack_mqar_dataset(seed=42, n_seqs=2048, seq_len=128, n_needles=6, n_keys=16, n_vals=8)
    va_x, va_m = make_haystack_mqar_dataset(seed=10000, n_seqs=128, seq_len=128, n_needles=6, n_keys=16, n_vals=8)
    probe_128 = make_haystack_mqar_dataset(seed=20128, n_seqs=96, seq_len=128, n_needles=6, n_keys=16, n_vals=8)
    probe_256 = make_haystack_mqar_dataset(seed=20256, n_seqs=96, seq_len=256, n_needles=6, n_keys=16, n_vals=8)
    probe_384 = make_haystack_mqar_dataset(seed=20384, n_seqs=96, seq_len=384, n_needles=6, n_keys=16, n_vals=8)
    mx.eval(tr_x, tr_m, va_x, va_m, *probe_128, *probe_256, *probe_384)

    configs: list[tuple[str, str, str]] = [
        ("dense_flash", "dense", "flash"),
        ("pure_ssd", "dense", "ssd"),
        ("hybrid_3_1_dense", "dense", "hybrid_ssd_flash"),
        ("hybrid_3_1_monarch", "monarch", "hybrid_ssd_flash"),
    ]

    print(
        f"=== Hybrid 3:1 Quality & Retrieval Benchmark ({mx.default_device()}) | "
        f"d={d_model}, L={n_layers}, H={n_heads}, d_ff={d_ff}, d_conv={ssd_d_conv}, steps={steps} ==="
    )
    results_models: dict[str, dict[str, Any]] = {}
    dense_params: int | None = None

    for label, proj_type, mixer_type in configs:
        cfg = FermatConfig(
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            out_dim=vocab_size,
            vocab_size=vocab_size,
            projection_type=proj_type,  # type: ignore[arg-type]
            mixer_type=mixer_type,  # type: ignore[arg-type]
            ssd_state_dim=ssd_state_dim,
            ssd_chunk_size=64,
            ssd_d_conv=ssd_d_conv,
            attn_backend="sdpa",
            causal=True,
            use_rope=True,
        )
        mx.random.seed(42)
        model = FermatModel(cfg)
        mx.eval(model.parameters())

        n_params = model.count_parameters()
        if dense_params is None:
            dense_params = n_params

        lr_sched = optim.cosine_decay(1.2e-3, steps, 1.5e-4)
        opt = optim.AdamW(learning_rate=lr_sched, weight_decay=0.01)

        def loss_fn(m: FermatModel, x: mx.array, qm: mx.array) -> mx.array:
            L = int(x.shape[1]) - 1
            logits = m(m.token_embed(x[:, :-1]) + pe[:, :L, :])
            ce = nn.losses.cross_entropy(logits, x[:, 1:], reduction="none")
            w = 0.20 + 25.0 * qm
            return mx.sum(ce * w) / mx.sum(w)

        step_grad = nn.value_and_grad(model, loss_fn)

        # Warmup 1 step to exclude initial Metal shader compilation from train_sec
        idx0 = mx.arange(0, batch_size)
        l0, g0 = step_grad(model, tr_x[idx0], tr_m[idx0])
        g0, _ = optim.clip_grad_norm(g0, 1.0)
        opt.update(model, g0)
        mx.eval(l0, model.parameters(), opt.state)
        mx.synchronize()

        t0 = time.perf_counter()
        rng_batch = np.random.default_rng(777)
        for _ in range(steps):
            b_idx = mx.array(rng_batch.integers(0, int(tr_x.shape[0]), size=(batch_size,), dtype=np.int32))
            loss, grads = step_grad(model, tr_x[b_idx], tr_m[b_idx])
            grads, _ = optim.clip_grad_norm(grads, 1.0)
            opt.update(model, grads)
            mx.eval(loss, model.parameters(), opt.state)
        mx.synchronize()
        train_sec = time.perf_counter() - t0

        val_metrics = _evaluate_split(model, pe, va_x, va_m)
        p128 = _evaluate_split(model, pe, probe_128[0], probe_128[1])
        p256 = _evaluate_split(model, pe, probe_256[0], probe_256[1])
        p384 = _evaluate_split(model, pe, probe_384[0], probe_384[1])
        cache_info = _measure_cache_kb_L512(model, pe)

        mean_probe_acc = (p128["recall_acc_pct"] + p256["recall_acc_pct"] + p384["recall_acc_pct"]) / 3.0
        entry = {
            "projection_type": proj_type,
            "mixer_type": mixer_type,
            "param_count": n_params,
            "param_reduction_vs_dense_x": round(dense_params / max(n_params, 1), 2),
            "train_sec": round(train_sec, 2),
            "val_loss": val_metrics["val_loss"],
            "val_ppl": val_metrics["val_ppl"],
            "val_recall_ce": val_metrics["recall_ce"],
            "val_recall_acc_pct": val_metrics["recall_acc_pct"],
            "retrieval_probe": {
                "L=128_acc_pct": p128["recall_acc_pct"],
                "L=256_acc_pct": p256["recall_acc_pct"],
                "L=384_acc_pct": p384["recall_acc_pct"],
                "mean_acc_pct": round(mean_probe_acc, 2),
            },
            **cache_info,
        }
        results_models[label] = entry
        print(
            f"  {label:19s} | params={n_params:>8,d} ({entry['param_reduction_vs_dense_x']:>4.2f}x) | "
            f"train={train_sec:5.1f}s | val_ppl={entry['val_ppl']:6.2f} | "
            f"recall@128/256/384={p128['recall_acc_pct']:5.1f}%/{p256['recall_acc_pct']:5.1f}%/{p384['recall_acc_pct']:5.1f}% | "
            f"cache@512={cache_info['cache_kb_used_L512']:>6.1f} KB",
            flush=True,
        )

        del model, opt, step_grad
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

    payload = {
        "device": str(mx.default_device()),
        "hyperparameters": {
            "d_model": d_model,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "d_ff": d_ff,
            "ssd_state_dim": ssd_state_dim,
            "ssd_d_conv": ssd_d_conv,
            "vocab_size": vocab_size,
            "train_seq_len": 128,
            "steps": steps,
            "batch_size": batch_size,
            "lr_cosine": "1.2e-3 -> 1.5e-4",
            "positional_encoding": "RoPE (FermatAttention) + fixed_sinusoidal_scale_0.05",
            "task": "causal_next_token_markov + zoology_shared_key_mqar (6 needles, 16 keys, 8 value classes, random chance 12.5%)",
        },
        "models": results_models,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved hybrid quality benchmark results to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
