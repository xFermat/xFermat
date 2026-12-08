"""Command-line interface for xFermat Open Runtime (`info`, `bench`, `shared-bench`, and `run`)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import mlx.core as mx
import numpy as np

from fermat import (
    CRTModularGEMM,
    ContinuousBatchEngine,
    FermatConfig,
    FermatModel,
    FermatRegisterQuantLinear,
    HadamardQuantLinear,
    __version__,
    chunked_prefill_with_cache,
    flash_tiled_attention,
    inspect_mlx_model,
    load_compressed_model,
    make_kivi_prompt_cache,
    register_quantized_matmul,
)
from fermat.bilinear import DEFAULT_TENSOR_DIR

PILLARS: tuple[tuple[str, str], ...] = (
    ("1. Modular Exact FP64", "CRT-Ozaki II all-GPU modular FP64 matrix multiplication"),
    ("2. Bilinear Tensors", "AlphaEvolve rank-48 complex & Winograd-Strassen sub-cubic GEMM"),
    ("3. Structured Runtime", "Monarch O(D sqrt(D)), fused block-FWHT, Hadamard & ternary layers"),
    ("4. IO-Aware Kernels", "simdgroup_float8x8 / half8x8 FlashAttention & fused KIVI KV cache"),
    ("5. State Space Duality", "Mamba-2 O(L) chunked SSD scan & O(1) autoregressive cache"),
)


def _cmd_info() -> int:
    tensor_files = ("alphaevolve_tensors.npz", "factorizations_r.npz", "factorizations_f2.npz")
    found = [name for name in tensor_files if (DEFAULT_TENSOR_DIR / name).exists()]
    print(f"xFermat Open Runtime v{__version__}")
    print(f"Device       : {mx.default_device()}")
    print(f"Tensor Dir   : {DEFAULT_TENSOR_DIR}")
    print(f"Bundled NPZ  : {', '.join(found) if found else 'missing'} ({len(found)}/{len(tensor_files)})")
    print("\nPillars:")
    for title, desc in PILLARS:
        print(f"  - {title}: {desc}")
    return 0


def _cmd_bench(as_json: bool = False) -> int:
    rng = np.random.default_rng(7)
    a64 = rng.standard_normal((64, 64), dtype=np.float64)
    b64 = rng.standard_normal((64, 64), dtype=np.float64)
    ref64 = a64 @ b64
    crt = CRTModularGEMM(backend="gpu_120bit")
    out64 = crt.matmul(a64, b64, scheme="ozaki2")
    ozaki_rel_err = float(np.linalg.norm(out64 - ref64) / np.linalg.norm(ref64))

    mx.random.seed(11)
    w = (mx.random.normal((256, 256)) * 0.05).astype(mx.float16)
    x_in = mx.random.normal((8, 256)).astype(mx.float16)
    mx.eval(w, x_in)
    y_ref = (x_in @ w.T).astype(mx.float32)
    hq = HadamardQuantLinear.from_linear(w, bits=4, group_size=64, seed=42, two_sided=False)
    y_q = hq(x_in).astype(mx.float32)
    mx.eval(y_ref, y_q)
    denom = mx.sqrt(mx.sum(y_ref * y_ref)) * mx.sqrt(mx.sum(y_q * y_q)) + 1e-12
    hadamard_cos_sim = float((mx.sum(y_ref * y_q) / denom).item())
    compression_ratio = float(w.nbytes) / max(float(hq.quantized_bytes), 1.0)

    q = mx.random.normal((1, 4, 512, 64)).astype(mx.float16)
    k = mx.random.normal((1, 4, 512, 64)).astype(mx.float16)
    v = mx.random.normal((1, 4, 512, 64)).astype(mx.float16)
    warm = flash_tiled_attention(q, k, v, causal=True)
    mx.eval(warm)
    t0 = time.perf_counter()
    attn_out = flash_tiled_attention(q, k, v, causal=True)
    mx.eval(attn_out)
    flash_ms = (time.perf_counter() - t0) * 1000.0

    cfg = FermatConfig(
        d_model=128,
        d_ff=256,
        n_layers=4,
        n_heads=4,
        out_dim=256,
        vocab_size=256,
        mixer_type="hybrid_ssd_flash",
        projection_type="monarch",
        causal=True,
    )
    model = FermatModel(cfg)
    prompt = mx.random.randint(0, 256, shape=(1, 16))
    _, warm_cache = model.forward_with_cache(prompt)
    mx.eval(warm_cache[0])
    ssd_state_shape = list(warm_cache[0].shape)
    t1 = time.perf_counter()
    gen = model.generate(prompt, max_new_tokens=16, greedy=True)
    mx.eval(gen)
    hybrid_dt = max(time.perf_counter() - t1, 1e-6)
    hybrid_tps = 16.0 / hybrid_dt

    payload: dict[str, Any] = {
        "version": __version__,
        "device": str(mx.default_device()),
        "crt_ozaki2_64x64_rel_err": ozaki_rel_err,
        "hadamard_4bit_compression_x": round(compression_ratio, 3),
        "hadamard_4bit_cos_sim": round(hadamard_cos_sim, 6),
        "flash_fp16_512_ms": round(flash_ms, 3),
        "hybrid_ssd_state_shape": ssd_state_shape,
        "hybrid_generate_tok_s": round(hybrid_tps, 2),
    }
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"xFermat Open Runtime v{__version__} ({payload['device']})")
        print(f"  CRT-Ozaki II 64x64 rel err : {ozaki_rel_err:.3e}")
        print(f"  Hadamard 4-bit 256x256     : {compression_ratio:.2f}x smaller ({hadamard_cos_sim * 100:.2f}% cos sim)")
        print(f"  FlashAttention FP16 L=512  : {flash_ms:.2f} ms")
        print(f"  Hybrid 3:1 O(1) Generate   : {hybrid_tps:.1f} tok/s (SSD state shape {ssd_state_shape})")
    return 0


def _resolve_kv_outlier_ratio(kv_outlier_ratio: float) -> Optional[float]:
    val = float(kv_outlier_ratio)
    if val == -1.0:
        return None
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"--kv-outlier-ratio must be -1.0 (auto) or in [0.0, 1.0], got {kv_outlier_ratio}")
    return val


def _generate_prompt(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_tokens: int,
    kv_bits: int = 0,
    kv_outlier_ratio: float = -1.0,
    prefill_chunk_size: int = 512,
) -> None:
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler

    k_outlier = _resolve_kv_outlier_ratio(kv_outlier_ratio)
    formatted = (
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        if getattr(tokenizer, "chat_template", None) is not None and hasattr(tokenizer, "apply_chat_template")
        else prompt
    )
    prompt_cache = (
        make_kivi_prompt_cache(model, bits=kv_bits, k_outlier_ratio=k_outlier) if kv_bits in (2, 4) else None
    )
    prompt_input: Any = formatted
    if prompt_cache is not None and prefill_chunk_size > 0 and hasattr(tokenizer, "encode"):
        prompt_ids = tokenizer.encode(formatted, add_special_tokens=False)
        if len(prompt_ids) > prefill_chunk_size:
            chunked_prefill_with_cache(
                model,
                mx.array([prompt_ids[:-1]], dtype=mx.int32),
                cache=prompt_cache,
                chunk_size=prefill_chunk_size,
            )
            prompt_input = prompt_ids[-1:]
    mx.reset_peak_memory()
    sampler = make_sampler(temp=0.0)
    parts: list[str] = []
    last_resp = None
    for resp in mlx_lm.stream_generate(
        model,
        tokenizer,
        prompt_input,
        max_tokens=max_tokens,
        sampler=sampler,
        prompt_cache=prompt_cache,
    ):
        parts.append(resp.text)
        last_resp = resp
    text = "".join(parts).strip()
    print(f"\nOutput:\n{text}")
    if last_resp is not None:
        kv_str = ""
        if prompt_cache:
            kv_mb = sum(c.nbytes for c in prompt_cache) / (1024**2)
            kv_bpw = sum(c.effective_bpw for c in prompt_cache) / len(prompt_cache)
            kv_str = f" | KIVI {kv_bits}-bit KV: {kv_mb:.2f} MB (effective_bpw={kv_bpw:.2f})"
        print(
            f"\nDecode: {last_resp.generation_tps:.1f} tok/s | "
            f"Prefill: {last_resp.prompt_tps:.1f} tok/s | "
            f"Peak GPU RAM: {last_resp.peak_memory:.3f} GB{kv_str}"
        )


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        import mlx_lm
    except ImportError:
        print("Install LLM support via: pip install 'xfermat[llm]'", file=sys.stderr)
        return 2

    try:
        _resolve_kv_outlier_ratio(args.kv_outlier_ratio)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    target = Path(args.saved_dir)
    if target.is_dir() and (target / "xfermat_quant_config.json").exists():
        print(f"Loading saved xFermat model from {args.saved_dir} on {mx.default_device()}...")
        model, tokenizer = load_compressed_model(args.saved_dir)
    else:
        print(f"Loading model '{args.saved_dir}' via mlx_lm on {mx.default_device()}...")
        loaded = mlx_lm.load(args.saved_dir)
        model, tokenizer = loaded[0], loaded[1]
    if tokenizer is None:
        print("No tokenizer found for model.", file=sys.stderr)
        return 2
    _generate_prompt(
        model,
        tokenizer,
        args.prompt,
        args.max_tokens,
        kv_bits=args.kv_bits,
        kv_outlier_ratio=args.kv_outlier_ratio,
        prefill_chunk_size=args.prefill_chunk_size,
    )
    return 0


def _cmd_compress(_args: argparse.Namespace) -> int:
    print(
        "Offline Weight Surgery (Clip-GPTQ, Cayley R1 + STE QAT, 4D VPTQ), MOHAWK distillation, "
        "and speculative decoding ship in xFermat Studio Pro / Private Document Appliance (https://xfermat.com/pricing — ask@xfermat.com).\n"
        "Use `xfermat info`, `xfermat bench`, or `xfermat run <model_or_dir> --kv-bits 4|2` in this free Apache-2.0 Open Runtime.",
        file=sys.stderr,
    )
    return 2


def _build_offline_shared_bench_model(vocab: int = 128, d_model: int = 128, n_layers: int = 2) -> Any:
    import mlx.nn as nn

    class _MiniAttn(nn.Module):
        def __init__(self, n_heads: int = 2, n_kv: int = 1) -> None:
            super().__init__()
            self.n_heads = n_heads
            self.n_kv_heads = n_kv
            self.head_dim = d_model // n_heads
            self.scale = self.head_dim**-0.5
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, n_kv * self.head_dim, bias=False)
            self.v_proj = nn.Linear(d_model, n_kv * self.head_dim, bias=False)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            self.rope = nn.RoPE(self.head_dim)

        def __call__(self, x: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
            b, seq, _ = x.shape
            q = self.q_proj(x).reshape(b, seq, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = self.k_proj(x).reshape(b, seq, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = self.v_proj(x).reshape(b, seq, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            if cache is not None:
                q = self.rope(q, offset=cache.offset)
                k = self.rope(k, offset=cache.offset)
                k, v = cache.update_and_fetch(k, v)
            else:
                q = self.rope(q)
                k = self.rope(k)
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
            return self.o_proj(out.transpose(0, 2, 1, 3).reshape(b, seq, -1))

    class _MiniBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = _MiniAttn()

        def __call__(self, x: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
            return x + self.self_attn(x, mask=mask, cache=cache)

    class _MiniLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, d_model)
            self.layers = [_MiniBlock() for _ in range(n_layers)]
            self.lm_head = nn.Linear(d_model, vocab, bias=False)
            self.args = type("_Args", (), {"vocab_size": vocab, "model_type": "qwen2"})()

        def __call__(self, inputs: mx.array, cache: Any = None) -> mx.array:
            from mlx_lm.models.base import create_attention_mask

            h = self.embed_tokens(inputs)
            if cache is None:
                cache = [None] * len(self.layers)
            mask = create_attention_mask(h, cache[0])
            for lyr, c in zip(self.layers, cache):
                h = lyr(h, mask=mask, cache=c)
            return self.lm_head(h)

    model = _MiniLM()
    mx.eval(model.parameters())
    return model


def _cmd_shared_bench(args: argparse.Namespace) -> int:
    B = int(args.batch_size)
    prefix_len = int(args.prefix_len)
    suffix_len = int(args.suffix_len)
    max_tokens = int(args.max_tokens)
    n_threads = int(args.threads) if int(args.threads) > 0 else B
    if B < 1 or prefix_len < 1 or suffix_len < 1 or max_tokens < 1:
        print("--batch-size, --prefix-len, --suffix-len, and --max-tokens must all be >= 1.", file=sys.stderr)
        return 2

    model_label = args.model or "offline-synthetic-gqa"
    if args.model:
        try:
            import mlx_lm
        except ImportError:
            print("Install LLM support via: pip install 'xfermat[llm]'", file=sys.stderr)
            return 2
        target = Path(args.model)
        if target.is_dir() and (target / "xfermat_quant_config.json").exists():
            model, tok = load_compressed_model(args.model)
        else:
            loaded = mlx_lm.load(args.model)
            model, tok = loaded[0], loaded[1]
        vocab = int(getattr(getattr(model, "args", None), "vocab_size", 32000))
        seed_ids = tok.encode(
            "Shared document benchmark passage on local Apple Silicon execution. "
        ) if tok is not None else [1, 2, 3, 4]
        prefix_ids = (seed_ids * ((prefix_len // max(1, len(seed_ids))) + 2))[:prefix_len]
    else:
        mx.random.seed(1730)
        model = _build_offline_shared_bench_model()
        vocab = 128
        prefix_ids = np.random.default_rng(1730).integers(0, vocab, size=(prefix_len,), dtype=np.int32).tolist()

    rng = np.random.default_rng(1731)
    suffix_batches = [
        rng.integers(0, vocab, size=(max(1, suffix_len - (i % 4) * min(2, max(0, suffix_len - 1))),), dtype=np.int32).tolist()
        for i in range(B)
    ]

    rep = inspect_mlx_model(model)
    full_layers = [lp for lp in rep.layers if lp.attention == "full"]
    tot_ctx = prefix_len + suffix_len + max_tokens
    n_kv_heads = int(getattr(getattr(model, "args", None), "num_key_value_heads", 1) or 1)
    head_dim = int(full_layers[0].head_dim or 64) if full_layers else 64
    fp16_unshared_b = 2 * B * max(1, len(full_layers)) * n_kv_heads * tot_ctx * head_dim * 2

    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    t0 = time.perf_counter()
    with ContinuousBatchEngine(
        model,
        model_id=model_label,
        kv_preset=args.kv_preset,
        max_batch_size=B,
        prefill_chunk_size=256,
        auto_start=False,
    ) as eng:
        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            futs = [
                pool.submit(
                    eng.submit,
                    prefix_ids,
                    sids,
                    max_tokens=max_tokens,
                    request_id=f"client-{i}",
                )
                for i, sids in enumerate(suffix_batches)
            ]
            req_futs = [f.result() for f in futs]
        results = [rf.result() for rf in req_futs]
        st = eng.stats()
    wall_s = max(time.perf_counter() - t0, 1e-6)
    peak_gib = float(mx.get_peak_memory()) / float(1024**3) if hasattr(mx, "get_peak_memory") else 0.0
    shared_kv_b = int(st["peak_kv_nbytes"]["total"])
    total_gen = sum(len(r.tokens) for r in results)

    payload: dict[str, Any] = {
        "version": __version__,
        "device": str(mx.default_device()),
        "model": model_label,
        "kv_preset": args.kv_preset,
        "batch_size": B,
        "threads": n_threads,
        "prefix_len": prefix_len,
        "total_generated_tokens": total_gen,
        "wall_ms": round(wall_s * 1000.0, 2),
        "agg_tok_s": round(total_gen / wall_s, 2),
        "shared_kv_mb": round(shared_kv_b / (1024**2), 3),
        "unshared_fp16_kv_mb": round(fp16_unshared_b / (1024**2), 3),
        "kv_savings_vs_fp16_x": round(fp16_unshared_b / max(shared_kv_b, 1), 2),
        "prefix_builds": int(st["prefix_builds"]),
        "prefix_coalesced_admissions": int(st["prefix_coalesced_admissions"]),
        "peak_gpu_gib": round(peak_gib, 4),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"xFermat Open Runtime v{__version__} Shared-Prefix Benchmark ({model_label})")
        print(f"  Batch / Threads     : B={B} / {n_threads} caller threads (prefix_builds={payload['prefix_builds']}, coalesced={payload['prefix_coalesced_admissions']})")
        print(f"  Shared KV RAM       : {payload['shared_kv_mb']:.3f} MB vs {payload['unshared_fp16_kv_mb']:.3f} MB FP16 ({payload['kv_savings_vs_fp16_x']:.2f}x smaller)")
        print(f"  Throughput / Wall   : {payload['agg_tok_s']:.1f} agg tok/s ({total_gen} tok in {payload['wall_ms']:.1f} ms)")
        print(f"  Peak GPU RAM        : {payload['peak_gpu_gib']:.4f} GiB")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xfermat",
        description="xFermat v1.7.0 Open Runtime: Apple Silicon Metal GPU kernels, KIVI KV-cache & compressed model runner.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="Show version, device, bundled tensor status, and pillars.")

    bench_p = sub.add_parser("bench", help="Run fast live GPU verification & micro-benchmarks.")
    bench_p.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")

    sb_p = sub.add_parser(
        "shared-bench",
        help="Run concurrent multi-client shared-prefix KIVI benchmark (ContinuousBatchEngine + DocumentKVStore).",
    )
    sb_p.add_argument(
        "--model",
        default=None,
        help="Optional Hugging Face / mlx-lm repo ID or local directory (omitted runs compact offline GQA self-check).",
    )
    sb_p.add_argument("--batch-size", type=int, default=4, help="Concurrent slots sharing 1x prefix (default: 4).")
    sb_p.add_argument("--prefix-len", type=int, default=128, help="Shared prefix length in tokens (default: 128).")
    sb_p.add_argument("--suffix-len", type=int, default=16, help="Base divergent suffix length in tokens (default: 16).")
    sb_p.add_argument("--max-tokens", type=int, default=8, help="Decoded tokens per request (default: 8).")
    sb_p.add_argument("--threads", type=int, default=0, help="Concurrent caller threads (default: batch size).")
    sb_p.add_argument(
        "--kv-preset",
        default="balanced_3_16b",
        choices=("balanced_3_16b", "ultra_1_85b", "ultra_1_81b", "high_3_48b"),
        help="KVTuner / KIVI compression preset for shared prefix.",
    )
    sb_p.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")

    run_p = sub.add_parser("run", help="Load a compressed xFermat directory or Hugging Face / mlx-lm model and generate text.")
    run_p.add_argument("saved_dir", help="Local xFermat compressed model directory or Hugging Face / mlx-lm repo ID.")
    run_p.add_argument(
        "--prompt",
        default="Summarize why a tiled GPU algorithm runs faster when intermediate values remain in on-chip shared memory?",
        help="Prompt to run on the saved model.",
    )
    run_p.add_argument("--max-tokens", type=int, default=64, help="Maximum generated tokens.")
    run_p.add_argument(
        "--kv-bits",
        type=int,
        default=0,
        choices=(0, 4, 2),
        help="KIVI KV-cache bit-width during generation (0 disables, 4 or 2 enables fused Metal KIVI cache).",
    )
    run_p.add_argument(
        "--kv-outlier-ratio",
        type=float,
        default=-1.0,
        help="Salient Key channel promotion ratio at 2-bit KIVI (-1.0 auto: 0.625 at 2-bit / 0.0 at 4-bit, or 0.0..1.0).",
    )
    run_p.add_argument(
        "--prefill-chunk-size",
        type=int,
        default=512,
        help="Chunk length for memory-bounded long-context KIVI prefill (default: 512).",
    )

    comp_p = sub.add_parser("compress", help="Offline Weight Surgery & VPTQ compiler (xFermat Pro / Enterprise).")
    comp_p.add_argument("extra", nargs=argparse.REMAINDER, help="Passed arguments (Pro/Enterprise CLI only).")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for the ``xfermat`` CLI and ``python -m fermat``."""
    args = build_parser().parse_args(argv)
    if args.command == "info":
        return _cmd_info()
    if args.command == "bench":
        return _cmd_bench(as_json=args.json)
    if args.command == "shared-bench":
        return _cmd_shared_bench(args)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "compress":
        return _cmd_compress(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
