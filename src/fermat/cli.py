"""Command-line interface for xFermat Open Runtime (`info`, `bench`, `shared-bench`, `chain-bench`, `radix-bench`, `moe-bench`, `run`, and `serve`)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import mlx.core as mx
import numpy as np

from fermat import (
    CRTModularGEMM,
    ContinuousBatchEngine,
    DocumentKVStore,
    FermatConfig,
    FermatModel,
    FermatRegisterQuantLinear,
    HadamardQuantLinear,
    KNOWN_MOE_SPECS,
    MultiDocChainedScheduler,
    RadixPrefixKVTree,
    __version__,
    build_offline_moe_transformer,
    chunked_prefill_with_cache,
    convert_and_attach_moe_streaming,
    estimate_moe_streaming_budget,
    flash_tiled_attention,
    generate_moe_streaming,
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
            try:
                from mlx_lm.layers.attention import create_attention_mask
            except ImportError:
                try:
                    from mlx_lm.models.base import create_attention_mask
                except ImportError:
                    create_attention_mask = None

            h = self.embed_tokens(inputs)
            if cache is None:
                cache = [None] * len(self.layers)
            mask = create_attention_mask(h, cache[0]) if create_attention_mask is not None else ("causal" if h.shape[1] > 1 else None)
            for lyr, c in zip(self.layers, cache):
                h = lyr(h, mask=mask, cache=c)
            return self.lm_head(h)

    model = _MiniLM()
    mx.eval(model.parameters())
    return model


def _load_bench_model(model_arg: Optional[str]) -> tuple[Any, Any, int, str]:
    model_label = model_arg or "offline-synthetic-gqa"
    if model_arg:
        try:
            import mlx_lm
        except ImportError as exc:
            raise RuntimeError("Install LLM support via: pip install 'xfermat[llm]'") from exc
        target = Path(model_arg)
        if target.is_dir() and (target / "xfermat_quant_config.json").exists():
            model, tok = load_compressed_model(model_arg)
        else:
            loaded = mlx_lm.load(model_arg)
            model, tok = loaded[0], loaded[1]
        vocab = int(getattr(getattr(model, "args", None), "vocab_size", 32000))
        return model, tok, vocab, model_label
    mx.random.seed(1730)
    return _build_offline_shared_bench_model(), None, 128, model_label


def _make_bench_tokens(
    tok: Any,
    vocab: int,
    length: int,
    *,
    seed: int,
    passage: str,
    add_special_tokens: bool = True,
) -> list[int]:
    if tok is not None:
        try:
            seed_ids = tok.encode(passage, add_special_tokens=add_special_tokens)
        except TypeError:
            seed_ids = tok.encode(passage)
        seed_ids = seed_ids or [1, 2, 3, 4]
        return [int(t) for t in (seed_ids * ((length // max(1, len(seed_ids))) + 2))[:length]]
    out = np.random.default_rng(seed).integers(0, vocab, size=(length,), dtype=np.int32).tolist()
    if out:
        out[0] = int(seed % max(1, vocab))
    return out


def _parse_prefix_lens(raw: str) -> list[int]:
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if not parts:
        raise ValueError("--prefix-lens must contain at least one positive integer")
    lens = [int(p) for p in parts]
    if any(v < 1 for v in lens):
        raise ValueError(f"--prefix-lens entries must all be >= 1, got {lens}")
    return lens


def _estimate_unshared_fp16_bytes(model: Any, prefix_len: int, suffix_len: int, max_tokens: int, n_seqs: int) -> int:
    rep = inspect_mlx_model(model)
    full_layers = [lp for lp in rep.layers if lp.attention == "full"]
    tot_ctx = int(prefix_len + suffix_len + max_tokens)
    n_kv_heads = int(getattr(getattr(model, "args", None), "num_key_value_heads", 1) or 1)
    head_dim = int(full_layers[0].head_dim or 64) if full_layers else 64
    return 2 * int(n_seqs) * max(1, len(full_layers)) * n_kv_heads * tot_ctx * head_dim * 2


def _cmd_shared_bench(args: argparse.Namespace) -> int:
    B = int(args.batch_size)
    prefix_len = int(args.prefix_len)
    suffix_len = int(args.suffix_len)
    max_tokens = int(args.max_tokens)
    n_threads = int(args.threads) if int(args.threads) > 0 else B
    if B < 1 or prefix_len < 1 or suffix_len < 1 or max_tokens < 1:
        print("--batch-size, --prefix-len, --suffix-len, and --max-tokens must all be >= 1.", file=sys.stderr)
        return 2

    try:
        model, tok, vocab, model_label = _load_bench_model(args.model)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    prefix_ids = _make_bench_tokens(
        tok, vocab, prefix_len, seed=1730,
        passage="Shared document benchmark passage on local Apple Silicon execution. ",
    )
    rng = np.random.default_rng(1731)
    suffix_batches = [
        rng.integers(0, vocab, size=(max(1, suffix_len - (i % 4) * min(2, max(0, suffix_len - 1))),), dtype=np.int32).tolist()
        for i in range(B)
    ]
    fp16_unshared_b = _estimate_unshared_fp16_bytes(model, prefix_len, suffix_len, max_tokens, B)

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


def _cmd_chain_bench(args: argparse.Namespace) -> int:
    B = int(args.batch_size)
    sys_len = int(args.sys_len)
    doc_len = int(args.doc_len)
    num_docs = int(args.num_docs)
    max_cached_docs = int(args.max_cached_docs)
    suffix_len = int(args.suffix_len)
    max_tokens = int(args.max_tokens)
    use_async = bool(getattr(args, "use_async", False))
    threads_raw = int(getattr(args, "threads", 0))
    max_cached_bytes_raw = getattr(args, "max_cached_bytes_mb", None)
    if B < 1 or sys_len < 0 or doc_len < 1 or num_docs < 1 or max_cached_docs < 1 or suffix_len < 1 or max_tokens < 1:
        print("Invalid non-positive parameter for chain-bench.", file=sys.stderr)
        return 2
    if threads_raw < 0:
        print("Invalid negative --threads for chain-bench.", file=sys.stderr)
        return 2
    max_cached_bytes_mb: Optional[float] = None
    if max_cached_bytes_raw is not None:
        max_cached_bytes_mb = float(max_cached_bytes_raw)
        if not math.isfinite(max_cached_bytes_mb) or max_cached_bytes_mb <= 0:
            print("Invalid non-positive --max-cached-bytes-mb for chain-bench.", file=sys.stderr)
            return 2
    n_threads = threads_raw if threads_raw > 0 else B

    eff_mode = "single" if (args.mode == "single" or sys_len == 0) else "two-level"
    try:
        model, tok, vocab, model_label = _load_bench_model(args.model)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    docs_tokens = [
        _make_bench_tokens(
            tok, vocab, doc_len, seed=1820 + d,
            passage=f"Private Document {d}: local compliance audit record & intellectual property confidentiality clause. ",
        )
        for d in range(num_docs)
    ]
    rng = np.random.default_rng(1831)
    n_req_per_doc = max(B, B + 2) if B > 1 else 2

    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    t0 = time.perf_counter()

    if eff_mode == "single":
        with ContinuousBatchEngine(
            model,
            model_id=model_label,
            kv_preset=args.kv_preset,
            max_batch_size=B,
            prefill_chunk_size=256,
            auto_start=use_async,
            in_place_slots=True,
            adaptive_slots=True,
            flush_residual=bool(args.flush_residual),
        ) as eng:
            reqs_single = []
            for d_idx, d_toks in enumerate(docs_tokens):
                for q_idx in range(n_req_per_doc):
                    s_len = max(1, suffix_len - (q_idx % 4) * min(2, max(0, suffix_len - 1)))
                    sids = rng.integers(0, vocab, size=(s_len,), dtype=np.int32).tolist()
                    mt = max(1, max_tokens - (q_idx % 2) * min(1, max_tokens - 1))
                    reqs_single.append((d_toks, sids, mt, f"s-d{d_idx}-q{q_idx}"))
            if use_async:
                with ThreadPoolExecutor(max_workers=n_threads) as pool:
                    sub_futs = [
                        pool.submit(eng.submit, d_toks, sids, max_tokens=mt, request_id=rid)
                        for d_toks, sids, mt, rid in reqs_single
                    ]
                    futs = [sf.result() for sf in sub_futs]
            else:
                futs = [eng.submit(d_toks, sids, max_tokens=mt, request_id=rid) for d_toks, sids, mt, rid in reqs_single]
            results = [f.result() for f in futs]
            st = eng.stats()
        system_builds = 0
        doc_builds = int(st["prefix_builds"])
        doc_lru_hits = int(st["prefix_cache_hits"])
        doc_evictions = 0
        doc_coalesced = int(st["prefix_coalesced_admissions"])
        cached_doc_bytes_mb = 0.0
        peak_doc_bytes_mb = 0.0
        tot_prefix_len = doc_len
        fp16_unshared_b = _estimate_unshared_fp16_bytes(model, tot_prefix_len, suffix_len, max_tokens, B * num_docs)
    elif use_async:
        sys_ids = _make_bench_tokens(
            tok, vocab, sys_len, seed=1810,
            passage="System Policy: obey confidentiality, cite exact clauses, keep all computation on-device. ",
        )
        visit_order = list(range(num_docs)) + ([0] if num_docs >= 2 else [0])
        results = []
        with ContinuousBatchEngine(
            model,
            model_id=model_label,
            kv_preset=args.kv_preset,
            max_batch_size=B,
            prefill_chunk_size=256,
            max_cached_docs=max_cached_docs,
            max_cached_bytes_mb=max_cached_bytes_mb,
            flush_residual=bool(args.flush_residual),
            in_place_slots=True,
            adaptive_slots=True,
            auto_start=False,
        ) as eng:
            for turn, d_idx in enumerate(visit_order):
                reqs_turn = []
                for q_idx in range(n_req_per_doc):
                    s_len = max(1, suffix_len - (q_idx % 4) * min(2, max(0, suffix_len - 1)))
                    sids = rng.integers(0, vocab, size=(s_len,), dtype=np.int32).tolist()
                    mt = max(1, max_tokens - (q_idx % 2) * min(1, max_tokens - 1))
                    reqs_turn.append((f"t{turn}-d{d_idx}-q{q_idx}", sids, mt))
                with ThreadPoolExecutor(max_workers=n_threads) as pool:
                    sub_futs = [
                        pool.submit(
                            eng.submit_chained,
                            sys_ids,
                            docs_tokens[d_idx],
                            sids,
                            max_tokens=mt,
                            sys_key="cli-sys",
                            doc_key=f"doc-{d_idx}",
                            request_id=rid,
                        )
                        for rid, sids, mt in reqs_turn
                    ]
                    req_futs = [sf.result() for sf in sub_futs]
                if turn == 0:
                    eng.start()
                results.extend(rf.result() for rf in req_futs)
            st = eng.stats()
        system_builds = int(st["chained_system_builds"])
        doc_builds = int(st["chained_doc_builds"])
        doc_lru_hits = int(st["chained_doc_lru_hits"])
        doc_evictions = int(st["chained_doc_evictions"])
        doc_coalesced = int(st["chained_doc_coalesced_admissions"])
        cached_doc_bytes_mb = float(st["chained_cached_doc_bytes"]) / float(1024**2)
        peak_doc_bytes_mb = float(st["chained_peak_doc_bytes"]) / float(1024**2)
        tot_prefix_len = sys_len + doc_len
        resident_docs = min(num_docs, max_cached_docs)
        fp16_unshared_b = _estimate_unshared_fp16_bytes(model, tot_prefix_len, suffix_len, max_tokens, B * resident_docs)
    else:
        sys_ids = _make_bench_tokens(
            tok, vocab, sys_len, seed=1810,
            passage="System Policy: obey confidentiality, cite exact clauses, keep all computation on-device. ",
        )
        sched = MultiDocChainedScheduler(
            model,
            sys_ids,
            model_id=model_label,
            kv_preset=args.kv_preset,
            max_batch_size=B,
            prefill_chunk_size=256,
            max_cached_docs=max_cached_docs,
            max_cached_bytes_mb=max_cached_bytes_mb,
            flush_residual=bool(args.flush_residual),
            in_place_slots=True,
            adaptive_slots=True,
        )
        visit_order = list(range(num_docs)) + ([0] if num_docs >= 2 else [0])
        results = []
        for turn, d_idx in enumerate(visit_order):
            reqs_turn = []
            for q_idx in range(n_req_per_doc):
                s_len = max(1, suffix_len - (q_idx % 4) * min(2, max(0, suffix_len - 1)))
                sids = rng.integers(0, vocab, size=(s_len,), dtype=np.int32).tolist()
                mt = max(1, max_tokens - (q_idx % 2) * min(1, max_tokens - 1))
                reqs_turn.append((f"t{turn}-d{d_idx}-q{q_idx}", sids, mt))
            results.extend(sched.serve_doc_batch(docs_tokens[d_idx], reqs_turn, doc_id=f"doc-{d_idx}"))
        st = sched.stats()
        system_builds = int(st["system_builds"])
        doc_builds = int(st["doc_builds"])
        doc_lru_hits = int(st["doc_lru_hits"])
        doc_evictions = int(st["doc_evictions"])
        doc_coalesced = 0
        cached_doc_bytes_mb = float(st["cached_doc_bytes"]) / float(1024**2)
        peak_doc_bytes_mb = float(st["peak_doc_bytes"]) / float(1024**2)
        tot_prefix_len = sys_len + doc_len
        resident_docs = min(num_docs, max_cached_docs)
        fp16_unshared_b = _estimate_unshared_fp16_bytes(model, tot_prefix_len, suffix_len, max_tokens, B * resident_docs)

    wall_s = max(time.perf_counter() - t0, 1e-6)
    peak_gib = float(mx.get_peak_memory()) / float(1024**3) if hasattr(mx, "get_peak_memory") else 0.0
    chained_kv_b = int(st["peak_kv_nbytes"]["total"])
    total_gen = sum(len(r.tokens) for r in results)

    payload: dict[str, Any] = {
        "version": __version__,
        "device": str(mx.default_device()),
        "model": model_label,
        "mode": eff_mode,
        "async": use_async,
        "threads": n_threads if use_async else 1,
        "kv_preset": args.kv_preset,
        "flush_residual": bool(args.flush_residual),
        "batch_size": B,
        "sys_len": 0 if eff_mode == "single" else sys_len,
        "doc_len": doc_len,
        "num_docs": num_docs,
        "max_cached_docs": max_cached_docs,
        "max_cached_bytes_mb": max_cached_bytes_mb,
        "total_requests": len(results),
        "total_generated_tokens": total_gen,
        "wall_ms": round(wall_s * 1000.0, 2),
        "agg_tok_s": round(total_gen / wall_s, 2),
        "chained_kv_mb": round(chained_kv_b / (1024**2), 3),
        "unshared_fp16_kv_mb": round(fp16_unshared_b / (1024**2), 3),
        "kv_savings_vs_fp16_x": round(fp16_unshared_b / max(chained_kv_b, 1), 2),
        "system_builds": system_builds,
        "doc_builds": doc_builds,
        "doc_lru_hits": doc_lru_hits,
        "doc_evictions": doc_evictions,
        "doc_coalesced_admissions": doc_coalesced,
        "cached_doc_bytes_mb": round(cached_doc_bytes_mb, 4),
        "peak_doc_bytes_mb": round(peak_doc_bytes_mb, 4),
        "slot_pool_hits": int(st["slot_pool_hits"]),
        "trailing_trims": int(st["trailing_trims"]),
        "slot_swaps": int(st["slot_swaps"]),
        "compaction_copies": int(st["compaction_copies"]),
        "peak_gpu_gib": round(peak_gib, 4),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"xFermat Open Runtime v{__version__} Chained-Serving Benchmark [{eff_mode}{'/async' if use_async else ''}] ({model_label})")
        print(f"  Prefix / Docs       : sys={payload['sys_len']}, doc={doc_len}, num_docs={num_docs}, max_cached={max_cached_docs} (sys_builds={system_builds}, doc_builds={doc_builds}, lru_hits={doc_lru_hits}, evictions={doc_evictions})")
        if use_async or max_cached_bytes_mb is not None:
            print(f"  Async / Byte Pool   : threads={payload['threads']}, coalesced={doc_coalesced}, peak_doc_pool={payload['peak_doc_bytes_mb']:.3f} MB (budget={max_cached_bytes_mb})")
        print(f"  Slot Pool Churn     : hits={payload['slot_pool_hits']}, trims={payload['trailing_trims']}, swaps={payload['slot_swaps']}, dense_compacts={payload['compaction_copies']}")
        print(f"  Chained KV RAM      : {payload['chained_kv_mb']:.3f} MB vs {payload['unshared_fp16_kv_mb']:.3f} MB FP16 ({payload['kv_savings_vs_fp16_x']:.2f}x smaller)")
        print(f"  Throughput / Wall   : {payload['agg_tok_s']:.1f} agg tok/s ({total_gen} tok in {payload['wall_ms']:.1f} ms)")
        print(f"  Peak GPU RAM        : {payload['peak_gpu_gib']:.4f} GiB")
    return 0


def _cmd_radix_bench(args: argparse.Namespace) -> int:
    try:
        prefix_lens = _parse_prefix_lens(args.prefix_lens)
    except ValueError as exc:
        print(f"Invalid --prefix-lens for radix-bench: {exc}", file=sys.stderr)
        return 2

    B = int(args.batch_size)
    num_leaves = int(args.num_leaves)
    max_cached_nodes = int(args.max_cached_nodes)
    suffix_len = int(args.suffix_len)
    max_tokens = int(args.max_tokens)
    use_async = bool(getattr(args, "use_async", False))
    threads_raw = int(getattr(args, "threads", 0))
    max_cached_bytes_raw = getattr(args, "max_cached_bytes_mb", None)
    if B < 1 or num_leaves < 1 or max_cached_nodes < 1 or suffix_len < 1 or max_tokens < 1:
        print("Invalid non-positive parameter for radix-bench.", file=sys.stderr)
        return 2
    if threads_raw < 0:
        print("Invalid negative --threads for radix-bench.", file=sys.stderr)
        return 2
    max_cached_bytes_mb: Optional[float] = None
    if max_cached_bytes_raw is not None:
        max_cached_bytes_mb = float(max_cached_bytes_raw)
        if not math.isfinite(max_cached_bytes_mb) or max_cached_bytes_mb <= 0:
            print("Invalid non-positive --max-cached-bytes-mb for radix-bench.", file=sys.stderr)
            return 2
    n_threads = threads_raw if threads_raw > 0 else B

    try:
        model, tok, vocab, model_label = _load_bench_model(args.model)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    ancestors = [
        _make_bench_tokens(
            tok,
            vocab,
            seg_len,
            seed=1900 + lvl,
            passage=f"TenantPolicy Level {lvl}: enforce on-device hardware custody and verbatim audit traceability. ",
            add_special_tokens=(lvl == 0),
        )
        for lvl, seg_len in enumerate(prefix_lens[:-1])
    ]
    leaf_leads = ("Clause", "Exhibit", "Schedule", "Directive", "Protocol", "Article")
    leaves = [
        _make_bench_tokens(
            tok,
            vocab,
            prefix_lens[-1],
            seed=1950 + leaf_idx * 17,
            passage=f"{leaf_leads[leaf_idx % len(leaf_leads)]} {leaf_idx + 1}.1: Leaf vault rules in Facility {leaf_idx}. ",
            add_special_tokens=(len(prefix_lens) == 1),
        )
        for leaf_idx in range(num_leaves)
    ]
    anc_keys = [f"anc-{lvl}-{seg_len}" for lvl, seg_len in enumerate(prefix_lens[:-1])]
    rng = np.random.default_rng(1931)
    n_req_per_leaf = max(B, B + 2) if B > 1 else 2
    visit_order = list(range(num_leaves)) + [0]

    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="xfermat_radix_cli_") as tmpdir:
        store = DocumentKVStore(tmpdir)
        results = []
        if use_async:
            with ContinuousBatchEngine(
                model,
                store=store,
                model_id=model_label,
                kv_preset=args.kv_preset,
                max_batch_size=B,
                prefill_chunk_size=256,
                max_cached_nodes=max_cached_nodes,
                max_cached_bytes_mb=max_cached_bytes_mb,
                flush_residual=bool(args.flush_residual),
                in_place_slots=True,
                adaptive_slots=True,
                auto_start=False,
            ) as eng:
                for turn, leaf_idx in enumerate(visit_order):
                    segs = ancestors + [leaves[leaf_idx]]
                    s_keys = anc_keys + [f"leaf-{leaf_idx}-{prefix_lens[-1]}"]
                    reqs_turn = []
                    for q_idx in range(n_req_per_leaf):
                        s_len = max(1, suffix_len - (q_idx % 4) * min(2, max(0, suffix_len - 1)))
                        sids = rng.integers(0, vocab, size=(s_len,), dtype=np.int32).tolist()
                        mt = max(1, max_tokens - (q_idx % 2) * min(1, max_tokens - 1))
                        reqs_turn.append((f"t{turn}-l{leaf_idx}-q{q_idx}", sids, mt))
                    with ThreadPoolExecutor(max_workers=n_threads) as pool:
                        sub_futs = [
                            pool.submit(
                                eng.submit_radix,
                                segs,
                                sids,
                                max_tokens=mt,
                                segment_keys=s_keys,
                                request_id=rid,
                            )
                            for rid, sids, mt in reqs_turn
                        ]
                        req_futs = [sf.result() for sf in sub_futs]
                    if turn == 0:
                        eng.start()
                    results.extend(rf.result() for rf in req_futs)
                st = eng.stats()
            node_builds = int(st["radix_node_builds"])
            node_hits = int(st["radix_node_hits"])
            store_hits = int(st["radix_node_store_hits"])
            node_evictions = int(st["radix_node_evictions"])
            node_splits = int(st["radix_node_splits"])
            coalesced = int(st["radix_coalesced_admissions"])
            resident_nodes = int(st["radix_resident_nodes"])
            total_nodes = int(st["radix_total_nodes"])
            resident_bytes_mb = float(st["radix_resident_bytes"]) / float(1024**2)
            peak_bytes_mb = float(st["radix_peak_bytes"]) / float(1024**2)
            max_depth = int(st["radix_max_depth"])
        else:
            tree = RadixPrefixKVTree(
                model,
                store=store,
                model_id=model_label,
                kv_preset=args.kv_preset,
                max_batch_size=B,
                prefill_chunk_size=256,
                max_cached_nodes=max_cached_nodes,
                max_cached_bytes_mb=max_cached_bytes_mb,
                flush_residual=bool(args.flush_residual),
                in_place_slots=True,
                adaptive_slots=True,
            )
            for turn, leaf_idx in enumerate(visit_order):
                segs = ancestors + [leaves[leaf_idx]]
                s_keys = anc_keys + [f"leaf-{leaf_idx}-{prefix_lens[-1]}"]
                reqs_turn = []
                for q_idx in range(n_req_per_leaf):
                    s_len = max(1, suffix_len - (q_idx % 4) * min(2, max(0, suffix_len - 1)))
                    sids = rng.integers(0, vocab, size=(s_len,), dtype=np.int32).tolist()
                    mt = max(1, max_tokens - (q_idx % 2) * min(1, max_tokens - 1))
                    reqs_turn.append((f"t{turn}-l{leaf_idx}-q{q_idx}", sids, mt))
                results.extend(tree.serve_batch(segs, reqs_turn, segment_keys=s_keys))
            st = tree.stats()
            node_builds = int(st["node_builds"])
            node_hits = int(st["node_hits"])
            store_hits = int(st["node_store_hits"])
            node_evictions = int(st["node_evictions"])
            node_splits = int(st["node_splits"])
            coalesced = 0
            resident_nodes = int(st["resident_nodes"])
            total_nodes = int(st["total_nodes"])
            resident_bytes_mb = float(st["resident_bytes"]) / float(1024**2)
            peak_bytes_mb = float(st["peak_resident_bytes"]) / float(1024**2)
            max_depth = int(st["max_depth_seen"])

    wall_s = max(time.perf_counter() - t0, 1e-6)
    peak_gib = float(mx.get_peak_memory()) / float(1024**3) if hasattr(mx, "get_peak_memory") else 0.0
    radix_kv_b = int(st["peak_kv_nbytes"]["total"])
    total_gen = sum(len(r.tokens) for r in results)
    tot_prefix_len = sum(prefix_lens)
    fp16_unshared_b = _estimate_unshared_fp16_bytes(model, tot_prefix_len, suffix_len, max_tokens, B)

    payload: dict[str, Any] = {
        "version": __version__,
        "device": str(mx.default_device()),
        "model": model_label,
        "mode": "radix",
        "async": use_async,
        "threads": n_threads if use_async else 1,
        "kv_preset": args.kv_preset,
        "flush_residual": bool(args.flush_residual),
        "batch_size": B,
        "prefix_lens": prefix_lens,
        "depth": len(prefix_lens),
        "total_prefix_len": tot_prefix_len,
        "num_leaves": num_leaves,
        "max_cached_nodes": max_cached_nodes,
        "max_cached_bytes_mb": max_cached_bytes_mb,
        "total_requests": len(results),
        "total_generated_tokens": total_gen,
        "wall_ms": round(wall_s * 1000.0, 2),
        "agg_tok_s": round(total_gen / wall_s, 2),
        "radix_kv_mb": round(radix_kv_b / (1024**2), 3),
        "unshared_fp16_kv_mb": round(fp16_unshared_b / (1024**2), 3),
        "kv_savings_vs_fp16_x": round(fp16_unshared_b / max(radix_kv_b, 1), 2),
        "radix_node_builds": node_builds,
        "radix_node_hits": node_hits,
        "radix_node_store_hits": store_hits,
        "radix_node_evictions": node_evictions,
        "radix_node_splits": node_splits,
        "radix_coalesced_admissions": coalesced,
        "radix_resident_nodes": resident_nodes,
        "radix_total_nodes": total_nodes,
        "radix_resident_bytes_mb": round(resident_bytes_mb, 4),
        "radix_peak_bytes_mb": round(peak_bytes_mb, 4),
        "radix_max_depth": max_depth,
        "slot_pool_hits": int(st["slot_pool_hits"]),
        "trailing_trims": int(st["trailing_trims"]),
        "slot_swaps": int(st["slot_swaps"]),
        "compaction_copies": int(st["compaction_copies"]),
        "peak_gpu_gib": round(peak_gib, 4),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"xFermat Open Runtime v{__version__} Radix-Prefix Benchmark [{'async' if use_async else 'sync'}] ({model_label})")
        print(f"  Prefix Tree         : lens={prefix_lens} (total={tot_prefix_len}, max_depth={max_depth}), leaves={num_leaves}, builds={node_builds}, hits={node_hits}, store_hits={store_hits}, evictions={node_evictions}")
        print(f"  Pool / Async        : threads={payload['threads']}, coalesced={coalesced}, peak_pool={payload['radix_peak_bytes_mb']:.3f} MB (nodes={max_cached_nodes}, budget={max_cached_bytes_mb})")
        print(f"  Slot Pool Churn     : hits={payload['slot_pool_hits']}, trims={payload['trailing_trims']}, swaps={payload['slot_swaps']}, dense_compacts={payload['compaction_copies']}")
        print(f"  Radix KV RAM        : {payload['radix_kv_mb']:.3f} MB vs {payload['unshared_fp16_kv_mb']:.3f} MB FP16 ({payload['kv_savings_vs_fp16_x']:.2f}x smaller)")
        print(f"  Throughput / Wall   : {payload['agg_tok_s']:.1f} agg tok/s ({total_gen} tok in {payload['wall_ms']:.1f} ms)")
        print(f"  Peak GPU RAM        : {payload['peak_gpu_gib']:.4f} GiB")
    return 0


def _cmd_moe_bench(args: argparse.Namespace) -> int:
    bits = float(args.bits)
    group_size = max(32, int(args.group_size))
    cache_mb = max(4.0, float(args.cache_mb))
    context_len = max(8, int(args.context_len))
    steps = max(2, int(args.steps))
    kv_preset = None if str(args.kv_preset) == "none" else str(args.kv_preset)
    prefetch_ahead = bool(args.prefetch_ahead)

    if args.model:
        source_obj: Any = str(args.model)
        model_label = Path(args.model).name
    else:
        source_obj = build_offline_moe_transformer(
            vocab_size=2048,
            hidden_size=max(128, int(args.hidden_size)),
            moe_intermediate_size=max(128, int(args.intermediate_size)),
            n_layers=max(2, int(args.n_layers)),
            n_experts=max(4, int(args.n_experts)),
            top_k=max(1, min(int(args.top_k), int(args.n_experts))),
            include_ple_conv1d=True,
            ple_pytorch_layout=True,
            seed=2026,
        )
        model_label = f"offline-moe-{args.n_layers}L-{args.n_experts}E-A{args.top_k}"

    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()

    with convert_and_attach_moe_streaming(
        source_obj,
        bits=bits,
        group_size=group_size,
        max_expert_cache_mb=cache_mb,
        prefetch_ahead=prefetch_ahead,
        kv_preset=kv_preset,
        resident_mode="metal",
    ) as handle:
        vocab_n = int(getattr(getattr(handle.model, "args", None), "vocab_size", 2048))
        rng = np.random.default_rng(7)
        prompt_ids = rng.integers(0, vocab_n, size=context_len, dtype=np.int32).tolist()
        chunk_sz = min(256, max(16, context_len))

        _ = generate_moe_streaming(
            handle,
            prompt_ids[: min(32, context_len)],
            max_tokens=2,
            chunk_size=min(32, chunk_sz),
            kv_preset=kv_preset,
        )
        res = generate_moe_streaming(
            handle,
            prompt_ids,
            max_tokens=steps,
            chunk_size=chunk_sz,
            kv_preset=kv_preset,
        )
        st = handle.stats()
        q4_35b_budget = estimate_moe_streaming_budget(
            KNOWN_MOE_SPECS["Qwen4-35B-A3B"],
            bits=bits,
            group_size=group_size,
            max_expert_cache_mb=max(cache_mb, 640.0),
        )

    payload = {
        "command": "moe-bench",
        "version": __version__,
        "device": str(mx.default_device()),
        "model": model_label,
        "bits": bits,
        "group_size": group_size,
        "cache_mb": cache_mb,
        "kv_preset": kv_preset,
        "prefetch_ahead": prefetch_ahead,
        "pinned_mb": st.get("pinned_mb", 0.0),
        "resident_mb": res.expert_cache_mb,
        "peak_resident_mb": st.get("peak_resident_mb", res.expert_cache_mb),
        "peak_gpu_gib": res.peak_gpu_gb,
        "qwen4_35b_budget": q4_35b_budget,
        **res.to_dict(),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"xFermat Open Runtime v{__version__} MoE Streaming Benchmark ({model_label})")
        print(
            f"  Expert Quant/Cache  : {bits:.1f}-bit Hadamard (gs={group_size}), "
            f"resident={res.expert_cache_mb:.2f} MB / cap={cache_mb:.1f} MB, hit_rate={res.hit_rate:.3f}"
        )
        print(
            f"  Async Prefetch      : ahead={prefetch_ahead}, submitted={res.prefetch_submitted}, "
            f"hits={res.prefetch_hits}, sync_loads={res.sync_loads}, conv1d_norm={res.conv1d_normalized_count}"
        )
        print(
            f"  Prefill / Decode    : {context_len} tok in {res.prefill_ms:.1f} ms | "
            f"{res.generated_tokens} tok ({res.decode_tok_s:.1f} tok/s), KV={res.kv_cache_mb:.2f} MB"
        )
        print(f"  Peak GPU RAM        : {res.peak_gpu_gb:.4f} GiB")
    return 0


def _validate_serve_args(args: argparse.Namespace) -> Optional[str]:
    """Validate ``xfermat serve`` arguments before loading weights or binding a port."""
    model_raw = str(getattr(args, "model", "") or "").strip()
    if not model_raw:
        return "ERROR: model argument must not be empty. Pass a local model/bundle directory or a Hugging Face repo ID."

    port = int(getattr(args, "port", 8421))
    if not (0 <= port <= 65535):
        return f"ERROR: --port must be between 0 and 65535, got {port}."

    prefill_chunk = int(getattr(args, "prefill_chunk_size", 512))
    if prefill_chunk < 16:
        return f"ERROR: --prefill-chunk-size must be >= 16, got {prefill_chunk}."

    max_tokens = int(getattr(args, "max_tokens", 512))
    if max_tokens < 1:
        return f"ERROR: --max-tokens must be >= 1, got {max_tokens}."

    moe_cache_raw = getattr(args, "moe_cache_mb", None)
    if moe_cache_raw is not None:
        moe_cache_mb = float(moe_cache_raw)
        if not math.isfinite(moe_cache_mb) or moe_cache_mb <= 0.0:
            return f"ERROR: --moe-cache-mb must be a positive finite number, got {moe_cache_mb!r}."

    doc_cache_dir = getattr(args, "doc_cache_dir", None)
    if doc_cache_dir:
        dc_path = Path(str(doc_cache_dir)).expanduser()
        if dc_path.exists() and not dc_path.is_dir():
            return f"ERROR: --doc-cache-dir must be a directory path, not a file: {dc_path}"

    moe_archive_raw = getattr(args, "moe_archive", None)
    if moe_archive_raw:
        arch_path = Path(str(moe_archive_raw)).expanduser()
        if not arch_path.exists():
            return f"ERROR: --moe-archive file not found: {arch_path}"
        if not arch_path.is_file():
            return f"ERROR: --moe-archive must point to a .fermat-moe archive file, not a directory: {arch_path}"

    looks_local = (
        model_raw.startswith(("/", "./", "../", "~/"))
        or model_raw in (".", "..")
        or model_raw.endswith(".fermat-moe")
    )
    model_path = Path(model_raw).expanduser()
    if looks_local and not model_path.exists():
        return (
            f"ERROR: Local model path does not exist: {model_path}. "
            "Pass an existing directory or a Hugging Face repo ID (e.g. mlx-community/Qwen2.5-1.5B-Instruct-4bit)."
        )
    if model_path.exists():
        if model_path.is_file():
            if model_raw.endswith(".fermat-moe"):
                return (
                    f"ERROR: '{model_path}' is a .fermat-moe archive file, not a model directory. "
                    "Pass the base model directory as <model> with '--moe-archive <file>', or use a bundle directory containing moe_streaming_config.json."
                )
            return f"ERROR: Local model path must be a directory, not a file: {model_path}"
        cfg_path = model_path / "moe_streaming_config.json"
        if cfg_path.is_file():
            try:
                moe_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                return f"ERROR: Invalid moe_streaming_config.json in {model_path}: {exc}"
            if not isinstance(moe_cfg, dict):
                return f"ERROR: moe_streaming_config.json must contain a JSON object: {cfg_path}"
            if not moe_archive_raw:
                arch_name = str(moe_cfg.get("archive_file") or "experts.fermat-moe").strip()
                if not arch_name or "/" in arch_name or "\\" in arch_name or arch_name in (".", ".."):
                    return f"ERROR: Invalid archive_file {arch_name!r} in {cfg_path}"
                bundle_arch = model_path / arch_name
                if not bundle_arch.is_file():
                    return f"ERROR: Bundle archive listed in moe_streaming_config.json not found: {bundle_arch}"
            src_raw = str(moe_cfg.get("source_model_dir") or "").strip()
            has_local_cfg = (model_path / "config.json").is_file()
            if not (has_local_cfg and src_raw in ("", ".", "./")):
                if not src_raw:
                    return f"ERROR: {cfg_path} is missing required 'source_model_dir'."
                src_dir = Path(src_raw).expanduser()
                if not src_dir.is_absolute():
                    src_dir = model_path / src_dir
                if not src_dir.is_dir() or not (src_dir / "config.json").is_file():
                    return f"ERROR: source_model_dir in {cfg_path} does not exist or lacks config.json: {src_dir}"
    return None


def _cmd_serve(args: argparse.Namespace) -> int:
    err = _validate_serve_args(args)
    if err is not None:
        print(err, file=sys.stderr)
        return 2

    from fermat.openai_server import ServerConfig, serve_openai

    cfg = ServerConfig(
        model=str(args.model),
        host=str(args.host),
        port=int(args.port),
        kv_preset=str(args.kv_preset),
        kv_bits=int(args.kv_bits),
        prefill_chunk_size=max(16, int(args.prefill_chunk_size)),
        doc_cache=bool(args.doc_cache),
        doc_cache_dir=args.doc_cache_dir,
        api_key=args.api_key,
        served_model_name=args.served_model_name,
        default_max_tokens=max(1, int(args.max_tokens)),
        wrap_linear=bool(args.wrap_linear),
        moe_archive=args.moe_archive,
        moe_cache_mb=(512.0 if args.moe_cache_mb is None else max(16.0, float(args.moe_cache_mb))),
        moe_cache_auto=False,
    )
    return serve_openai(cfg)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xfermat",
        description="xFermat v2.3.1 Open Runtime: Apple Silicon Metal GPU kernels, KIVI KV-cache & compressed model runner.",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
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

    cb_p = sub.add_parser(
        "chain-bench",
        help="Run single-doc or 2-level SystemPolicy + Doc chained-prefix benchmark (sync or --async).",
    )
    cb_p.add_argument(
        "--model",
        default=None,
        help="Optional Hugging Face / mlx-lm repo ID or local directory (omitted runs compact offline GQA self-check).",
    )
    cb_p.add_argument(
        "--mode",
        default="two-level",
        choices=("two-level", "single"),
        help="Benchmark mode: 2-level SystemPolicy + Doc(s) chaining or single-level doc (default: two-level).",
    )
    cb_p.add_argument("--sys-len", type=int, default=64, help="SystemPolicy prefix length (0 forces single mode; default: 64).")
    cb_p.add_argument("--doc-len", type=int, default=64, help="Document prefix length per doc (default: 64).")
    cb_p.add_argument("--num-docs", type=int, default=2, help="Distinct documents to cycle through (default: 2).")
    cb_p.add_argument("--max-cached-docs", type=int, default=2, help="LRU document delta cache capacity (default: 2).")
    cb_p.add_argument(
        "--max-cached-bytes-mb",
        type=float,
        default=None,
        help="Optional byte ceiling (MiB) for the LRU document delta pool (default: unbounded count-only).",
    )
    cb_p.add_argument("--batch-size", type=int, default=4, help="Max concurrent slots per batch (default: 4).")
    cb_p.add_argument("--suffix-len", type=int, default=16, help="Base query suffix length (default: 16).")
    cb_p.add_argument("--max-tokens", type=int, default=8, help="Decoded tokens per request (default: 8).")
    cb_p.add_argument(
        "--async",
        dest="use_async",
        action="store_true",
        help="Use thread-safe ContinuousBatchEngine.submit_chained() async queue across caller threads.",
    )
    cb_p.add_argument("--threads", type=int, default=0, help="Concurrent caller threads in --async mode (default: batch size).")
    cb_p.add_argument(
        "--kv-preset",
        default="balanced_3_16b",
        choices=("balanced_3_16b", "ultra_1_85b", "ultra_1_81b", "high_3_48b"),
        help="KVTuner / KIVI compression preset.",
    )
    cb_p.add_argument(
        "--no-flush-residual",
        dest="flush_residual",
        action="store_false",
        default=True,
        help="Disable flush_residual() partial-tail seam alignment.",
    )
    cb_p.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")

    rb_p = sub.add_parser(
        "radix-bench",
        help="Run depth >= 3 RadixPrefixKVTree benchmark (sync or --async, byte-budgeted LRU + DocumentKVStore).",
    )
    rb_p.add_argument(
        "--model",
        default=None,
        help="Optional Hugging Face / mlx-lm repo ID or local directory (omitted runs compact offline GQA self-check).",
    )
    rb_p.add_argument(
        "--prefix-lens",
        default="64,128,128",
        help="Comma-separated positive segment lengths per radix depth (default: 64,128,128).",
    )
    rb_p.add_argument("--num-leaves", type=int, default=2, help="Distinct leaf branches to cycle across (default: 2).")
    rb_p.add_argument("--max-cached-nodes", type=int, default=16, help="Radix pool node capacity (default: 16).")
    rb_p.add_argument(
        "--max-cached-bytes-mb",
        type=float,
        default=None,
        help="Optional byte ceiling (MiB) for the radix KV cache pool (default: unbounded count-only).",
    )
    rb_p.add_argument("--batch-size", type=int, default=4, help="Max concurrent slots per batch (default: 4).")
    rb_p.add_argument("--suffix-len", type=int, default=16, help="Base query suffix length (default: 16).")
    rb_p.add_argument("--max-tokens", type=int, default=8, help="Decoded tokens per request (default: 8).")
    rb_p.add_argument(
        "--async",
        dest="use_async",
        action="store_true",
        help="Use thread-safe ContinuousBatchEngine.submit_radix() async queue across caller threads.",
    )
    rb_p.add_argument("--threads", type=int, default=0, help="Concurrent caller threads in --async mode (default: batch size).")
    rb_p.add_argument(
        "--kv-preset",
        default="balanced_3_16b",
        choices=("balanced_3_16b", "ultra_1_85b", "ultra_1_81b", "high_3_48b"),
        help="KVTuner / KIVI compression preset.",
    )
    rb_p.add_argument(
        "--no-flush-residual",
        dest="flush_residual",
        action="store_false",
        default=True,
        help="Disable flush_residual() partial-tail seam alignment.",
    )
    rb_p.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")

    mb_p = sub.add_parser(
        "moe-bench",
        help="Benchmark Sparse-MoE .fermat-moe expert streaming, 2.5-3-bit Hadamard packing, prefetch overlap & KIVI KV.",
    )
    mb_p.add_argument(
        "--bits",
        type=float,
        default=2.5,
        choices=(2.5, 3.0, 4.0),
        help="Expert Hadamard quantization bitwidth (default: 2.5).",
    )
    mb_p.add_argument("--group-size", type=int, default=256, help="Quantization group size (default: 256).")
    mb_p.add_argument("--cache-mb", type=float, default=128.0, help="Hot-expert Metal LRU cache capacity in MiB.")
    mb_p.add_argument("--context-len", type=int, default=512, help="Prefill prompt token count (default: 512).")
    mb_p.add_argument("--steps", type=int, default=24, help="Tokens to generate during decode (default: 24).")
    mb_p.add_argument("--n-layers", type=int, default=6, help="Offline MoE layers when --model is omitted (default: 6).")
    mb_p.add_argument("--n-experts", type=int, default=32, help="Offline experts per layer when --model is omitted (default: 32).")
    mb_p.add_argument("--top-k", type=int, default=4, help="Offline active experts per token (default: 4).")
    mb_p.add_argument("--hidden-size", type=int, default=512, help="Offline hidden size (default: 512).")
    mb_p.add_argument("--intermediate-size", type=int, default=512, help="Offline MoE intermediate size (default: 512).")
    mb_p.add_argument("--model", default=None, help="Optional local safetensors/HF MoE model directory.")
    mb_p.add_argument(
        "--kv-preset",
        default="balanced_3_16b",
        choices=("balanced_3_16b", "ultra_1_85b", "ultra_1_81b", "high_3_48b", "none"),
        help="Fermat KVTuner / KIVI preset (or 'none' for FP16 KVCache).",
    )
    mb_p.add_argument("--no-prefetch", dest="prefetch_ahead", action="store_false", default=True, help="Disable layer-ahead async prefetching.")
    mb_p.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")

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

    serve_p = sub.add_parser(
        "serve",
        help="Start OpenAI & Anthropic-compatible local server (/v1/chat/completions, /v1/models, /v1/messages) with KIVI KV & prefix reuse.",
    )
    serve_p.add_argument("model", help="Hugging Face repo ID (e.g. mlx-community/Qwen3-4B-4bit) or local model directory.")
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1 localhost only).")
    serve_p.add_argument("--port", type=int, default=8421, help="Bind port (default: 8421; 0 for ephemeral).")
    serve_p.add_argument(
        "--kv-preset",
        default="balanced_3_16b",
        choices=("balanced_3_16b", "ultra_1_85b", "ultra_1_81b", "high_3_48b", "none"),
        help="Compressed KIVI/KVTuner KV preset (default: balanced_3_16b; 'none' keeps FP16 KV).",
    )
    serve_p.add_argument("--kv-bits", type=int, default=4, choices=(4, 2, 0), help="Fallback KIVI bit-width (0 disables; default: 4).")
    serve_p.add_argument("--prefill-chunk-size", type=int, default=512, help="Chunk length for long-context KIVI prefill (default: 512).")
    serve_p.add_argument("--max-tokens", type=int, default=512, help="Default max completion tokens (default: 512).")
    serve_p.add_argument("--doc-cache", action="store_true", help="Persist long prompt KV snapshots to ~/.fermat/doc_kv_cache.")
    serve_p.add_argument("--doc-cache-dir", default=None, help="Optional custom DocumentKVStore directory.")
    serve_p.add_argument("--api-key", default=None, help="Optional local Bearer / X-API-Key token.")
    serve_p.add_argument("--served-model-name", default=None, help="Override model ID advertised by /v1/models.")
    serve_p.add_argument("--wrap-linear", action="store_true", help="Wrap dense linear projections with Fermat runtime kernels.")
    serve_p.add_argument("--moe-archive", default=None, help="Optional .fermat-moe expert archive for public MoE SSD streaming.")
    serve_p.add_argument(
        "--moe-cache-mb",
        type=float,
        default=None,
        help="Resident expert cache budget in MB when streaming .fermat-moe (default: auto; 896 MB for <=1400 MB pinned MoE models on 8 GB Macs, else 512 MB).",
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
    if args.command == "chain-bench":
        return _cmd_chain_bench(args)
    if args.command == "radix-bench":
        return _cmd_radix_bench(args)
    if args.command == "moe-bench":
        return _cmd_moe_bench(args)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "serve":
        return _cmd_serve(args)
    if args.command == "compress":
        return _cmd_compress(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
