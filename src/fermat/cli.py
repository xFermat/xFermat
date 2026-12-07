"""Command-line interface for xFermat Open Runtime (`info`, `bench`, and `run`)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import mlx.core as mx
import numpy as np

from fermat import (
    CRTModularGEMM,
    FermatConfig,
    FermatModel,
    FermatRegisterQuantLinear,
    HadamardQuantLinear,
    __version__,
    chunked_prefill_with_cache,
    flash_tiled_attention,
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xfermat",
        description="xFermat v1.5.0 Open Runtime: Apple Silicon Metal GPU kernels, KIVI KV-cache & compressed model runner.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="Show version, device, bundled tensor status, and pillars.")

    bench_p = sub.add_parser("bench", help="Run fast live GPU verification & micro-benchmarks.")
    bench_p.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")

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
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "compress":
        return _cmd_compress(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
