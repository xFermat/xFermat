"""Verification suite for the xFermat v2.3.2 Open Runtime package (excludes private compiler IP)."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from fermat import (
    CRTModularGEMM,
    ChainedPrefixKVCache,
    ContinuousBatchEngine,
    DocumentKVStore,
    ExpertPrefetcher,
    FermatConfig,
    FermatEngine,
    FermatKIVICache,
    FermatMoEReader,
    FermatMoEWriter,
    FermatModel,
    FermatRegisterQuantLinear,
    HadamardQuantLinear,
    MonarchLinear,
    MultiDocChainedScheduler,
    QuantizedKVCache,
    RadixPrefixKVTree,
    RadixPrefixNode,
    SSDLayer,
    ScheduledClientResult,
    ServerConfig,
    SharedPrefixKVCache,
    SharedPrefixSlotScheduler,
    StreamingSwitchGLU,
    WinogradConv2d,
    __version__,
    alphaevolve_4x4_complex_matmul,
    attach_fermat_kv,
    build_offline_moe_transformer,
    chunked_prefill_with_cache,
    convert_and_attach_moe_streaming,
    create_openai_server,
    estimate_moe_mac_profiles,
    estimate_moe_streaming_budget,
    estimate_radix_kv_memory,
    flash_tiled_attention,
    forward_swiglu_mlx,
    fused_swiglu_rht,
    generate_moe_streaming,
    inspect_mlx_model,
    kronecker_hadamard_factor,
    kv_cache_nbytes,
    list_labs,
    load_alphaevolve_tensors,
    load_alphatensor_factorizations,
    load_compressed_model,
    make_chained_prefix_cache,
    make_document_key,
    make_kvtuner_prompt_cache,
    make_radix_path_key,
    make_shared_prefix_cache,
    merge_flash_lse,
    normalize_ple_conv1d_weight,
    pack_expert_weights,
    prefill_prefix_segment,
    register_quantized_matmul,
    save_compressed_model,
    score_kvtuner_layer_sensitivities,
    split_kivi_cache_segment,
    split_prompt_cache,
)
from fermat.cli import main as cli_main


def test_private_compiler_modules_excluded() -> None:
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "fermat"
    for secret_mod in (
        "surgery.py",
        "codebook.py",
        "distill.py",
        "speculative.py",
        "studio_server.py",
        "specialist_router.py",
        "workspace_index.py",
        "doc_index.py",
        "voice_stt.py",
        "moe_pro.py",
        "symabs_vq8.py",
    ):
        assert not (pkg_dir / secret_mod).exists(), f"Private module leaked: {secret_mod}"


def test_bundled_tensors_and_bilinear_kernels() -> None:
    ae = load_alphaevolve_tensors()
    assert set(ae.keys()) == {"ae_245_r32", "ae_333_r23", "ae_444_r48", "ae_445_r61", "ae_555_r93"}
    at = load_alphatensor_factorizations()
    assert len(at) >= 90

    a_re = mx.random.normal((64, 64)).astype(mx.float32)
    a_im = mx.random.normal((64, 64)).astype(mx.float32)
    b_re = mx.random.normal((64, 64)).astype(mx.float32)
    b_im = mx.random.normal((64, 64)).astype(mx.float32)
    c_re, c_im = alphaevolve_4x4_complex_matmul(a_re, a_im, b_re, b_im)
    ref_re = a_re @ b_re - a_im @ b_im
    ref_im = a_re @ b_im + a_im @ b_re
    mx.eval(c_re, c_im, ref_re, ref_im)
    assert float(mx.max(mx.abs(c_re - ref_re)).item()) < 1e-3
    assert float(mx.max(mx.abs(c_im - ref_im)).item()) < 1e-3


def test_crt_ozaki_fp64_and_autotuner() -> None:
    rng = np.random.default_rng(7)
    a64 = rng.standard_normal((64, 64), dtype=np.float64)
    b64 = rng.standard_normal((64, 64), dtype=np.float64)
    ref = a64 @ b64
    crt = CRTModularGEMM(backend="gpu_120bit")
    out = crt.matmul(a64, b64, scheme="ozaki2")
    assert float(np.linalg.norm(out - ref) / np.linalg.norm(ref)) < 1e-14

    engine = FermatEngine()
    a16 = mx.random.normal((128, 128)).astype(mx.float16)
    b16 = mx.random.normal((128, 128)).astype(mx.float16)
    y = engine.matmul(a16, b16, mode="auto")
    mx.eval(y)
    assert y.shape == (128, 128)


def test_kivi_kv_cache_and_flash_attention() -> None:
    q = mx.random.normal((1, 4, 256, 64)).astype(mx.float16)
    k = mx.random.normal((1, 4, 256, 64)).astype(mx.float16)
    v = mx.random.normal((1, 4, 256, 64)).astype(mx.float16)
    out = flash_tiled_attention(q, k, v, causal=True, backend="auto")
    mx.eval(out)
    assert out.shape == q.shape

    kv = QuantizedKVCache(bits=4, k_group_size=64, residual_len=64)
    k_step = mx.random.normal((1, 4, 1, 64)).astype(mx.float16)
    v_step = mx.random.normal((1, 4, 1, 64)).astype(mx.float16)
    k_all, v_all = kv.update_and_fetch(k_step, v_step)
    assert k_all.shape[2] == 1 and v_all.shape[2] == 1

    # D=128 GQA SIMDgroup Mixed-KIVI decode + O(1) trim verification (v0.8.0+)
    kv128 = QuantizedKVCache(bits=2, k_group_size=64, residual_len=64, k_outlier_ratio=0.625)
    k_pre = mx.random.normal((1, 2, 128, 128)).astype(mx.float16)
    v_pre = mx.random.normal((1, 2, 128, 128)).astype(mx.float16)
    kv128.update(k_pre, v_pre)
    q_dec = mx.random.normal((1, 12, 1, 128)).astype(mx.float16)
    out_dec = kv128.decode_attention(q_dec, gqa_packed=True)
    mx.eval(out_dec)
    assert out_dec.shape == (1, 12, 1, 128)
    assert kv128.trim(4) == 4 and kv128.offset == 124


def test_hadamard_persistence_roundtrip(tmp_path: Path) -> None:
    w = (mx.random.normal((128, 128)) * 0.05).astype(mx.float16)
    hq = HadamardQuantLinear.from_linear(w, bits=4, group_size=64, seed=42, two_sided=False)
    x = mx.random.normal((4, 128)).astype(mx.float16)
    y_before = hq(x)
    mx.eval(y_before)

    cfg = FermatConfig(
        d_model=64, d_ff=128, n_layers=2, n_heads=2, out_dim=64, vocab_size=64, mixer_type="hybrid_ssd_flash"
    )
    model = FermatModel(cfg)
    save_dir = save_compressed_model(model, tmp_path / "ckpt")
    reloaded, _ = load_compressed_model(save_dir)
    out = reloaded(mx.array([[1, 2, 3]], dtype=mx.int32))
    mx.eval(out)
    assert out.shape == (1, 3, 64)


def test_structured_ssd_conv_and_cli() -> None:
    assert __version__ == "2.3.2"
    assert kronecker_hadamard_factor(1536) == (12, 128)
    gate = mx.random.normal((2, 256)).astype(mx.float16)
    up = mx.random.normal((2, 256)).astype(mx.float16)
    rht_out = fused_swiglu_rht(gate, up, seed=7, block_size=256)
    mx.eval(rht_out)
    assert rht_out.shape == (2, 256)

    monarch = MonarchLinear(64, 64)
    ssd = SSDLayer(d_model=64, n_heads=2, state_dim=8, chunk_size=16)
    conv = WinogradConv2d(in_channels=4, out_channels=4)
    x = mx.random.normal((1, 16, 64)).astype(mx.float16)
    y_m = monarch(x)
    y_s = ssd(x)
    img = mx.random.normal((1, 8, 8, 4)).astype(mx.float16)
    y_c = conv(img)
    mx.eval(y_m, y_s, y_c)
    assert y_m.shape == (1, 16, 64)
    assert y_s.shape == (1, 16, 64)
    assert y_c.shape == (1, 8, 8, 4)

    assert cli_main(["info"]) == 0
    assert cli_main(["bench", "--json"]) == 0
    assert cli_main(["compress"]) == 2

    # Register 2/3-bit GEMV + chunked prefill verification (v0.9.0+)
    ql3 = nn.QuantizedLinear(192, 64, bias=False, group_size=64, bits=3)
    ql3.set_dtype(mx.float16)
    xr = mx.random.normal((2, 192)).astype(mx.float16)
    mx.eval(ql3.parameters(), xr)
    yr_ref = ql3(xr)
    yr_reg = register_quantized_matmul(xr, ql3.weight, ql3.scales, ql3.biases, bits=3, group_size=64, mode="auto")
    mx.eval(yr_ref, yr_reg)
    assert float(mx.max(mx.abs(yr_ref.astype(mx.float32) - yr_reg.astype(mx.float32))).item()) < 2e-3

    # Verify chunked_prefill_with_cache on hybrid FermatModel
    hc_cfg = FermatConfig(d_model=64, d_ff=128, n_layers=4, n_heads=2, out_dim=64, vocab_size=64, mixer_type="hybrid_ssd_flash")
    hc_m = FermatModel(hc_cfg)
    mx.eval(hc_m.parameters())
    hc_lg, _ = chunked_prefill_with_cache(hc_m, mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32), chunk_size=2)
    mx.eval(hc_lg)
    assert tuple(hc_lg.shape) == (1, 1, 64)

    # Persistent hardware-keyed autotune cache roundtrip (v1.0.0+)
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        cache_file = Path(td) / "autotune_cache.json"
        eng_cold = FermatEngine(cache_path=cache_file)
        _ = eng_cold.quantized_matmul(
            xr, ql3.weight, ql3.scales, ql3.biases, bits=3, group_size=64, mode="auto", min_autotune_elems=1
        )
        assert cache_file.exists()
        eng_warm = FermatEngine(cache_path=cache_file)
        assert eng_warm.autotune_cache_stats()["quant_gemv"] >= 1

    # v1.1.0: M=5 speculative-verify & bfloat16 vectorized register GEMV parity
    x_m5 = mx.random.normal((5, 192)).astype(mx.float16)
    y_m5 = register_quantized_matmul(
        x_m5, ql3.weight, ql3.scales, ql3.biases, bits=3, group_size=64, mode="register_gemv_sg2"
    )
    ref_m5 = mx.quantized_matmul(x_m5, ql3.weight, ql3.scales, ql3.biases, transpose=True, group_size=64, bits=3)
    mx.eval(y_m5, ref_m5)
    assert y_m5.shape == (5, 64)
    assert float(mx.max(mx.abs(y_m5 - ref_m5)).item()) < 5e-2

    x_bf = x_m5.astype(mx.bfloat16)
    w_bf = nn.QuantizedLinear(192, 64, bits=3, group_size=64, bias=False)
    w_bf.set_dtype(mx.bfloat16)
    mx.eval(w_bf.parameters(), x_bf)
    y_bf = register_quantized_matmul(
        x_bf, w_bf.weight, w_bf.scales, w_bf.biases, bits=3, group_size=64, mode="register_gemv_sg2"
    )
    ref_bf = mx.quantized_matmul(x_bf, w_bf.weight, w_bf.scales, w_bf.biases, transpose=True, group_size=64, bits=3)
    mx.eval(y_bf, ref_bf)
    assert y_bf.dtype == mx.bfloat16
    assert y_bf.shape == (5, 64)
    assert float(mx.max(mx.abs(y_bf.astype(mx.float32) - ref_bf.astype(mx.float32))).item()) < 5e-2

    # v1.2.0: Autotuned Split-K bf16 KIVI GQA decode & persistent kivi_splitk cache key
    k_bf = mx.random.normal((1, 2, 128, 128), dtype=mx.bfloat16)
    v_bf = mx.random.normal((1, 2, 128, 128), dtype=mx.bfloat16)
    q_bf = mx.random.normal((1, 12, 1, 128), dtype=mx.bfloat16)
    kv_bf = QuantizedKVCache(bits=2, k_group_size=64, k_outlier_ratio=0.625)
    kv_bf.update(k_bf, v_bf)
    out_bf = kv_bf.decode_attention(q_bf, scale=1.0 / (128**0.5), gqa_packed=True, autotune_splits=True)
    kd_bf, vd_bf = kv_bf.fetch_dequantized()
    ref_sdpa_bf = mx.fast.scaled_dot_product_attention(q_bf, kd_bf, vd_bf, scale=1.0 / (128**0.5))
    mx.eval(out_bf, ref_sdpa_bf)
    assert out_bf.shape == (1, 12, 1, 128)
    assert out_bf.dtype == mx.bfloat16
    with tempfile.TemporaryDirectory() as td2:
        eng_sk = FermatEngine(cache_path=Path(td2) / "splitk_cache.json")
        sk_stats = eng_sk.kivi_splitk_cache_stats()
        assert "kivi_splitk" in sk_stats and isinstance(sk_stats["kivi_splitk"], int)
    # v1.3.0: Pre-reserved block growth & fused Metal 2-bit/mixed KIVI update
    kv_v13 = QuantizedKVCache(bits=2, k_group_size=64, residual_len=64, k_outlier_ratio=0.625)
    kv_v13.reserve_blocks(16)
    kv_v13.update(
        mx.random.normal((1, 2, 128, 128), dtype=mx.bfloat16),
        mx.random.normal((1, 2, 128, 128), dtype=mx.bfloat16),
    )
    out_v13 = kv_v13.decode_attention(mx.random.normal((1, 12, 1, 128), dtype=mx.bfloat16), scale=1.0 / (128**0.5))
    mx.eval(out_v13)
    assert out_v13.shape == (1, 12, 1, 128) and kv_v13.offset == 128
    # v1.4.0: Attention sinks (sink_tokens=4), variance Key salience, crest limit & v_group_size
    kv_v14 = QuantizedKVCache(
        bits=2,
        k_group_size=64,
        residual_len=64,
        k_outlier_ratio=0.625,
        sink_tokens=4,
        k_salient_metric="var",
        k_hi_crest_limit=6.5,
        v_group_size=64,
    )
    kv_v14.update(
        mx.random.normal((1, 2, 132, 128), dtype=mx.bfloat16),
        mx.random.normal((1, 2, 132, 128), dtype=mx.bfloat16),
    )
    out_v14 = kv_v14.decode_attention(mx.random.normal((1, 12, 1, 128), dtype=mx.bfloat16), scale=1.0 / (128**0.5))
    mx.eval(out_v14)
    assert out_v14.shape == (1, 12, 1, 128) and kv_v14.offset == 132 and kv_v14.sink_len == 4
    # v1.4.1: v_bits=3, v_group_size=128 Split-K & exact reserve_blocks parity
    kv_v141 = QuantizedKVCache(
        bits=2,
        k_group_size=64,
        residual_len=64,
        k_outlier_ratio=0.625,
        sink_tokens=4,
        k_salient_metric="var",
        k_hi_crest_limit=6.5,
        v_bits=3,
        v_group_size=128,
    )
    kv_v141.reserve_blocks(4)
    kv_v141.update(
        mx.random.normal((1, 8, 196, 128), dtype=mx.bfloat16),
        mx.random.normal((1, 8, 196, 128), dtype=mx.bfloat16),
    )
    out_v141 = kv_v141.decode_attention(mx.random.normal((1, 32, 1, 128), dtype=mx.bfloat16), scale=1.0 / (128**0.5))
    mx.eval(out_v141)
    assert out_v141.shape == (1, 32, 1, 128) and kv_v141.offset == 196 and kv_v141.sink_len == 4


def test_v150_rht_kvtuner_plugin_doc_cache_and_labs(tmp_path: Path) -> None:
    # 1. TurboQuant RHT-LM Value compression (v_bits in {1, 2}) + Split-H GQA-8
    for v_b in (1, 2):
        kv_rht = QuantizedKVCache(
            bits=2,
            k_group_size=64,
            residual_len=64,
            k_outlier_ratio=0.5,
            sink_tokens=4,
            k_salient_metric="var",
            v_bits=v_b,
            v_quant_mode="rht_lm",
        )
        kv_rht.update(
            mx.random.normal((1, 2, 196, 128), dtype=mx.bfloat16),
            mx.random.normal((1, 2, 196, 128), dtype=mx.bfloat16),
        )
        assert kv_rht.v_biases is None
        out_rht = kv_rht.decode_attention(mx.random.normal((1, 16, 1, 128), dtype=mx.bfloat16), scale=1.0 / (128**0.5))
        mx.eval(out_rht)
        assert out_rht.shape == (1, 16, 1, 128) and kv_rht.offset == 196

    # 2. KVTuner layer sensitivity scoring & heterogeneous cache allocation on duck-typed model
    class _MiniAttn(nn.Module):
        def __init__(self, hidden: int = 256, n_heads: int = 2, n_kv: int = 1) -> None:
            super().__init__()
            self.n_heads = n_heads
            self.n_kv_heads = n_kv
            self.head_dim = hidden // n_heads
            self.scale = self.head_dim**-0.5
            self.q_proj = nn.Linear(hidden, hidden, bias=False)
            self.k_proj = nn.Linear(hidden, n_kv * self.head_dim, bias=False)
            self.v_proj = nn.Linear(hidden, n_kv * self.head_dim, bias=False)
            self.o_proj = nn.Linear(hidden, hidden, bias=False)
            self.rope = nn.RoPE(self.head_dim)

        def __call__(self, x: mx.array, mask=None, cache=None) -> mx.array:
            b, seq, _ = x.shape
            q = self.q_proj(x).reshape(b, seq, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = self.k_proj(x).reshape(b, seq, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = self.v_proj(x).reshape(b, seq, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            q, k = self.rope(q), self.rope(k, offset=cache.offset if cache is not None else 0)
            k, v = cache.update_and_fetch(k, v) if cache is not None else (k, v)
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
            return self.o_proj(out.transpose(0, 2, 1, 3).reshape(b, seq, -1))

    class _MiniBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = _MiniAttn()

        def __call__(self, x: mx.array, mask=None, cache=None) -> mx.array:
            return x + self.self_attn(x, mask=mask, cache=cache)

    class _MiniInner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(64, 256)
            self.layers = [_MiniBlock() for _ in range(4)]

        def __call__(self, inputs: mx.array, cache=None) -> mx.array:
            h = self.embed_tokens(inputs)
            for lyr, c in zip(self.layers, cache or [None] * len(self.layers)):
                h = lyr(h, mask="causal" if h.shape[1] > 1 else None, cache=c)
            return h

    class _MiniLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _MiniInner()
            self.lm_head = nn.Linear(256, 64, bias=False)

        def __call__(self, inputs: mx.array, cache=None) -> mx.array:
            return self.lm_head(self.model(inputs, cache=cache))

    m = _MiniLM()
    mx.eval(m.parameters())
    sens = score_kvtuner_layer_sensitivities(m, mx.random.randint(0, 64, (1, 64)), v_bits=1, v_quant_mode="rht_lm")
    assert len(sens) == 4
    kv_tuner = make_kvtuner_prompt_cache(m, preset="balanced_3_16b", sensitivities=sens, sink_tokens=4)
    assert len(kv_tuner) == 4 and all(isinstance(c, FermatKIVICache) for c in kv_tuner)

    # 3. mlx_plugin + DocumentKVStore snapshot/restore + Experimental Labs facade
    plugin_report = inspect_mlx_model(m, v_quant_mode="rht_lm")
    assert plugin_report.n_fermat_kv == 4
    plugin_cache, attach_rep = attach_fermat_kv(m, bits=2, v_bits=2, v_quant_mode="rht_lm")
    assert attach_rep.n_fermat_kv == 4 and len(plugin_cache) == 4
    lg, plugin_cache = chunked_prefill_with_cache(m, mx.random.randint(0, 64, (1, 130)), cache=plugin_cache, chunk_size=64)
    mx.eval(lg)
    assert tuple(lg.shape) == (1, 1, 64)

    store = DocumentKVStore(root=tmp_path / "doc_kv")
    doc_key = make_document_key(b"v150-runtime-test", model_id="mini-lm", config={"kv": "rht_lm"})
    store.save_prompt_cache(doc_key, plugin_cache)
    restored = store.load_prompt_cache(doc_key)
    assert restored is not None and len(restored) == 4
    assert all(c.offset == 130 for c in restored)

    # 4. v1.7.0+: SharedPrefixKVCache + Flash-LSE online merge across B=4 concurrent requests & slot scheduler
    shared_req = store.load_shared_prefix_cache(doc_key, batch_size=4, model=m)
    assert shared_req is not None and len(shared_req) == 4
    assert all(isinstance(c, SharedPrefixKVCache) for c in shared_req)
    lg4, shared_req = chunked_prefill_with_cache(m, mx.random.randint(0, 64, (4, 8)), cache=shared_req, chunk_size=4)
    mx.eval(lg4)
    assert tuple(lg4.shape) == (4, 1, 64)
    nb_dedup = kv_cache_nbytes(shared_req)
    assert nb_dedup["fermat"] == sum(c.prefix_nbytes + c.suffix_nbytes for c in shared_req)

    sched = SharedPrefixSlotScheduler.from_document_store(m, store, doc_key, max_batch_size=2)
    r1 = sched.admit_client([1, 2, 3], request_id="r1", max_tokens=2)
    r2 = sched.admit_client([4, 5, 6, 7, 8], request_id="r2", max_tokens=4)
    step1 = sched.step_batch()
    step2 = sched.step_batch()
    assert r1 in step1 and r2 in step1 and r1 in step2 and r2 in step2
    done_early = sched.retire_finished()
    assert len(done_early) == 1 and isinstance(done_early[0], ScheduledClientResult) and done_early[0].request_id == "r1"
    sched.admit_client([9, 10], request_id="r3", max_tokens=2)
    while sched.has_active:
        sched.step_batch()
        done_early.extend(sched.retire_finished())
    assert {r.request_id for r in done_early} == {"r1", "r2", "r3"}

    # 5. v1.7.0 M3: Thread-safe async ContinuousBatchEngine + `xfermat shared-bench --json`
    from concurrent.futures import ThreadPoolExecutor

    streamed: list[int] = []
    with ContinuousBatchEngine(m, store=store, model_id="mini-lm", max_batch_size=3, auto_start=False) as eng:
        pre_toks = [1, 2, 3, 4, 5, 6]
        with ThreadPoolExecutor(max_workers=3) as pool:
            sub_futs = [
                pool.submit(
                    eng.submit,
                    pre_toks,
                    [7 + i, 8 + i],
                    max_tokens=3,
                    on_token=(lambda tok_id: streamed.append(tok_id)) if i == 0 else None,
                    request_id=f"async-{i}",
                )
                for i in range(3)
            ]
            req_futs = [sf.result() for sf in sub_futs]
        res_async = [rf.result(timeout=15.0) for rf in req_futs]
        assert len(res_async) == 3 and all(len(r.tokens) == 3 for r in res_async)
        assert len(streamed) == 3 and eng.stats()["prefix_builds"] == 1
        assert eng.stats()["compaction_copies"] == 0
    assert cli_main(["shared-bench", "--batch-size", "3", "--prefix-len", "64", "--max-tokens", "4", "--json"]) == 0

    # 6. v1.8.0 M1: flush_residual() seam alignment, two-level ChainedPrefixKVCache, and zero-copy slot pool
    sys_c, _ = attach_fermat_kv(m, preset="balanced_3_16b", sink_tokens=4)
    _, sys_c = chunked_prefill_with_cache(m, mx.random.randint(0, 64, (1, 70)), cache=sys_c, chunk_size=32)
    flushed_tot = sum(c.flush_residual() for c in sys_c if hasattr(c, "flush_residual"))
    assert flushed_tot > 0
    doc_c = prefill_prefix_segment(m, [sys_c], mx.random.randint(0, 64, (1, 20)), chunk_size=16, flush_residual=True)
    chained = make_chained_prefix_cache([sys_c, doc_c], batch_size=2, model=m)
    assert all(isinstance(c, ChainedPrefixKVCache) for c in chained)
    assert kv_cache_nbytes(chained)["fermat"] == sum(c.prefix_nbytes + c.suffix_nbytes for c in chained)
    lg_ch, chained = chunked_prefill_with_cache(m, mx.random.randint(0, 64, (2, 4)), cache=chained, chunk_size=4)
    mx.eval(lg_ch)
    assert tuple(lg_ch.shape) == (2, 1, 64)
    sched_pool = SharedPrefixSlotScheduler(m, chained, max_batch_size=2, in_place_slots=True)
    p0 = sched_pool.admit_client([1, 2, 3], request_id="p0", max_tokens=1)
    p1 = sched_pool.admit_client([4, 5, 6, 7], request_id="p1", max_tokens=3)
    sched_pool.step_batch()
    done_p = sched_pool.retire_finished()
    assert len(done_p) == 1 and done_p[0].request_id == p0
    sched_pool.admit_client([8, 9], request_id="p2", max_tokens=2)
    assert sched_pool.slot_pool_hits == 1 and sched_pool.compaction_copies == 0
    while sched_pool.has_active:
        sched_pool.step_batch()
        done_p.extend(sched_pool.retire_finished())
    assert {r.request_id for r in done_p} == {p0, p1, "p2"} and sched_pool.cache is None

    # 7. v1.8.0 M2: MultiDocChainedScheduler LRU switching & adaptive slot pool + `xfermat chain-bench --json`
    multi = MultiDocChainedScheduler(
        m,
        [1, 2, 3, 4, 5, 6, 7, 8],
        max_cached_docs=2,
        max_batch_size=2,
        flush_residual=True,
    )
    res_da = multi.serve_doc_batch([10, 11, 12, 13], [("da-0", [20, 21], 2), ("da-1", [22, 23, 24], 4)], doc_id="A")
    res_db = multi.serve_doc_batch([30, 31, 32, 33], [("db-0", [25, 26], 2)], doc_id="B")
    res_da2 = multi.serve_doc_batch([10, 11, 12, 13], [("da-2", [27, 28], 2)], doc_id="A")
    assert len(res_da) == 2 and len(res_db) == 1 and len(res_da2) == 1
    st_m = multi.stats()
    assert st_m["system_builds"] == 1 and st_m["doc_builds"] == 2 and st_m["doc_lru_hits"] == 1
    assert cli_main(["chain-bench", "--batch-size", "3", "--sys-len", "64", "--doc-len", "64", "--max-tokens", "4", "--json"]) == 0
    assert cli_main(["chain-bench", "--mode", "single", "--batch-size", "2", "--doc-len", "64", "--max-tokens", "4", "--json"]) == 0

    # 8. v1.9.0 M1: Async ContinuousBatchEngine.submit_chained + byte-budgeted LRU pool
    chained_stream: list[int] = []
    with ContinuousBatchEngine(
        m,
        store=store,
        model_id="mini-lm",
        max_batch_size=3,
        max_cached_docs=2,
        max_cached_bytes_mb=0.05,
        auto_start=False,
    ) as ceng:
        sys_p = [1, 2, 3, 4]
        doc_a = [10, 11, 12, 13, 14]
        doc_b = [20, 21, 22, 23, 24]
        with ThreadPoolExecutor(max_workers=2) as cpool:
            cfuts = [
                cpool.submit(
                    ceng.submit_chained,
                    sys_p,
                    doc_a,
                    [30 + i, 31],
                    max_tokens=3,
                    sys_key="sys-open",
                    doc_key="doc-a",
                    on_token=(lambda tok_id: chained_stream.append(tok_id)) if i == 0 else None,
                    request_id=f"ch-a-{i}",
                )
                for i in range(2)
            ]
            rf_a = [f.result() for f in cfuts]
        ceng.start()
        res_ca = [r.result(timeout=15.0) for r in rf_a]
        res_cb = ceng.submit_chained(
            sys_p,
            doc_b,
            [35, 36],
            max_tokens=2,
            sys_key="sys-open",
            doc_key="doc-b",
        ).result(timeout=15.0)
        assert len(res_ca) == 2 and len(chained_stream) == 3 and len(res_cb.tokens) == 2
        st_c = ceng.stats()
        assert st_c["chained_system_builds"] == 1
        assert st_c["chained_doc_builds"] == 2
        assert st_c["chained_doc_coalesced_admissions"] == 1
        assert st_c["max_cached_bytes_mb"] == 0.05

    # 9. v1.9.0 M2: CLI `chain-bench --async --threads --max-cached-bytes-mb`
    assert cli_main([
        "chain-bench", "--async", "--threads", "3", "--batch-size", "3",
        "--sys-len", "64", "--doc-len", "64", "--max-tokens", "4",
        "--max-cached-bytes-mb", "0.5", "--json",
    ]) == 0
    assert cli_main([
        "chain-bench", "--mode", "single", "--async", "--threads", "2",
        "--batch-size", "2", "--doc-len", "64", "--max-tokens", "4", "--json",
    ]) == 0

    # 10. v1.10.0 M1: Generalized RadixPrefixKVTree (depth >= 3, flush splits, byte LRU, pure-MLX fallback)
    rk_test = make_radix_path_key(["seg0", "seg1", "seg2"], model_id="mini-lm")
    assert len(rk_test) == 64
    tree = RadixPrefixKVTree(m, store=store, model_id="mini-radix", max_batch_size=3, max_cached_nodes=8, max_cached_bytes_mb=0.5)
    t_pol = [1, 2, 3, 4, 5, 6]
    c_leg = [10, 11, 12, 13, 14, 15]
    d_s1 = [20, 21, 22, 23, 24, 25]
    d_s2 = [30, 31, 32, 33, 34, 35]
    out_r1 = tree.serve_batch([t_pol, c_leg, d_s1], [("rx0", [40, 41], 2), ("rx1", [42, 43, 44], 3)])
    out_r2 = tree.serve_batch([t_pol, c_leg, d_s2], [("rx2", [45, 46], 2)])
    assert len(out_r1) == 2 and len(out_r2) == 1
    assert tree.stats()["node_builds"] == 4 and tree.stats()["node_hits"] == 2 and tree.stats()["max_depth_seen"] == 3
    n_split_1 = tree.insert_prefix([50, 51, 52, 53, 54, 55, 56, 57])
    n_split_2 = tree.insert_prefix([50, 51, 52, 53, 58, 59, 60, 61])
    assert tree.stats()["node_splits"] == 1 and n_split_1.total_prefix_len() == 8 and n_split_2.total_prefix_len() == 8
    l_s, r_s = split_kivi_cache_segment(sys_c[0], 30, flush_residual=True)
    assert l_s.offset == 30 and r_s.offset == sys_c[0].offset - 30
    with ContinuousBatchEngine(m, store=store, model_id="mini-radix-eng", max_batch_size=3, max_cached_nodes=8, auto_start=False) as reng:
        fr0 = reng.submit_radix([t_pol, c_leg, d_s1], [40, 41], max_tokens=2, request_id="erx0")
        fr1 = reng.submit_radix([t_pol, c_leg, d_s1], [42, 43, 44], max_tokens=3, request_id="erx1")
        reng.start()
        assert len(fr0.result(timeout=15.0).tokens) == 2 and len(fr1.result(timeout=15.0).tokens) == 3
        assert reng.stats()["radix_max_depth"] == 3 and reng.stats()["radix_coalesced_admissions"] == 1

    # 11. v1.10.0 M2: CLI `radix-bench` (sync & `--async --prefix-lens --max-cached-nodes --max-cached-bytes-mb --json`)
    assert cli_main([
        "radix-bench", "--prefix-lens", "32,48,48", "--batch-size", "3",
        "--max-cached-nodes", "6", "--max-tokens", "4", "--json",
    ]) == 0
    assert cli_main([
        "radix-bench", "--prefix-lens", "32,48,48", "--async", "--threads", "3",
        "--batch-size", "3", "--max-cached-nodes", "6", "--max-cached-bytes-mb", "0.5",
        "--max-tokens", "4", "--json",
    ]) == 0
    assert cli_main(["radix-bench", "--prefix-lens", "0,16"]) == 2

    # 12. v1.11.0 M1: DocumentKVStore offline snapshot splitting & MoE Radix KV sizing telemetry
    split_src_key = make_document_key(b"v111-split-doc", model_id="mini-moe")
    store.save_prompt_cache(split_src_key, sys_c, flush_residual=True)
    lk_split = make_document_key(b"v111-split-left", model_id="mini-moe")
    rk_split = make_document_key(b"v111-split-right", model_id="mini-moe")
    l_snap, r_snap = store.split_prompt_cache(split_src_key, 24, left_key=lk_split, right_key=rk_split, flush_residual=True)
    assert l_snap[0].offset == 24 and r_snap[0].offset == sys_c[0].offset - 24
    assert store.load_prompt_cache(lk_split, backend="mlx")[0].offset == 24
    q30b_sz = estimate_radix_kv_memory(
        n_full_attn=48, n_kv_heads=4, head_dim=128, prefix_len=32768, batch_size=4, model_weights_gb=16.0
    )
    assert q30b_sz["kv_savings_vs_fp16_x"] > 15.0 and q30b_sz["fits_mac_ram_gb"]["24GB"] is True

    # 13. v2.0.0 M1: .fermat-moe expert streaming, Metal pool & ple.conv1d normalization
    moe_est = estimate_moe_streaming_budget("Qwen4-35B-A3B", max_expert_cache_mb=640.0, bits=2.5, group_size=256)
    assert moe_est["fits_8gb_m2_budget_2_5gb"] is True and moe_est["hot_experts_capacity_gain_pct"] >= 65.0
    mac_prof = estimate_moe_mac_profiles("Qwen4-35B-A3B", kv_context=16384)
    assert mac_prof["profiles"]["8GB"]["quant_modes"]["2.5bit"]["fits_profile_cap"] is True
    assert normalize_ple_conv1d_weight(np.zeros((64, 1, 4), dtype=np.float32)).shape == (64, 4, 1)
    rng_moe = np.random.default_rng(19)
    moe_dir = tmp_path / "moe_rt"
    moe_dir.mkdir(parents=True, exist_ok=True)
    arch_moe = moe_dir / "mini.fermat-moe"
    ew = {
        "gate_proj": rng_moe.normal(0.0, 0.04, (128, 128)).astype(np.float32),
        "up_proj": rng_moe.normal(0.0, 0.04, (128, 128)).astype(np.float32),
        "down_proj": rng_moe.normal(0.0, 0.04, (128, 128)).astype(np.float32),
    }
    with FermatMoEWriter(arch_moe, n_layers=1, n_experts=1) as mw:
        mw.write_expert(pack_expert_weights(0, 0, ew, bits=2.5, group_size=64))
    with FermatMoEReader(arch_moe, io_mode="pread") as mr:
        with ExpertPrefetcher(mr, max_expert_cache_mb=4.0, resident_mode="metal") as pf:
            sl_moe = StreamingSwitchGLU(layer_idx=0, prefetcher=pf, top_k=1)
            xm = mx.array(rng_moe.normal(0.0, 0.5, (1, 128)).astype(np.float16))
            ym = sl_moe(xm, np.array([[0]]), mx.ones((1, 1), dtype=mx.float16))
            mx.eval(ym)
            assert ym.shape == (1, 128) and pf.stats()["resident_experts"] == 1

    # 14. v2.0.0 M2: End-to-end MoE streaming runner + CLI `moe-bench`
    moe_m = build_offline_moe_transformer(
        vocab_size=256,
        hidden_size=128,
        moe_intermediate_size=128,
        n_layers=2,
        n_experts=8,
        top_k=2,
        include_ple_conv1d=True,
        ple_pytorch_layout=True,
        seed=2026,
    )
    with convert_and_attach_moe_streaming(
        moe_m,
        archive_path=moe_dir / "e2e.fermat-moe",
        bits=2.5,
        group_size=64,
        max_expert_cache_mb=16.0,
        kv_preset="balanced_3_16b",
    ) as mh:
        mres = generate_moe_streaming(mh, [1, 2, 3, 4, 5, 6], max_tokens=4, chunk_size=4)
        assert mres.generated_tokens == 4 and mres.conv1d_normalized_count == 2 and mres.peak_gpu_gb < 2.5
    assert cli_main([
        "moe-bench", "--bits", "2.5", "--cache-mb", "32", "--context-len", "32", "--steps", "4",
        "--n-layers", "2", "--n-experts", "8", "--top-k", "2", "--hidden-size", "128",
        "--intermediate-size", "128", "--json",
    ]) == 0

    labs_info = list_labs()
    assert any(item.name == "rns_ozaki" and item.on_llm_serving_path is False for item in labs_info)


def test_openai_compatible_serve_endpoints_and_prefix_reuse() -> None:
    import threading
    import urllib.request

    cfg = FermatConfig(
        d_model=64, d_ff=128, n_layers=2, n_heads=2, out_dim=64, vocab_size=64, mixer_type="hybrid_ssd_flash"
    )
    model = FermatModel(cfg)

    class _DummyTok:
        eos_token_id = 63

        def encode(self, text: str) -> list[int]:
            return [
                (ord(ch) - 192) if 192 <= ord(ch) < 255 else (ord(ch) % 63)
                for ch in text
            ] or [1]

        def decode(self, ids: list[int]) -> str:
            return "".join(chr(192 + (int(i) % 63)) for i in ids)

    srv = create_openai_server(
        ServerConfig(model="synthetic-tiny", port=0, kv_preset="none", default_max_tokens=4),
        model=model,
        tokenizer=_DummyTok(),
    )
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        port = srv.server_address[1]
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
            assert json.loads(r.read())["status"] == "ok"
        with urllib.request.urlopen(f"{base}/v1/models", timeout=5) as r:
            models = json.loads(r.read())
            assert models["object"] == "list" and models["data"][0]["id"] == "synthetic-tiny"

        req_t1 = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "abcd"}], "max_tokens": 3, "temperature": 0.0}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_t1, timeout=10) as r:
            d1 = json.loads(r.read())
            assert d1["choices"][0]["message"]["content"]
            reply1 = d1["choices"][0]["message"]["content"]

        req_t2_stream = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": "abcd"},
                        {"role": "assistant", "content": reply1},
                        {"role": "user", "content": "ef"},
                    ],
                    "max_tokens": 2,
                    "temperature": 0.0,
                    "stream": True,
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_t2_stream, timeout=10) as r:
            sse_raw = r.read().decode("utf-8")
        assert "data: [DONE]" in sse_raw and '"prefix_hit": true' in sse_raw

        req_ant = urllib.request.Request(
            f"{base}/v1/messages",
            data=json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2, "temperature": 0.0}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_ant, timeout=10) as r:
            ant = json.loads(r.read())
            assert ant["type"] == "message" and ant["content"][0]["text"]
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=3)
