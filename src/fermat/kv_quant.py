"""Post-11-Paper Pillar: KIVI-style 2-bit / 4-bit Asymmetric KV Cache with Fused Metal Decode.

Implements:
- Liu et al. (2024), "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache":
  per-channel Key quantization along time chunks (eliminating rotary/channel outliers)
  paired with per-token Value quantization along head_dim, plus a full-precision
  streaming residual buffer of length R=64.
- Custom Metal FlashDecode-KIVI kernels that keep all packed uint32 keys and values
  compressed in DRAM and unpack 2-bit / 4-bit integers on the fly in registers during
  single-token autoregressive decoding (L_q == 1), without materializing FP16 KV tensors.
"""

from __future__ import annotations

import math
import platform
import time
from typing import Any, Callable, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from fermat.io_algebra import flash_tiled_attention
from fermat.structured import _build_shuffle_butterfly_code, _has_metal, _signed_fwht_mlx_raw

_KIVI_STAGE1_CACHE: dict[tuple[Any, ...], object] = {}
_KIVI_GQA_STAGE1_CACHE: dict[tuple[Any, ...], object] = {}
_KIVI_REDUCE_CACHE: dict[tuple[Any, ...], object] = {}
_KIVI_MERGE_LSE_CACHE: dict[tuple[Any, ...], object] = {}
_KIVI_SUFFIX_MERGE_CACHE: dict[tuple[Any, ...], object] = {}
_KIVI_FLASH_PREFILL_CACHE: dict[tuple[int, int, int, int, int, int, bool], object] = {}
_KIVI_FLASH_SIMD_PREFILL_CACHE: dict[tuple[int, int, int, int, int, int, bool], object] = {}
_KIVI_QUANT_K_CACHE: dict[tuple[int, int, int, float], object] = {}
_KIVI_UNPACK_K_CACHE: dict[tuple[int, int, int, int], object] = {}
_KIVI_GATHER_KV_CACHE: dict[tuple[int, int, int, int, int, int, int], object] = {}
_KIVI_QUANT_V_CACHE: dict[tuple[int, int], object] = {}
_KIVI_QUANT_V_RHT_CACHE: dict[tuple[int, int], object] = {}
_KIVI_UNPACK_V_RHT_CACHE: dict[tuple[int, int], object] = {}
_RHT_LM_TABLE_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
_RHT_SIGN_CACHE: dict[int, mx.array] = {}
_KIVI_SPLITK_AUTOTUNE_CACHE: dict[tuple, int] = {}
_KIVI_SPLITK_ON_UPDATE: Optional[Callable[[tuple, int], None]] = None
_KIVI_CHIP_NAME_CACHE: Optional[str] = None
_KIVI_DUMMY_U32: Optional[mx.array] = None
_KIVI_DUMMY_U8: Optional[mx.array] = None
_KIVI_DUMMY_F32: Optional[mx.array] = None
_KIVI_DUMMY_I16: Optional[mx.array] = None
_KIVI_DUMMY_I32: Optional[mx.array] = None
_KIVI_DUMMY_HALF: dict[mx.Dtype, mx.array] = {}
_KIVI_ARANGE_I16: dict[int, mx.array] = {}
_KIVI_V_INFO_CACHE: dict[int, mx.array] = {}
_KIVI_P_INFO_CACHE: dict[tuple[int, ...], mx.array] = {}
_PREFIX_BATCH_MASKS: list[mx.array] = []


def _register_prefix_batch_mask(mask: Any) -> None:
    if isinstance(mask, mx.array):
        _PREFIX_BATCH_MASKS.append(mask)
        if len(_PREFIX_BATCH_MASKS) > 4:
            del _PREFIX_BATCH_MASKS[:-4]


def _is_registered_prefix_mask(mask: Any) -> bool:
    return isinstance(mask, mx.array) and any(m is mask for m in _PREFIX_BATCH_MASKS)


def _get_kivi_dummy_u32() -> mx.array:
    global _KIVI_DUMMY_U32
    if _KIVI_DUMMY_U32 is None:
        arr = mx.zeros((1,), dtype=mx.uint32)
        mx.eval(arr)
        _KIVI_DUMMY_U32 = arr
    return _KIVI_DUMMY_U32


def _get_kivi_dummy_u8() -> mx.array:
    global _KIVI_DUMMY_U8
    if _KIVI_DUMMY_U8 is None:
        arr = mx.zeros((1,), dtype=mx.uint8)
        mx.eval(arr)
        _KIVI_DUMMY_U8 = arr
    return _KIVI_DUMMY_U8


def _get_kivi_dummy_f32() -> mx.array:
    global _KIVI_DUMMY_F32
    if _KIVI_DUMMY_F32 is None:
        arr = mx.zeros((1,), dtype=mx.float32)
        mx.eval(arr)
        _KIVI_DUMMY_F32 = arr
    return _KIVI_DUMMY_F32


def _get_kivi_dummy_i16() -> mx.array:
    global _KIVI_DUMMY_I16
    if _KIVI_DUMMY_I16 is None:
        arr = mx.zeros((1,), dtype=mx.int16)
        mx.eval(arr)
        _KIVI_DUMMY_I16 = arr
    return _KIVI_DUMMY_I16


def _get_kivi_dummy_i32() -> mx.array:
    global _KIVI_DUMMY_I32
    if _KIVI_DUMMY_I32 is None:
        arr = mx.zeros((1,), dtype=mx.int32)
        mx.eval(arr)
        _KIVI_DUMMY_I32 = arr
    return _KIVI_DUMMY_I32


def _get_kivi_dummy_half(dtype: mx.Dtype) -> mx.array:
    arr = _KIVI_DUMMY_HALF.get(dtype)
    if arr is None:
        arr = mx.zeros((1,), dtype=dtype)
        mx.eval(arr)
        _KIVI_DUMMY_HALF[dtype] = arr
    return arr


def _get_kivi_arange_i16(top_c: int) -> mx.array:
    arr = _KIVI_ARANGE_I16.get(top_c)
    if arr is None:
        if len(_KIVI_ARANGE_I16) > 32:
            _KIVI_ARANGE_I16.clear()
        arr = mx.arange(top_c, dtype=mx.int16).reshape(1, 1, 1, top_c)
        mx.eval(arr)
        _KIVI_ARANGE_I16[top_c] = arr
    return arr


def _get_kivi_v_info(count: int) -> mx.array:
    arr = _KIVI_V_INFO_CACHE.get(count)
    if arr is None:
        if len(_KIVI_V_INFO_CACHE) > 256:
            _KIVI_V_INFO_CACHE.clear()
        arr = mx.array([count], dtype=mx.uint32)
        mx.eval(arr)
        _KIVI_V_INFO_CACHE[count] = arr
    return arr


def _get_kivi_p_info(key: tuple[int, ...]) -> mx.array:
    arr = _KIVI_P_INFO_CACHE.get(key)
    if arr is None:
        if len(_KIVI_P_INFO_CACHE) > 256:
            _KIVI_P_INFO_CACHE.clear()
        arr = mx.array(list(key), dtype=mx.uint32)
        mx.eval(arr)
        _KIVI_P_INFO_CACHE[key] = arr
    return arr


def _decode_kivi_splitk_choice(
    val: int, *, gqa_ratio: int, use_gqa_packed: bool, n_blocks: int
) -> tuple[int, int]:
    """Decode cached Split-K autotune integer into ``(gqa_pack, n_splits)``."""
    v = int(val)
    if use_gqa_packed and gqa_ratio == 8 and 4000 < v < 5000:
        return 4, min(max(1, v - 4000), n_blocks)
    g_pack = gqa_ratio if use_gqa_packed else 1
    return g_pack, min(max(1, v), n_blocks)


def _kivi_chip_name() -> str:
    global _KIVI_CHIP_NAME_CACHE
    if _KIVI_CHIP_NAME_CACHE is not None:
        return _KIVI_CHIP_NAME_CACHE
    chip = platform.processor() or platform.machine() or "unknown"
    try:
        info = mx.device_info()
        if isinstance(info, dict):
            dev = str(info.get("device_name") or "").strip()
            arch = str(info.get("architecture") or "").strip()
            if dev and arch:
                chip = f"{dev} ({arch})"
            elif dev or arch:
                chip = dev or arch
    except Exception:
        pass
    _KIVI_CHIP_NAME_CACHE = chip
    return chip


def _kivi_block_bucket(n_blocks: int) -> int:
    if n_blocks < 48:
        return 0
    if n_blocks < 96:
        return 64
    if n_blocks < 192:
        return 128
    if n_blocks < 384:
        return 256
    return 512


def _bench_kivi_pair_ms(
    fn_base: Callable[[], mx.array],
    fn_cand: Callable[[], mx.array],
    *,
    warmup: int = 1,
    trials: int = 3,
    inner: int = 6,
) -> tuple[float, float]:
    """Interleaved ABBA paired median latency (ms) for Split-K candidate selection."""
    for _ in range(warmup):
        mx.eval(fn_base())
        mx.eval(fn_cand())
    mx.synchronize()
    base_times: list[float] = []
    cand_times: list[float] = []
    for t in range(trials):
        order = (fn_base, fn_cand) if (t & 1) == 0 else (fn_cand, fn_base)
        res: list[float] = []
        for fn in order:
            t0 = time.perf_counter()
            for _ in range(inner):
                mx.eval(fn())
            mx.synchronize()
            res.append(((time.perf_counter() - t0) / inner) * 1000.0)
        if (t & 1) == 0:
            base_times.append(res[0])
            cand_times.append(res[1])
        else:
            cand_times.append(res[0])
            base_times.append(res[1])
    base_times.sort()
    cand_times.sort()
    mid = len(base_times) // 2
    return base_times[mid], cand_times[mid]


def _pack_bits_u32(q_int: mx.array, bits: int) -> mx.array:
    """Pack uint32 integer codes in ``[0, 2^bits - 1]`` along the last axis into uint32 words."""
    group_len = q_int.shape[-1]
    packs = 32 // bits
    words = group_len // packs
    shifts = (mx.arange(packs, dtype=mx.uint32) * bits).reshape((1,) * (q_int.ndim - 1) + (1, packs))
    return mx.sum(q_int.reshape(*q_int.shape[:-1], words, packs) << shifts, axis=-1)


def _unpack_bits_u32(w_u32: mx.array, bits: int) -> mx.array:
    """Unpack uint32 words along the last axis back to uint32 integer codes."""
    packs = 32 // bits
    mask = (1 << bits) - 1
    shifts = (mx.arange(packs, dtype=mx.uint32) * bits).reshape((1,) * w_u32.ndim + (packs,))
    unp = (w_u32[..., None] >> shifts) & mx.array(mask, dtype=mx.uint32)
    return unp.reshape(*w_u32.shape[:-1], w_u32.shape[-1] * packs)


def _pack_rht_bits_u32(q_int: mx.array, bits: int) -> mx.array:
    """Pure-MLX RHT Value packer matching ``_get_kivi_quant_pack_v_rht_kernel`` (including 3-bit)."""
    if bits in (1, 2, 4):
        return _pack_bits_u32(q_int, bits)
    if bits != 3:
        raise ValueError(f"Unsupported RHT bits={bits}; expected 1, 2, 3, or 4")
    d = int(q_int.shape[-1])
    if d % 32 != 0:
        raise ValueError(f"RHT 3-bit packing requires last dim divisible by 32, got {d}")
    n_grp = d // 32
    q_g = q_int.reshape(*q_int.shape[:-1], n_grp, 32)
    mask7 = mx.array(7, dtype=mx.uint32)
    w0 = mx.zeros(q_g.shape[:-1], dtype=mx.uint32)
    w1 = mx.zeros(q_g.shape[:-1], dtype=mx.uint32)
    w2 = mx.zeros(q_g.shape[:-1], dtype=mx.uint32)
    for j in range(32):
        val = q_g[..., j] & mask7
        bit0 = j * 3
        w_off = bit0 >> 5
        b_off = bit0 & 31
        if w_off == 0:
            w0 = w0 | (val << b_off)
            if b_off > 29:
                w1 = w1 | (val >> (32 - b_off))
        elif w_off == 1:
            w1 = w1 | (val << b_off)
            if b_off > 29:
                w2 = w2 | (val >> (32 - b_off))
        else:
            w2 = w2 | (val << b_off)
    return mx.stack([w0, w1, w2], axis=-1).reshape(*q_int.shape[:-1], n_grp * 3)


def _unpack_rht_bits_u32(w_u32: mx.array, bits: int, head_dim: int) -> mx.array:
    """Pure-MLX RHT Value unpacker matching ``_get_kivi_unpack_v_rht_kernel`` (including 3-bit)."""
    if bits in (1, 2, 4):
        return _unpack_bits_u32(w_u32, bits)
    if bits != 3:
        raise ValueError(f"Unsupported RHT bits={bits}; expected 1, 2, 3, or 4")
    n_grp = int(head_dim) // 32
    w_g = w_u32.reshape(*w_u32.shape[:-1], n_grp, 3)
    w0, w1, w2 = w_g[..., 0], w_g[..., 1], w_g[..., 2]
    mask7 = mx.array(7, dtype=mx.uint32)
    elems: list[mx.array] = []
    for j in range(32):
        bit0 = j * 3
        w_off = bit0 >> 5
        b_off = bit0 & 31
        if w_off == 0:
            v = w0 >> b_off
            if b_off > 29:
                v = v | (w1 << (32 - b_off))
        elif w_off == 1:
            v = w1 >> b_off
            if b_off > 29:
                v = v | (w2 << (32 - b_off))
        else:
            v = w2 >> b_off
        elems.append(v & mask7)
    return mx.stack(elems, axis=-1).reshape(*w_u32.shape[:-1], head_dim)


def _quant_pack_v_rht_mlx(
    v_in: mx.array,
    sign_arr: mx.array,
    head_dim: int,
    v_bits: int,
    work_dtype: mx.Dtype,
) -> tuple[mx.array, mx.array]:
    """Pure-MLX TurboQuant RHT + Beta(D/2) Lloyd-Max quantize & pack for non-Metal backends."""
    v_rot = _signed_fwht_mlx_raw(v_in.astype(mx.float32), sign_arr, head_dim, normalize=True, inverse=False)
    sd_q = mx.sqrt(mx.mean(v_rot * v_rot, axis=-1) + 1e-10).astype(work_dtype)
    inv_sd = 1.0 / mx.maximum(sd_q.astype(mx.float32), 1e-6)
    _, thr_np = _get_rht_lloyd_max_table(head_dim, v_bits)
    thr_arr = mx.array(thr_np, dtype=mx.float32)
    z = v_rot * inv_sd[..., None]
    q_int = mx.sum(z[..., None] > thr_arr, axis=-1).astype(mx.uint32)
    vq = _pack_rht_bits_u32(q_int, v_bits)
    return vq, sd_q


def _unpack_v_rht_mlx(
    vq: mx.array,
    vs: mx.array,
    sign_arr: mx.array,
    head_dim: int,
    v_bits: int,
    out_dtype: mx.Dtype,
) -> mx.array:
    """Pure-MLX TurboQuant Beta(D/2) Lloyd-Max dequantize + inverse RHT for non-Metal backends."""
    cen_np, _ = _get_rht_lloyd_max_table(head_dim, v_bits)
    cen_arr = mx.array(cen_np, dtype=mx.float32)
    q_int = _unpack_rht_bits_u32(vq, v_bits, head_dim)
    v_rot = mx.take(cen_arr, q_int, axis=0) * vs[..., None].astype(mx.float32)
    out = _signed_fwht_mlx_raw(v_rot, sign_arr, head_dim, normalize=True, inverse=True)
    return out.astype(out_dtype) if out_dtype != mx.float32 else out


def _quant_opt_affine(
    x: mx.array,
    bits: int,
    dtype: mx.Dtype,
    iters: int = 4,
    crest_limit: Optional[float] = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """MSE-optimal uniform affine quantizer with closed-form least-squares refinement."""
    x32 = x.astype(mx.float32)
    qmax = float((1 << bits) - 1)
    mid = qmax * 0.5
    m = mx.mean(x32, axis=-1, keepdims=True)
    sd = mx.sqrt(mx.mean((x32 - m) ** 2, axis=-1, keepdims=True) + 1e-10)
    mults = (0.85, 1.0, 1.15, 1.35) if bits == 2 else ((0.72, 0.88, 1.04, 1.24) if bits == 3 else (0.32, 0.40, 0.50))

    best_sc: Optional[mx.array] = None
    best_bi: Optional[mx.array] = None
    best_err: Optional[mx.array] = None
    for mult in mults:
        sc = mult * sd
        bi = m - mid * sc
        q = mx.clip(mx.round((x32 - bi) / sc), 0.0, qmax)
        xh = q * sc + bi
        err = mx.sum((x32 - xh) ** 2, axis=-1, keepdims=True)
        if best_err is None:
            best_sc, best_bi, best_err = sc, bi, err
        else:
            assert best_sc is not None and best_bi is not None
            better = err < best_err
            best_sc = mx.where(better, sc, best_sc)
            best_bi = mx.where(better, bi, best_bi)
            best_err = mx.where(better, err, best_err)

    assert best_sc is not None and best_bi is not None and best_err is not None
    mn = mx.min(x32, axis=-1, keepdims=True)
    mxv = mx.max(x32, axis=-1, keepdims=True)
    sc_mm = mx.maximum((mxv - mn) / qmax, 1e-10)
    q_mm = mx.clip(mx.round((x32 - mn) / sc_mm), 0.0, qmax)
    err_mm = mx.sum((x32 - (q_mm * sc_mm + mn)) ** 2, axis=-1, keepdims=True)
    sc = mx.where(err_mm < best_err, sc_mm, best_sc)
    bi = mx.where(err_mm < best_err, mn, best_bi)

    for _ in range(iters):
        sc_safe = mx.where(mx.abs(sc) > 1e-10, sc, mx.array(1e-10, dtype=mx.float32))
        q = mx.clip(mx.round((x32 - bi) / sc_safe), 0.0, qmax)
        qm = mx.mean(q, axis=-1, keepdims=True)
        dq = q - qm
        dx = x32 - m
        var_q = mx.sum(dq * dq, axis=-1, keepdims=True)
        cov_xq = mx.sum(dx * dq, axis=-1, keepdims=True)
        sc = mx.where(var_q > 1e-8, cov_xq / var_q, sc)
        bi = m - sc * qm

    if crest_limit is not None:
        crest = (mxv - mn) / sd
        sc = mx.where(crest > crest_limit, sc_mm, sc)
        bi = mx.where(crest > crest_limit, mn, bi)

    sc_q = sc.astype(dtype)
    bi_q = bi.astype(dtype)
    sc_dt = sc_q.astype(mx.float32)
    bi_dt = bi_q.astype(mx.float32)
    sc_safe = mx.where(mx.abs(sc_dt) > 1e-10, sc_dt, mx.array(1e-10, dtype=mx.float32))
    q_int = mx.clip(mx.round((x32 - bi_dt) / sc_safe), 0.0, qmax).astype(mx.uint32)
    return q_int, sc_q.squeeze(-1), bi_q.squeeze(-1)


def _compute_k_salience(k_blk_t: mx.array, metric: str) -> mx.array:
    """Score Key channels per 64-token block for 4-bit promotion along axis -2 (time)."""
    k_f = k_blk_t.astype(mx.float32)
    if metric == "rms":
        return mx.mean(k_f * k_f, axis=-2)
    mu = mx.mean(k_f, axis=-2, keepdims=True)
    var = mx.mean((k_f - mu) ** 2, axis=-2)
    if metric == "var":
        return var
    if metric == "var_range":
        span = mx.max(k_f, axis=-2) - mx.min(k_f, axis=-2)
        return var + 0.0625 * (span * span)
    raise ValueError(f"Unsupported k_salient_metric={metric!r}; expected 'rms', 'var', or 'var_range'")


def _get_kivi_quant_pack_k_mixed_kernel(
    k_group_size: int,
    head_dim: int,
    top_c: int,
    hi_crest_limit: float = 0.0,
):
    """Compile fused coalesced Metal K-block quantize + pack kernel (2-bit base + optional 4-bit promotion)."""
    hi_crest_val = float(hi_crest_limit) if hi_crest_limit > 0.0 else 0.0
    key = (int(k_group_size), int(head_dim), int(top_c), round(hi_crest_val, 4))
    cached = _KIVI_QUANT_K_CACHE.get(key)
    if cached is not None:
        return cached

    k_sub = 64 // int(k_group_size)
    k_words = (int(k_group_size) * 2) // 32
    source = f"""
        constexpr uint K_GS = {int(k_group_size)}u;
        constexpr uint D = {int(head_dim)}u;
        constexpr uint K_SUB = {k_sub}u;
        constexpr uint K_WORDS = {k_words}u;
        constexpr uint TOP_C = {int(top_c)}u;
        constexpr float HI_CREST_LIM = {hi_crest_val:.6f}f;

        uint k_blk = threadgroup_position_in_grid.x;
        uint d = thread_position_in_threadgroup.x;
        if (d >= D) return;

        uint blk = k_blk / K_SUB;
        int slot = (TOP_C > 0u) ? (int)HiSlot[blk * D + d] : -1;
        bool is_hi = (slot >= 0);
        float qmax = is_hi ? 15.0f : 3.0f;
        float mid = qmax * 0.5f;

        uint base_x = k_blk * K_GS * D + d;
        float x[K_GS];
        float sum_x = 0.0f;
        float mn = INFINITY;
        float mxv = -INFINITY;
        for (uint t = 0u; t < K_GS; ++t) {{
            float v = (float)X[base_x + t * D];
            x[t] = v;
            sum_x += v;
            mn = metal::min(mn, v);
            mxv = metal::max(mxv, v);
        }}
        float m = sum_x * (1.0f / float(K_GS));
        float var_x = 0.0f;
        for (uint t = 0u; t < K_GS; ++t) {{
            float dx = x[t] - m;
            var_x += dx * dx;
        }}
        float sd = metal::sqrt(var_x * (1.0f / float(K_GS)) + 1e-10f);

        float best_sc = 0.0f, best_bi = 0.0f, best_err = INFINITY;
        if (is_hi) {{
            float mults4[3] = {{0.32f, 0.40f, 0.50f}};
            for (int mi = 0; mi < 3; ++mi) {{
                float sc = mults4[mi] * sd;
                float bi = m - mid * sc;
                float err = 0.0f;
                for (uint t = 0u; t < K_GS; ++t) {{
                    float q = metal::rint(metal::clamp((x[t] - bi) / sc, 0.0f, qmax));
                    float e = x[t] - (q * sc + bi);
                    err += e * e;
                }}
                if (err < best_err) {{ best_err = err; best_sc = sc; best_bi = bi; }}
            }}
        }} else {{
            float mults2[4] = {{0.85f, 1.0f, 1.15f, 1.35f}};
            for (int mi = 0; mi < 4; ++mi) {{
                float sc = mults2[mi] * sd;
                float bi = m - mid * sc;
                float err = 0.0f;
                for (uint t = 0u; t < K_GS; ++t) {{
                    float q = metal::rint(metal::clamp((x[t] - bi) / sc, 0.0f, qmax));
                    float e = x[t] - (q * sc + bi);
                    err += e * e;
                }}
                if (err < best_err) {{ best_err = err; best_sc = sc; best_bi = bi; }}
            }}
        }}

        float sc_mm = metal::max((mxv - mn) / qmax, 1e-10f);
        float err_mm = 0.0f;
        for (uint t = 0u; t < K_GS; ++t) {{
            float q = metal::rint(metal::clamp((x[t] - mn) / sc_mm, 0.0f, qmax));
            float e = x[t] - (q * sc_mm + mn);
            err_mm += e * e;
        }}
        float sc = (err_mm < best_err) ? sc_mm : best_sc;
        float bi = (err_mm < best_err) ? mn : best_bi;

        for (int it = 0; it < 4; ++it) {{
            float sc_safe = (metal::abs(sc) > 1e-10f) ? sc : 1e-10f;
            float sum_q = 0.0f;
            for (uint t = 0u; t < K_GS; ++t) {{
                sum_q += metal::rint(metal::clamp((x[t] - bi) / sc_safe, 0.0f, qmax));
            }}
            float qm = sum_q * (1.0f / float(K_GS));
            float var_q = 0.0f, cov_xq = 0.0f;
            for (uint t = 0u; t < K_GS; ++t) {{
                float q = metal::rint(metal::clamp((x[t] - bi) / sc_safe, 0.0f, qmax));
                float dq = q - qm;
                var_q += dq * dq;
                cov_xq += (x[t] - m) * dq;
            }}
            sc = (var_q > 1e-8f) ? (cov_xq / var_q) : sc;
            bi = m - sc * qm;
        }}
        if (HI_CREST_LIM > 0.0f && is_hi && ((mxv - mn) / sd) > HI_CREST_LIM) {{
            sc = sc_mm;
            bi = mn;
        }}

        T sc_q = (T)sc;
        T bi_q = (T)bi;
        float sc_dt = (float)sc_q;
        float bi_dt = (float)bi_q;
        float sc_safe = (metal::abs(sc_dt) > 1e-10f) ? sc_dt : 1e-10f;

        Ks[k_blk * D + d] = sc_q;
        Kb[k_blk * D + d] = bi_q;

        for (uint w = 0u; w < K_WORDS; ++w) {{
            uint pack_lo = 0u;
            uint pack_hi = 0u;
            uint t0 = w * 16u;
            for (uint u = 0u; u < 16u; ++u) {{
                uint qi = (uint)metal::rint(metal::clamp((x[t0 + u] - bi_dt) / sc_safe, 0.0f, qmax));
                pack_lo |= ((qi & 3u) << (u * 2u));
                if (is_hi) {{
                    pack_hi |= (((qi >> 2u) & 3u) << (u * 2u));
                }}
            }}
            Kq[(k_blk * K_WORDS + w) * D + d] = pack_lo;
            if (is_hi) {{
                Khi_q[(k_blk * K_WORDS + w) * TOP_C + (uint)slot] = pack_hi;
            }}
        }}
    """
    kernel = mx.fast.metal_kernel(
        name=f"fermat_kivi_quant_k_kg{k_group_size}_d{head_dim}_tc{top_c}_hc{int(round(hi_crest_val * 100))}",
        input_names=["X", "HiSlot"],
        output_names=["Kq", "Ks", "Kb", "Khi_q"],
        source=source,
        ensure_row_contiguous=True,
    )
    _KIVI_QUANT_K_CACHE[key] = kernel
    return kernel


def _get_kivi_quant_pack_v_kernel(v_group_size: int = 64, v_bits: int = 2):
    """Compile fused SIMDgroup Metal V-block 2-bit / 3-bit quantize + pack kernel (group_size in {32, 64, 128})."""
    v_gs = int(v_group_size)
    v_b = int(v_bits)
    if v_gs not in (32, 64, 128):
        raise ValueError(f"v_group_size must be 32, 64, or 128, got {v_group_size}")
    if v_b not in (2, 3):
        raise ValueError(f"Metal V quantize+pack kernel supports v_bits in (2, 3), got {v_bits}")
    key = (v_gs, v_b)
    cached = _KIVI_QUANT_V_CACHE.get(key)
    if cached is not None:
        return cached

    v_words = (v_gs * v_b) // 32
    n_segs = v_gs // 32
    qmax = 3.0 if v_b == 2 else 7.0
    mid = 1.5 if v_b == 2 else 3.5
    crest_lim = 6.5 if v_b == 2 else 8.5
    mults_str = "{0.85f, 1.0f, 1.15f, 1.35f}" if v_b == 2 else "{0.72f, 0.88f, 1.04f, 1.24f}"

    def _emit_pack_half(q_var: str, out_off: int) -> str:
        if v_b == 2:
            return f"""
            {{
                uint q_u = {q_var};
                uint p_u = q_u << ((lane & 15u) * 2u);
                p_u |= simd_shuffle_xor(p_u, 1u);
                p_u |= simd_shuffle_xor(p_u, 2u);
                p_u |= simd_shuffle_xor(p_u, 4u);
                p_u |= simd_shuffle_xor(p_u, 8u);
                if (lane == 0u) Vq[gid * V_WORDS + {out_off}u] = p_u;
                if (lane == 16u) Vq[gid * V_WORDS + {out_off + 1}u] = p_u;
            }}
            """
        return f"""
        {{
            uint b3 = lane * 3u;
            uint wi = b3 >> 5;
            uint oi = b3 & 31u;
            uint qu = {q_var};
            uint u0 = (wi == 0u) ? (qu << oi) : 0u;
            uint u1 = (wi == 1u) ? (qu << oi) : ((wi == 0u && oi > 29u) ? (qu >> (32u - oi)) : 0u);
            uint u2 = (wi == 2u) ? (qu << oi) : ((wi == 1u && oi > 29u) ? (qu >> (32u - oi)) : 0u);
            for (uint sh = 16u; sh >= 1u; sh >>= 1u) {{
                u0 |= simd_shuffle_xor(u0, sh);
                u1 |= simd_shuffle_xor(u1, sh);
                u2 |= simd_shuffle_xor(u2, sh);
            }}
            if (lane == 0u) {{
                Vq[gid * V_WORDS + {out_off}u] = u0;
                Vq[gid * V_WORDS + {out_off + 1}u] = u1;
                Vq[gid * V_WORDS + {out_off + 2}u] = u2;
            }}
        }}
        """

    w_stride = 2 if v_b == 2 else 3
    pack_blocks = "\n".join(
        f"""
            {{
                uint qi_s = (uint)metal::rint(metal::clamp((xs[{s}] - bi_dt) / sc_safe, 0.0f, QMAX));
                {_emit_pack_half("qi_s", s * w_stride)}
            }}
        """
        for s in range(n_segs)
    )
    source = f"""
        constexpr uint V_GS = {v_gs}u;
        constexpr uint N_SEGS = {n_segs}u;
        constexpr uint V_WORDS = {v_words}u;
        constexpr float INV_N = {1.0 / v_gs:.10f}f;
        constexpr float QMAX = {qmax:.1f}f;
        constexpr float MID = {mid:.1f}f;
        constexpr float CREST_LIM = {crest_lim:.1f}f;

        uint gid = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
        uint n_groups = info[0];
        if (gid >= n_groups) return;
        uint lane = thread_index_in_simdgroup;

        uint base = gid * V_GS;
        float xs[N_SEGS];
        float ds[N_SEGS];
        float sum_x = 0.0f;
        float mn_l = INFINITY;
        float mx_l = -INFINITY;
        for (uint s = 0u; s < N_SEGS; ++s) {{
            float v = (float)X[base + s * 32u + lane];
            xs[s] = v;
            sum_x += v;
            mn_l = metal::min(mn_l, v);
            mx_l = metal::max(mx_l, v);
        }}
        float m = metal::simd_sum(sum_x) * INV_N;
        float sum_d2 = 0.0f;
        for (uint s = 0u; s < N_SEGS; ++s) {{
            float dv = xs[s] - m;
            ds[s] = dv;
            sum_d2 += dv * dv;
        }}
        float var_x = metal::simd_sum(sum_d2) * INV_N;
        float sd = metal::sqrt(var_x + 1e-10f);

        float mults[4] = {mults_str};
        float best_sc = 0.0f, best_bi = 0.0f, best_err = INFINITY;
        for (int mi = 0; mi < 4; ++mi) {{
            float sc = mults[mi] * sd;
            float bi = m - MID * sc;
            float e_sum = 0.0f;
            for (uint s = 0u; s < N_SEGS; ++s) {{
                float q = metal::rint(metal::clamp((xs[s] - bi) / sc, 0.0f, QMAX));
                float e = xs[s] - (q * sc + bi);
                e_sum += e * e;
            }}
            float err = metal::simd_sum(e_sum);
            if (err < best_err) {{
                best_err = err;
                best_sc = sc;
                best_bi = bi;
            }}
        }}

        float mn = metal::simd_min(mn_l);
        float mxv = metal::simd_max(mx_l);
        float sc_mm = metal::max((mxv - mn) / QMAX, 1e-10f);
        float em_sum = 0.0f;
        for (uint s = 0u; s < N_SEGS; ++s) {{
            float qm = metal::rint(metal::clamp((xs[s] - mn) / sc_mm, 0.0f, QMAX));
            float em = xs[s] - (qm * sc_mm + mn);
            em_sum += em * em;
        }}
        float err_mm = metal::simd_sum(em_sum);
        float sc = (err_mm < best_err) ? sc_mm : best_sc;
        float bi = (err_mm < best_err) ? mn : best_bi;

        for (int it = 0; it < 4; ++it) {{
            float sc_safe = (metal::abs(sc) > 1e-10f) ? sc : 1e-10f;
            float qs[N_SEGS];
            float q_sum = 0.0f;
            for (uint s = 0u; s < N_SEGS; ++s) {{
                float q = metal::rint(metal::clamp((xs[s] - bi) / sc_safe, 0.0f, QMAX));
                qs[s] = q;
                q_sum += q;
            }}
            float qm = metal::simd_sum(q_sum) * INV_N;
            float vq_l = 0.0f, cxq_l = 0.0f;
            for (uint s = 0u; s < N_SEGS; ++s) {{
                float dq = qs[s] - qm;
                vq_l += dq * dq;
                cxq_l += ds[s] * dq;
            }}
            float var_q = metal::simd_sum(vq_l);
            float cov_xq = metal::simd_sum(cxq_l);
            sc = (var_q > 1e-8f) ? (cov_xq / var_q) : sc;
            bi = m - sc * qm;
        }}

        if (((mxv - mn) / sd) > CREST_LIM) {{
            sc = sc_mm;
            bi = mn;
        }}

        T sc_q = (T)sc;
        T bi_q = (T)bi;
        float sc_dt = (float)sc_q;
        float bi_dt = (float)bi_q;
        float sc_safe = (metal::abs(sc_dt) > 1e-10f) ? sc_dt : 1e-10f;
        {pack_blocks}
        if (lane == 0u) {{
            Vs[gid] = sc_q;
            Vb[gid] = bi_q;
        }}
    """
    kernel = mx.fast.metal_kernel(
        name=f"fermat_kivi_quant_v_{v_b}b_g{v_gs}",
        input_names=["X", "info"],
        output_names=["Vq", "Vs", "Vb"],
        source=source,
        ensure_row_contiguous=True,
    )
    _KIVI_QUANT_V_CACHE[key] = kernel
    return kernel


def _get_rht_lloyd_max_table(head_dim: int, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact symmetric Beta(D/2) spherical Lloyd-Max centroids & thresholds (TurboQuant, ICLR 2026).

    After an orthogonal Randomized Walsh-Hadamard transform R = diag(s) H_D in R^D,
    rescaled coordinates sqrt(D) * x_i / ||x||_2 follow f_D(z) ~ (1 - z^2 / D)^((D-3)/2).
    """
    key = (int(head_dim), int(bits))
    cached = _RHT_LM_TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    if bits not in (1, 2, 3, 4):
        raise ValueError(f"RHT Lloyd-Max bits must be in (1, 2, 3, 4), got {bits}")
    if bits == 1:
        # Exact analytical 1-bit spherical mean |z|: Beta(D/2) E[|Z|] for unit variance
        # Using numerical integration on exact Beta(D/2) density keeps D=64/128 exact to 1e-7.
        bound = math.sqrt(float(head_dim)) * 0.99999
        xs = np.linspace(0.0, bound, 20001, dtype=np.float64)
        logp = 0.5 * (float(head_dim) - 3.0) * np.log(np.maximum(1.0 - (xs * xs) / float(head_dim), 1e-12))
        logp -= logp.max()
        w = np.exp(logp)
        w /= w.sum()
        c_pos = float((w * xs).sum())
        res = (np.array([-c_pos, c_pos], dtype=np.float32), np.array([0.0], dtype=np.float32))
        _RHT_LM_TABLE_CACHE[key] = res
        return res
    bound = math.sqrt(float(head_dim)) * 0.99999
    xs = np.linspace(-bound, bound, 32001, dtype=np.float64)
    logp = 0.5 * (float(head_dim) - 3.0) * np.log(np.maximum(1.0 - (xs * xs) / float(head_dim), 1e-12))
    logp -= logp.max()
    w = np.exp(logp)
    w /= w.sum()
    k = 1 << bits
    c = np.linspace(-2.2, 2.2, k, dtype=np.float64)
    for _ in range(300):
        t = 0.5 * (c[:-1] + c[1:])
        idx = np.searchsorted(t, xs)
        new_c = np.array(
            [(w[idx == j] * xs[idx == j]).sum() / max(w[idx == j].sum(), 1e-18) for j in range(k)],
            dtype=np.float64,
        )
        # Symmetrize around 0 for exact numerical unbiasedness
        new_c = 0.5 * (new_c - new_c[::-1])
        if np.max(np.abs(new_c - c)) < 1e-10:
            c = new_c
            break
        c = new_c
    t = 0.5 * (c[:-1] + c[1:])
    res = (c.astype(np.float32), t.astype(np.float32))
    _RHT_LM_TABLE_CACHE[key] = res
    return res


def _get_rht_sign_mx(head_dim: int) -> mx.array:
    """Return deterministic cached Rademacher sign diagonal s in {-1, +1}^D for RHT."""
    d = int(head_dim)
    arr = _RHT_SIGN_CACHE.get(d)
    if arr is None:
        rng = np.random.default_rng(202615 + d)
        signs = rng.choice([-1.0, 1.0], size=d).astype(np.float32)
        arr = mx.array(signs, dtype=mx.float32)
        mx.eval(arr)
        _RHT_SIGN_CACHE[d] = arr
    return arr


def _get_kivi_quant_pack_v_rht_kernel(head_dim: int, v_bits: int = 2):
    """Compile fused zero-barrier shuffle-FWHT + Beta(D/2) Lloyd-Max V quantize+pack kernel (no v_biases)."""
    d = int(head_dim)
    v_b = int(v_bits)
    if d not in (64, 128):
        raise ValueError(f"head_dim must be 64 or 128 for RHT V kernel, got {head_dim}")
    if v_b not in (1, 2, 3, 4):
        raise ValueError(f"v_bits must be in (1, 2, 3, 4) for RHT V kernel, got {v_bits}")
    key = (d, v_b)
    cached = _KIVI_QUANT_V_RHT_CACHE.get(key)
    if cached is not None:
        return cached

    _, thr = _get_rht_lloyd_max_table(d, v_b)
    thr_str = ", ".join(f"{float(v):.8f}f" for v in thr)
    d_per_lane = d // 32
    v_words = (d * v_b) // 32
    bpl = d_per_lane * v_b
    bfly = _build_shuffle_butterfly_code(d)

    q_pack_expr = " | ".join(f"((q[{i}] & {(1 << v_b) - 1}u) << {i * v_b}u)" for i in range(d_per_lane))
    if v_b in (1, 2, 4):
        lanes_per_word = 32 // bpl
        sh_lines = "\n            ".join(
            f"u |= metal::simd_shuffle_xor(u, {sh}u);"
            for sh in [1 << s for s in range((lanes_per_word).bit_length() - 1)]
        )
        pack_code = f"""
            uint p_lane = {q_pack_expr};
            uint w_idx = lane / {lanes_per_word}u;
            uint sub = lane % {lanes_per_word}u;
            uint u = p_lane << (sub * {bpl}u);
            {sh_lines}
            if (sub == 0u) {{
                Vq[tok * {v_words}u + w_idx] = u;
            }}
        """
    else:
        lanes_per_grp = 96 // bpl  # 8 for D=128, 16 for D=64
        sh_lines = "\n            ".join(
            f"u0 |= metal::simd_shuffle_xor(u0, {sh}u);\n"
            f"            u1 |= metal::simd_shuffle_xor(u1, {sh}u);\n"
            f"            u2 |= metal::simd_shuffle_xor(u2, {sh}u);"
            for sh in [1 << s for s in range((lanes_per_grp).bit_length() - 1)]
        )
        pack_code = f"""
            uint p_lane = {q_pack_expr};
            uint grp = lane / {lanes_per_grp}u;
            uint sub = lane % {lanes_per_grp}u;
            uint w_base = grp * 3u;
            uint bit0 = sub * {bpl}u;
            uint w_off = bit0 >> 5;
            uint b_off = bit0 & 31u;
            uint u0 = (w_off == 0u) ? (p_lane << b_off) : 0u;
            uint u1 = (w_off == 1u) ? (p_lane << b_off) : ((w_off == 0u && b_off > {32 - bpl}u) ? (p_lane >> (32u - b_off)) : 0u);
            uint u2 = (w_off == 2u) ? (p_lane << b_off) : ((w_off == 1u && b_off > {32 - bpl}u) ? (p_lane >> (32u - b_off)) : 0u);
            {sh_lines}
            if (sub == 0u) {{
                Vq[tok * {v_words}u + w_base + 0u] = u0;
                Vq[tok * {v_words}u + w_base + 1u] = u1;
                Vq[tok * {v_words}u + w_base + 2u] = u2;
            }}
        """

    load_vals = ", ".join(f"(float)xv[{i}] * sv[{i}]" for i in range(d_per_lane))
    source = f"""
        constexpr float SCALE = {1.0 / math.sqrt(float(d)):.10f}f;
        constexpr float INV_D = {1.0 / float(d):.10f}f;
        constexpr uint E = {d_per_lane}u;
        constexpr int NM1 = {(1 << v_b) - 1};
        const float thr[NM1] = {{{thr_str}}};

        uint tok = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
        if (tok >= info[0]) return;
        uint lane = thread_index_in_simdgroup;
        uint base = tok * {d}u + lane * E;

        vec<T, {d_per_lane}> xv = *(device const vec<T, {d_per_lane}> *)(X + base);
        float{d_per_lane} sv = *(device const float{d_per_lane} *)(Sign + lane * E);
        float v[E] = {{{load_vals}}};
        {bfly}
        float sq = 0.0f;
        for (uint i = 0u; i < E; ++i) {{
            v[i] *= SCALE;
            sq += v[i] * v[i];
        }}
        float sd = metal::sqrt(metal::simd_sum(sq) * INV_D + 1e-10f);
        T sd_q = (T)sd;
        float inv_sd = 1.0f / metal::max((float)sd_q, 1e-6f);
        uint q[E];
        for (uint i = 0u; i < E; ++i) {{
            float z = v[i] * inv_sd;
            uint idx = 0u;
            for (int j = 0; j < NM1; ++j) {{
                idx += (z > thr[j]) ? 1u : 0u;
            }}
            q[i] = idx;
        }}
        {pack_code}
        if (lane == 0u) {{
            Vs[tok] = sd_q;
        }}
    """
    kernel = mx.fast.metal_kernel(
        name=f"fermat_kivi_quant_v_rht_d{d}_b{v_b}",
        input_names=["X", "Sign", "info"],
        output_names=["Vq", "Vs"],
        source=source,
        ensure_row_contiguous=True,
    )
    _KIVI_QUANT_V_RHT_CACHE[key] = kernel
    return kernel


def _get_kivi_unpack_v_rht_kernel(head_dim: int, v_bits: int = 2):
    """Compile fused Metal inverse-RHT + Beta(D/2) Lloyd-Max V dequantization kernel."""
    d = int(head_dim)
    v_b = int(v_bits)
    if d not in (64, 128):
        raise ValueError(f"head_dim must be 64 or 128 for RHT V unpack kernel, got {head_dim}")
    if v_b not in (1, 2, 3, 4):
        raise ValueError(f"v_bits must be in (1, 2, 3, 4) for RHT V unpack kernel, got {v_bits}")
    key = (d, v_b)
    cached = _KIVI_UNPACK_V_RHT_CACHE.get(key)
    if cached is not None:
        return cached

    cen, _ = _get_rht_lloyd_max_table(d, v_b)
    cen_str = ", ".join(f"{float(v):.8f}f" for v in cen)
    d_per_lane = d // 32
    v_words = (d * v_b) // 32
    bpl = d_per_lane * v_b
    v_mask = (1 << v_b) - 1
    bfly = _build_shuffle_butterfly_code(d)
    cross_code = (
        f"if (b_off > {32 - bpl}u) {{ vp |= (Vq[tok * {v_words}u + w_off + 1u] << (32u - b_off)); }}"
        if v_b == 3
        else ""
    )
    store_vals = ", ".join(f"(T)(v[{i}] * SCALE * sv[{i}])" for i in range(d_per_lane))
    source = f"""
        constexpr float SCALE = {1.0 / math.sqrt(float(d)):.10f}f;
        constexpr uint E = {d_per_lane}u;
        const float cen[{1 << v_b}] = {{{cen_str}}};

        uint tok = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
        if (tok >= info[0]) return;
        uint lane = thread_index_in_simdgroup;
        float sd = (float)Vs[tok];

        uint bit0 = lane * {bpl}u;
        uint w_off = bit0 >> 5;
        uint b_off = bit0 & 31u;
        uint vp = Vq[tok * {v_words}u + w_off] >> b_off;
        {cross_code}
        float v[E];
        for (uint i = 0u; i < E; ++i) {{
            v[i] = cen[vp & {v_mask}u] * sd;
            vp >>= {v_b}u;
        }}
        {bfly}
        float{d_per_lane} sv = *(device const float{d_per_lane} *)(Sign + lane * E);
        *(device vec<T, {d_per_lane}> *)(Out + tok * {d}u + lane * E) = vec<T, {d_per_lane}>({store_vals});
    """
    kernel = mx.fast.metal_kernel(
        name=f"fermat_kivi_unpack_v_rht_d{d}_b{v_b}",
        input_names=["Vq", "Vs", "Sign", "info"],
        output_names=["Out"],
        source=source,
        ensure_row_contiguous=True,
    )
    _KIVI_UNPACK_V_RHT_CACHE[key] = kernel
    return kernel


def _get_kivi_unpack_k_mixed_kernel(k_group_size: int, head_dim: int, bits: int = 2, top_c: int = 0):
    """Compile fused Metal KIVI 2/4-bit + salient outlier promotion Key dequantization kernel."""
    k_gs = int(k_group_size)
    d = int(head_dim)
    b = int(bits)
    tc = int(top_c)
    if k_gs not in (16, 32, 64) or b not in (2, 4) or (k_gs * b) % 32 != 0:
        raise ValueError(f"Unsupported k_group_size={k_gs}, bits={b} for Metal K unpack kernel")
    if b == 4 and tc != 0:
        raise ValueError("top_c must be 0 when bits == 4")
    if tc < 0 or tc > d or d > 256:
        raise ValueError(f"Unsupported head_dim={d}, top_c={tc} for Metal K unpack kernel")
    key = (k_gs, d, b, tc)
    cached = _KIVI_UNPACK_K_CACHE.get(key)
    if cached is not None:
        return cached

    n_k_sub = 64 // k_gs
    k_words = (k_gs * b) // 32
    k_packs = 32 // b
    k_mask = (1 << b) - 1
    if tc > 0:
        hi_setup = """
        threadgroup int ch_slot[D];
        ch_slot[ch] = -1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint hc = ch; hc < TOP_C; hc += D) {
            ch_slot[(uint)Khi_idx[blk * TOP_C + hc]] = (int)hc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int slot = ch_slot[ch];
        """
        hi_read = "uint hi_pk = (slot >= 0) ? Khi_q[(k_blk * K_WORDS + wi) * TOP_C + (uint)slot] : 0u;"
        hi_merge = "if (slot >= 0) { qval |= ((hi_pk & 3u) << 2u); hi_pk >>= 2u; }"
    else:
        hi_setup = ""
        hi_read = ""
        hi_merge = ""

    source = f"""
        constexpr uint D = {d}u;
        constexpr uint K_GS = {k_gs}u;
        constexpr uint N_SUB = {n_k_sub}u;
        constexpr uint BITS = {b}u;
        constexpr uint K_WORDS = {k_words}u;
        constexpr uint K_PACKS = {k_packs}u;
        constexpr uint K_MASK = {k_mask}u;
        constexpr uint TOP_C = {tc}u;

        uint k_blk = threadgroup_position_in_grid.x;
        uint blk = k_blk / N_SUB;
        uint ch = thread_position_in_threadgroup.x;
        {hi_setup}
        float ksc = (float)Ks[k_blk * D + ch];
        float kbi = (float)Kb[k_blk * D + ch];
        for (uint wi = 0u; wi < K_WORDS; ++wi) {{
            uint pk = Kq[(k_blk * K_WORDS + wi) * D + ch];
            {hi_read}
            for (uint u = 0u; u < K_PACKS; ++u) {{
                uint qval = pk & K_MASK;
                {hi_merge}
                pk >>= BITS;
                Out[(k_blk * K_GS + wi * K_PACKS + u) * D + ch] = (T)(ksc * float(qval) + kbi);
            }}
        }}
    """
    kernel = mx.fast.metal_kernel(
        name=f"fermat_kivi_unpack_k_v15_kg{k_gs}_d{d}_b{b}_tc{tc}",
        input_names=["Kq", "Ks", "Kb", "Khi_q", "Khi_idx"],
        output_names=["Out"],
        source=source,
        ensure_row_contiguous=True,
    )
    _KIVI_UNPACK_K_CACHE[key] = kernel
    return kernel


def _get_kivi_gather_kv_kernel(
    head_dim: int,
    k_group_size: int,
    k_bits: int,
    v_group_size: int,
    v_bits: int,
    top_c: int = 0,
    group_size: int = 64,
):
    """Compile zero-materialization Metal KIVI sparse gather kernel over selected token indices.

    Dequantizes ONLY the ``M_sel`` selected positions (e.g. QSAIndexer's 2,052 positions out of
    16K/32K tokens) directly from KIVI sink + quantized blocks + FP16 residual buffers with zero
    full-cache materialization and zero buffer slicing copies.
    """
    d = int(head_dim)
    gs = int(group_size)
    k_gs = int(k_group_size)
    kb = int(k_bits)
    v_gs = int(v_group_size)
    vb = int(v_bits)
    tc = int(top_c)
    key = (d, gs, k_gs, kb, v_gs, vb, tc)
    cached = _KIVI_GATHER_KV_CACHE.get(key)
    if cached is not None:
        return cached

    n_k_sub = gs // k_gs
    k_words = (k_gs * kb) // 32
    k_packs = 32 // kb
    k_mask = (1 << kb) - 1

    n_v_grps = d // v_gs
    v_words = (v_gs * vb) // 32
    v_packs = 32 // vb
    v_mask = (1 << vb) - 1

    if tc > 0:
        hi_block = """
        threadgroup int ch_slot[D];
        ch_slot[ch] = -1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint hi_base = (bh * cap_blocks + blk) * TOP_C;
        for (uint hc = ch; hc < TOP_C; hc += D) {
            ch_slot[(uint)Khi_idx[hi_base + hc]] = (int)hc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int slot = ch_slot[ch];
        if (slot >= 0) {
            uint hi_pk = Khi_q[(k_blk * K_WORDS + wi) * TOP_C + (uint)slot];
            qval |= (((hi_pk >> bp) & 3u) << 2u);
        }
        """
    else:
        hi_block = ""

    source = f"""
        constexpr uint D = {d}u;
        constexpr uint GS = {gs}u;
        constexpr uint K_GS = {k_gs}u;
        constexpr uint N_SUB = {n_k_sub}u;
        constexpr uint K_BITS = {kb}u;
        constexpr uint K_WORDS = {k_words}u;
        constexpr uint K_PACKS = {k_packs}u;
        constexpr uint K_MASK = {k_mask}u;
        constexpr uint TOP_C = {tc}u;
        constexpr uint V_GS = {v_gs}u;
        constexpr uint N_V_GRPS = {n_v_grps}u;
        constexpr uint V_BITS = {vb}u;
        constexpr uint V_WORDS = {v_words}u;
        constexpr uint V_PACKS = {v_packs}u;
        constexpr uint V_MASK = {v_mask}u;

        uint tg = threadgroup_position_in_grid.x;
        uint ch = thread_position_in_threadgroup.x;
        uint M_sel = Info[0];
        uint H_kv = Info[1];
        uint bh = tg / M_sel;
        uint m = tg - bh * M_sel;
        uint b = bh / H_kv;
        uint sink_len = Info[2];
        uint sink_cap = Info[3];
        uint quant_end = Info[4];
        uint cap_blocks = Info[5];
        uint cap_k = Info[6];
        uint res_cap = Info[7];
        uint off = Info[8];

        int raw_t = Idx[b * M_sel + m];
        uint t = (raw_t < 0) ? 0u : ((uint)raw_t >= off ? (off - 1u) : (uint)raw_t);
        uint out_idx = tg * D + ch;

        if (t < sink_len) {{
            uint s_idx = (bh * sink_cap + t) * D + ch;
            Kout[out_idx] = Ksink[s_idx];
            Vout[out_idx] = Vsink[s_idx];
        }} else if (t < quant_end) {{
            uint qpos = t - sink_len;
            uint blk = qpos / GS;
            uint in_blk = qpos - blk * GS;
            uint k_sub = in_blk / K_GS;
            uint in_k = in_blk - k_sub * K_GS;
            uint k_blk = bh * cap_k + blk * N_SUB + k_sub;
            uint wi = in_k / K_PACKS;
            uint bp = (in_k - wi * K_PACKS) * K_BITS;
            uint qval = (Kq[(k_blk * K_WORDS + wi) * D + ch] >> bp) & K_MASK;
            {hi_block}
            float ksc = (float)Ks[k_blk * D + ch];
            float kbi = (float)Kb[k_blk * D + ch];
            Kout[out_idx] = (T)(ksc * float(qval) + kbi);

            uint v_grp = ch / V_GS;
            uint in_v = ch - v_grp * V_GS;
            uint v_wi = in_v / V_PACKS;
            uint v_bp = (in_v - v_wi * V_PACKS) * V_BITS;
            uint vs_idx = ((bh * cap_blocks + blk) * N_V_GRPS + v_grp) * GS + in_blk;
            uint vq = (Vq[vs_idx * V_WORDS + v_wi] >> v_bp) & V_MASK;
            float vsc = (float)Vs[vs_idx];
            float vbi = (float)Vb[vs_idx];
            Vout[out_idx] = (T)(vsc * float(vq) + vbi);
        }} else {{
            uint rpos = t - quant_end;
            uint r_idx = (bh * res_cap + rpos) * D + ch;
            Kout[out_idx] = Kres[r_idx];
            Vout[out_idx] = Vres[r_idx];
        }}
    """
    kernel = mx.fast.metal_kernel(
        name=f"fermat_kivi_gather_kv_d{d}_g{gs}_kg{k_gs}_kb{kb}_vg{v_gs}_vb{vb}_tc{tc}",
        input_names=[
            "Idx",
            "Ksink",
            "Vsink",
            "Kq",
            "Ks",
            "Kb",
            "Khi_q",
            "Khi_idx",
            "Vq",
            "Vs",
            "Vb",
            "Kres",
            "Vres",
            "Info",
        ],
        output_names=["Kout", "Vout"],
        source=source,
        ensure_row_contiguous=True,
    )
    _KIVI_GATHER_KV_CACHE[key] = kernel
    return kernel


def _get_kivi_decode_stage1_kernel(
    head_dim: int,
    bits: int,
    k_group_size: int = 64,
    top_c: int = 0,
    v_group_size: int = 64,
    v_bits: Optional[int] = None,
    v_rht: bool = False,
    shared_prefix: bool = False,
    partial_tail: bool = False,
):
    """Compile fused quantized KIVI Metal attention kernel over 64-token blocks (L_q == 1)."""
    v_rht_flag = bool(v_rht)
    sp_flag = bool(shared_prefix)
    pt_flag = bool(partial_tail)
    v_gs = int(head_dim if v_rht_flag else v_group_size)
    v_b = int(bits if v_bits is None else v_bits)
    key = (head_dim, bits, k_group_size, top_c, v_gs, v_b, v_rht_flag, sp_flag, pt_flag)
    if key in _KIVI_STAGE1_CACHE:
        return _KIVI_STAGE1_CACHE[key]

    if head_dim not in (64, 128):
        raise ValueError(f"head_dim must be 64 or 128 for Metal KIVI decode, got {head_dim}")
    if bits not in (2, 4):
        raise ValueError(f"bits must be 2 or 4, got {bits}")
    if 64 % k_group_size != 0 or (k_group_size * bits) % 32 != 0:
        raise ValueError(f"Unsupported k_group_size={k_group_size} for bits={bits}")
    allowed_vb = (1, 2, 3, 4) if v_rht_flag else (2, 3, 4)
    if v_gs not in (32, 64, 128) or v_b not in allowed_vb or (v_gs * v_b) % 32 != 0 or head_dim % v_gs != 0:
        raise ValueError(f"Unsupported v_group_size={v_group_size} for v_bits={v_b}, head_dim={head_dim}")

    d_per_lane = head_dim // 32
    fvec = f"float{d_per_lane}"
    n_warps = 4
    v_words = (v_gs * v_b) // 32
    v_mask = (1 << v_b) - 1
    if v_rht_flag:
        v_lanes_grp = 32
        v_vals_lane = d_per_lane
        cen, _ = _get_rht_lloyd_max_table(head_dim, v_b)
        v_cen_decl = f"const float v_cen[{1 << v_b}] = {{" + ", ".join(f"{float(v):.8f}f" for v in cen) + "};"
    elif v_b == 3:
        v_lanes_grp = v_gs // 4
        v_vals_lane = 4
        v_cen_decl = ""
    else:
        v_lanes_grp = v_words
        v_vals_lane = 32 // v_b
        v_cen_decl = ""
    toks_per_step = 32 // v_lanes_grp
    n_v_groups = head_dim // v_gs
    c_dim = head_dim // 32

    k_sub = 64 // k_group_size
    k_words = (k_group_size * bits) // 32
    k_packs = 32 // bits
    k_mask = (1 << bits) - 1
    hi_iters = max(1, (top_c + 31) // 32)

    shfl_steps: list[int] = []
    d_step = 16
    while d_step >= v_lanes_grp:
        shfl_steps.append(d_step)
        d_step //= 2
    shfl_code = "\n            ".join(
        f"for (int u = 0; u < V_VALS; ++u) {{ o_v[g_d][u] += metal::simd_shuffle_down(o_v[g_d][u], {delta}u); }}"
        for delta in shfl_steps
    )
    if v_rht_flag:
        bpl = d_per_lane * v_b
        v_cross_line = (
            f"if (o0 > {32 - bpl}u) {{ vp |= (Vq[(vs_base + t) * V_WORDS + w0_i + 1u] << (32u - o0)); }}"
            if v_b == 3
            else ""
        )
        v_accum_code = f"""
                    uint b0 = w_in_grp * {bpl}u;
                    uint w0_i = b0 >> 5;
                    uint o0 = b0 & 31u;
                    uint vp = Vq[(vs_base + t) * V_WORDS + w0_i] >> o0;
                    {v_cross_line}
                    for (int u = 0; u < V_VALS; ++u) {{
                        o_v[g_d][u] += pv_s * v_cen[vp & V_MASK];
                        vp >>= V_BITS;
                    }}
        """
    elif v_b == 3:
        v_accum_code = """
                    uint b0 = (w_in_grp * 4u) * 3u;
                    uint w0_i = b0 >> 5;
                    uint o0 = b0 & 31u;
                    uint w0 = Vq[(vs_base + t) * V_WORDS + w0_i];
                    uint vp = (o0 <= 20u) ? (w0 >> o0) : ((w0 >> o0) | (Vq[(vs_base + t) * V_WORDS + w0_i + 1u] << (32u - o0)));
                    for (int u = 0; u < 4; ++u) {
                        o_v[g_d][u] += pv_s * float(vp & 7u) + pv_b;
                        vp >>= 3u;
                    }
        """
    else:
        v_accum_code = """
                    uint vp = Vq[(vs_base + t) * V_WORDS + w_in_grp];
                    for (int u = 0; u < V_VALS; ++u) {
                        o_v[g_d][u] += pv_s * float(vp & V_MASK) + pv_b;
                        vp >>= V_BITS;
                    }
        """
    if top_c > 0:
        hi_load_code = f"""
                float qs4_hi[HI_ITERS];
                for (uint hi_it = 0u; hi_it < HI_ITERS; ++hi_it) {{
                    uint hc = hi_it * 32u + lane;
                    if (hc < TOP_C) {{
                        uint ch = (uint)Khi_idx[kv_blk * TOP_C + hc];
                        qs4_hi[hi_it] = 4.0f * sh_qs_o[warp * HEAD_DIM + ch];
                    }} else {{
                        qs4_hi[hi_it] = 0.0f;
                    }}
                }}
        """
        hi_dot_code = f"""
                    uint khi_off = (k_blk * K_WORDS + w) * TOP_C;
                    for (uint hi_it = 0u; hi_it < HI_ITERS; ++hi_it) {{
                        uint hc = hi_it * 32u + lane;
                        if (hc < TOP_C) {{
                            uint phi = Khi_q[khi_off + hc];
                            float qs4 = qs4_hi[hi_it];
                            for (int u = 0; u < K_PACKS; ++u) {{
                                p_dot[u] += qs4 * float(phi & 3u);
                                phi >>= 2u;
                            }}
                        }}
                    }}
        """
    else:
        hi_load_code = ""
        hi_dot_code = ""

    source = f"""
        constexpr uint HEAD_DIM = {head_dim}u;
        constexpr uint N_WARPS = {n_warps}u;
        constexpr uint BITS = {bits}u;
        constexpr uint V_BITS = {v_b}u;
        constexpr uint V_MASK = {v_mask}u;
        constexpr uint V_WORDS = {v_words}u;
        constexpr uint V_LANES_GRP = {v_lanes_grp}u;
        constexpr int V_VALS = {v_vals_lane};
        constexpr uint K_SUB = {k_sub}u;
        constexpr uint K_WORDS = {k_words}u;
        constexpr int K_PACKS = {k_packs};
        constexpr uint K_MASK = {k_mask}u;
        constexpr uint TOP_C = {top_c}u;
        constexpr uint HI_ITERS = {hi_iters}u;
        constexpr uint TOKS_STEP = {toks_per_step}u;
        constexpr uint NV_GRPS = {n_v_groups}u;
        constexpr uint V_GROUP_SIZE = {v_gs}u;
        constexpr uint C_DIM = {c_dim}u;
        constexpr uint D_PER_LANE = {d_per_lane}u;
        {v_cen_decl}

        uint n_blocks = info[0];
        uint cap_blocks = info[1];
        uint gqa_ratio = info[2];
        uint n_splits = info[3];
        uint tail_toks = {f"info[{5 if sp_flag else 4}]" if pt_flag else "64u"};
        float scale_log2 = scale_buf[0];

        uint split_idx = threadgroup_position_in_grid.x;
        uint bh_q = threadgroup_position_in_grid.y;
        uint bh_kv = bh_q / gqa_ratio;

        uint lid = thread_position_in_threadgroup.x;
        uint warp = lid >> 5;
        uint lane = lid & 31u;

        float q_c[{c_dim}];
        for (uint c = 0u; c < C_DIM; ++c) {{
            q_c[c] = float(Qf[bh_q * HEAD_DIM + c * 32u + lane]);
        }}

        uint chunk = (n_blocks + n_splits - 1u) / n_splits;
        uint blk_start = split_idx * chunk;
        uint blk_end = min(blk_start + chunk, n_blocks);

        float m_w = -INFINITY;
        float l_w = 0.0f;
        float o_v[{n_v_groups}][{v_vals_lane}];
        for (uint g_d = 0u; g_d < NV_GRPS; ++g_d) {{
            for (int u = 0; u < V_VALS; ++u) {{
                o_v[g_d][u] = 0.0f;
            }}
        }}

        uint kv_base = {"(bh_kv % info[4])" if sp_flag else "bh_kv"} * cap_blocks;
        uint tok_sub = lane / V_LANES_GRP;
        uint w_in_grp = lane % V_LANES_GRP;

        threadgroup float sh_scores[N_WARPS * 64u];
        threadgroup float4 sh_qs_o_buf[N_WARPS * (HEAD_DIM / 4u)];
        threadgroup float *sh_qs_o = (threadgroup float *)sh_qs_o_buf;

        for (uint blk = blk_start + warp; blk < blk_end; blk += N_WARPS) {{
            uint kv_blk = kv_base + blk;
            uint blk_valid_toks = (blk == (n_blocks - 1u)) ? tail_toks : 64u;

            for (uint ks = 0u; ks < K_SUB; ++ks) {{
                uint k_blk = kv_blk * K_SUB + ks;
                float q_s[{c_dim}];
                float bias_sum = 0.0f;
                uint ks_off = k_blk * HEAD_DIM;
                for (uint c = 0u; c < C_DIM; ++c) {{
                    uint ch = c * 32u + lane;
                    uint idx = ks_off + ch;
                    q_s[c] = q_c[c] * float(Ks[idx]);
                    if (TOP_C > 0u) {{
                        sh_qs_o[warp * HEAD_DIM + ch] = q_s[c];
                    }}
                    bias_sum += q_c[c] * float(Kb[idx]);
                }}
                if (TOP_C > 0u) {{
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }}
                float base_score = metal::simd_sum(bias_sum);
                {hi_load_code}

                for (uint w = 0u; w < K_WORDS; ++w) {{
                    float p_dot[{k_packs}];
                    for (int u = 0; u < K_PACKS; ++u) {{
                        p_dot[u] = 0.0f;
                    }}
                    uint kw_off = (k_blk * K_WORDS + w) * HEAD_DIM;
                    for (uint c = 0u; c < C_DIM; ++c) {{
                        uint pk = Kq[kw_off + c * 32u + lane];
                        float qs = q_s[c];
                        for (int u = 0; u < K_PACKS; ++u) {{
                            p_dot[u] += qs * float(pk & K_MASK);
                            pk >>= BITS;
                        }}
                    }}
                    {hi_dot_code}
                    for (int u = 0; u < K_PACKS; ++u) {{
                        uint tok_in_blk = (ks * K_WORDS + w) * (uint)K_PACKS + (uint)u;
                        float score = (tok_in_blk < blk_valid_toks) ? ((metal::simd_sum(p_dot[u]) + base_score) * scale_log2) : -INFINITY;
                        if (lane == 0u) {{
                            sh_scores[warp * 64u + tok_in_blk] = score;
                        }}
                    }}
                }}
            }}
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            // Warp lanes cooperatively find m_blk across 64 tokens via 2 tokens/lane
            float s0 = sh_scores[warp * 64u + lane];
            float s1 = sh_scores[warp * 64u + 32u + lane];
            float m_blk = metal::simd_max(metal::max(s0, s1));
            float m_new = metal::max(m_w, m_blk);
            float alpha = (l_w > 0.0f) ? metal::fast::exp2(m_w - m_new) : 0.0f;

            float p0 = (lane < blk_valid_toks) ? metal::fast::exp2(s0 - m_new) : 0.0f;
            float p1 = ((32u + lane) < blk_valid_toks) ? metal::fast::exp2(s1 - m_new) : 0.0f;
            sh_scores[warp * 64u + lane] = p0;
            sh_scores[warp * 64u + 32u + lane] = p1;
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            float l_blk = metal::simd_sum(p0 + p1);
            m_w = m_new;
            l_w = l_w * alpha + l_blk;

            for (uint g_d = 0u; g_d < NV_GRPS; ++g_d) {{
                for (int u = 0; u < V_VALS; ++u) {{
                    o_v[g_d][u] *= alpha;
                }}
                uint vs_base = (kv_blk * NV_GRPS + g_d) * 64u;
                for (uint t_base = 0u; t_base < 64u; t_base += TOKS_STEP) {{
                    uint t = t_base + tok_sub;
                    float p = sh_scores[warp * 64u + t];
                    float pv_s = p * float(Vs[vs_base + t]);
                    {"" if v_rht_flag else "float pv_b = p * float(Vb[vs_base + t]);"}
                    {v_accum_code}
                }}
            }}
        }}

        threadgroup float sh_m[N_WARPS];
        threadgroup float sh_l[N_WARPS];

        if (lane == 0u) {{
            sh_m[warp] = m_w;
            sh_l[warp] = l_w;
        }}
        for (uint g_d = 0u; g_d < NV_GRPS; ++g_d) {{
            {shfl_code}
            if (lane < V_LANES_GRP) {{
                uint ch_off = warp * HEAD_DIM + g_d * V_GROUP_SIZE + lane * (uint)V_VALS;
                for (int u = 0; u < V_VALS; ++u) {{
                    sh_qs_o[ch_off + (uint)u] = o_v[g_d][u];
                }}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (warp == 0u) {{
            float m_tot = -INFINITY;
            for (uint w = 0u; w < N_WARPS; ++w) {{
                if (sh_l[w] > 0.0f) {{
                    m_tot = metal::max(m_tot, sh_m[w]);
                }}
            }}
            float l_tot = 0.0f;
            {fvec} acc = {fvec}(0.0f);
            for (uint w = 0u; w < N_WARPS; ++w) {{
                if (sh_l[w] > 0.0f) {{
                    float sc = metal::fast::exp2(sh_m[w] - m_tot);
                    l_tot += sh_l[w] * sc;
                    acc += *(threadgroup const {fvec}*)(sh_qs_o + w * HEAD_DIM + lane * D_PER_LANE) * sc;
                }}
            }}
            uint p_idx = bh_q * n_splits + split_idx;
            if (lane == 0u) {{
                PartM[p_idx] = m_tot;
                PartL[p_idx] = l_tot;
            }}
            *(device {fvec}*)(PartO + p_idx * HEAD_DIM + lane * D_PER_LANE) = acc;
        }}
    """
    kernel = mx.fast.metal_kernel(
        name=f"fermat_kivi_stage1_d{head_dim}_b{bits}_vb{v_b}_kg{k_group_size}_vg{v_gs}_tc{top_c}_rht{int(v_rht_flag)}_sp{int(sp_flag)}_pt{int(pt_flag)}",
        input_names=["Qf", "Kq", "Ks", "Kb", "Khi_q", "Khi_idx", "Vq", "Vs", "Vb", "info", "scale_buf"],
        output_names=["PartO", "PartM", "PartL"],
        source=source,
        ensure_row_contiguous=True,
    )
    _KIVI_STAGE1_CACHE[key] = kernel
    return kernel


def _get_kivi_gqa_decode_stage1_kernel(
    head_dim: int,
    bits: int,
    k_group_size: int = 64,
    top_c: int = 0,
    gqa_ratio: int = 1,
    dtype_tag: str = "fp16",
    v_group_size: int = 64,
    v_bits: Optional[int] = None,
    v_rht: bool = False,
    gqa_pack: Optional[int] = None,
    shared_prefix: bool = False,
    partial_tail: bool = False,
):
    """Compile GQA-packed fused quantized KIVI Metal attention kernel (1 <= G <= 8, D in {64, 128}).

    Launches one 2-warp (64-thread) threadgroup per ``(bh_kv * n_packs, split)``, stepping twice per
    64-token block (16 tokens/warp/step) to halve threadgroup scratchpad footprint and boost
    Apple GPU core occupancy. Supports Split-H (``gqa_pack`` dividing ``gqa_ratio``) and
    bias-free orthogonal RHT Beta(D/2) Lloyd-Max Values (``v_rht=True``, ``v_bits in {1,2,3,4}``).
    """
    v_rht_flag = bool(v_rht)
    sp_flag = bool(shared_prefix)
    pt_flag = bool(partial_tail)
    v_gs = int(head_dim if v_rht_flag else v_group_size)
    v_b = int(bits if v_bits is None else v_bits)
    g_pack = int(gqa_ratio if gqa_pack is None else gqa_pack)
    if not (1 <= gqa_ratio <= 8):
        raise ValueError(f"GQA-packed KIVI Stage-1 supports 1 <= gqa_ratio <= 8, got {gqa_ratio}")
    if g_pack < 1 or g_pack > gqa_ratio or (gqa_ratio % g_pack) != 0:
        raise ValueError(f"gqa_pack ({g_pack}) must divide gqa_ratio ({gqa_ratio})")
    n_packs = gqa_ratio // g_pack

    is_fp16 = dtype_tag == "fp16"
    sh_kind = "fp16" if is_fp16 else ("bf16" if dtype_tag == "bf16" else "fp32")
    is_half_dt = sh_kind in ("fp16", "bf16")
    key = (head_dim, bits, k_group_size, top_c, gqa_ratio, sh_kind, v_gs, v_b, v_rht_flag, g_pack, sp_flag, pt_flag)
    if key in _KIVI_GQA_STAGE1_CACHE:
        return _KIVI_GQA_STAGE1_CACHE[key]

    if head_dim not in (64, 128):
        raise ValueError(f"head_dim must be 64 or 128 for Metal KIVI decode, got {head_dim}")
    if bits not in (2, 4):
        raise ValueError(f"bits must be 2 or 4, got {bits}")
    if 64 % k_group_size != 0 or (k_group_size * bits) % 32 != 0:
        raise ValueError(f"Unsupported k_group_size={k_group_size} for bits={bits}")
    allowed_vb = (1, 2, 3, 4) if v_rht_flag else (2, 3, 4)
    if v_gs not in (32, 64, 128) or v_b not in allowed_vb or (v_gs * v_b) % 32 != 0 or head_dim % v_gs != 0:
        raise ValueError(f"Unsupported v_group_size={v_group_size} for v_bits={v_b}, head_dim={head_dim}")

    n_warps = 2
    sub_steps = 4 // n_warps  # 2 steps x 2 warps x 16 tokens = 64 tokens/block
    tg_threads = n_warps * 32
    d_per_lane = head_dim // 32
    fvec = f"float{d_per_lane}"

    sh_t = "half" if is_fp16 else ("bfloat" if sh_kind == "bf16" else "float")
    sh_vec = f"{sh_t}4"
    sh_vec2 = f"{sh_t}2"
    glob_vec = sh_vec
    glob_vec2 = sh_vec2
    sh_load_conv = ""
    is_half_qs = is_half_dt and bits == 2
    qs_t = "half" if is_half_qs else "float"
    qs_vec = f"{qs_t}4"
    qs_vec2 = f"{qs_t}2"
    qs_conv = f"({qs_t})" if is_half_qs else ""
    qs_conv2 = qs_vec2 if is_half_qs else ""
    p_t = "half" if is_half_dt else "float"
    p_conv = f"({p_t})" if is_half_dt else ""
    p_read = "float(sh_p[warp][g][t])" if is_half_dt else "sh_p[warp][g][t]"
    p_read_gd = "float(sh_p[warp][g][t_gd])" if is_half_dt else "sh_p[warp][g][t_gd]"
    p_lane = "float(sh_p[warp][g][lane])" if is_half_dt else "sh_p[warp][g][lane]"

    k_sub = 64 // k_group_size
    k_words = (k_group_size * bits) // 32
    k_packs = 32 // bits
    k_mask = (1 << bits) - 1
    w_k_count = 16 // k_packs  # 1 for 2-bit, 2 for 4-bit
    use_pre_qs = k_group_size in (32, 64)

    v_words = (v_gs * v_b) // 32
    v_mask = (1 << v_b) - 1
    n_v_groups = head_dim // v_gs
    v_grp_u4 = (16 * v_words) // 4
    v_tot_u4 = n_v_groups * v_grp_u4

    kq_stride = head_dim + 8
    vq_stride = 16 * v_words + 8
    scratch_per_warp = max(w_k_count * kq_stride, n_v_groups * vq_stride, head_dim)
    scratch_per_warp = ((scratch_per_warp + 3) // 4) * 4
    top_c_pad = max(8, ((top_c + 7) // 8) * 8) if top_c > 0 else 8
    qs_hi_slots = 1 if use_pre_qs else k_sub

    if top_c > 0:
        hi_decl = f"""threadgroup uint4 sh_khi_buf[N_WARPS * (TOP_C_PAD / 4u)];
        threadgroup float4 sh_qs_hi_buf[({qs_hi_slots}u * G_HEADS * TOP_C_PAD * sizeof({qs_t}) + 15u) / 16u];
        threadgroup uint *sh_khi = (threadgroup uint *)sh_khi_buf;
        threadgroup {qs_t} *sh_qs_hi = (threadgroup {qs_t} *)sh_qs_hi_buf;"""
        if top_c >= 8 and top_c % 4 == 0:
            khi_load_loop = """
                for (uint hc4 = lane * 4u; hc4 < TOP_C; hc4 += 128u) {
                    *(threadgroup uint4 *)(sh_khi_w + hc4) = *(device const uint4 *)(Khi_q + khi_off + hc4);
                }
                for (uint hc = TOP_C + lane; hc < TOP_C_PAD; hc += 32u) {
                    sh_khi_w[hc] = 0u;
                }
            """
        else:
            khi_load_loop = """
                for (uint hc = lane; hc < TOP_C_PAD; hc += 32u) {
                    sh_khi_w[hc] = (hc < TOP_C) ? Khi_q[khi_off + hc] : 0u;
                }
            """
        if use_pre_qs:
            hi_load_blk = f"""
                if (ss == 0u || K_GROUP_SIZE == 32u) {{
                    uint k_blk_grp_hi = kv_blk * K_SUB + ((K_GROUP_SIZE == 64u) ? 0u : ss);
                    for (uint hc = lid; hc < TOP_C_PAD; hc += {tg_threads}u) {{
                        if (hc < TOP_C) {{
                            uint ch = (uint)Khi_idx[kv_blk * TOP_C + hc];
                            float ks_v = 4.0f * float(Ks[k_blk_grp_hi * HEAD_DIM + ch]);
                            for (uint g = 0u; g < G_HEADS; ++g) {{
                                sh_qs_hi[g * TOP_C_PAD + hc] = {qs_conv}(ks_v * float(sh_q[g * HEAD_DIM + ch]));
                            }}
                        }} else {{
                            for (uint g = 0u; g < G_HEADS; ++g) {{
                                sh_qs_hi[g * TOP_C_PAD + hc] = ({qs_t})0.0f;
                            }}
                        }}
                    }}
                }}
                uint khi_off = (k_blk * K_WORDS + w_start) * TOP_C;
                threadgroup uint *sh_khi_w = sh_khi + warp * TOP_C_PAD;
                {khi_load_loop}
            """
            hi_dot_code = f"""
                for (uint hc4 = 0u; hc4 < (TOP_C_PAD / 8u); ++hc4) {{
                    uint hc = hc4 * 8u + lane_half * 4u;
                    uint4 phi4 = *(threadgroup const uint4 *)(sh_khi_w + hc);
                    uint4 h4 = (phi4 >> uint4(k_shift)) & uint4(3u);
                    float4 h4f = float4(h4);
                    for (uint g = 0u; g < G_HEADS; ++g) {{
                        float4 qshi4 = float4(*(threadgroup const {qs_vec} *)(sh_qs_hi + g * TOP_C_PAD + hc));
                        score[g] += metal::dot(qshi4, h4f);
                    }}
                }}
            """
        else:
            hi_load_blk = f"""
                if (ss == 0u) {{
                    for (uint hc = lid; hc < TOP_C_PAD; hc += {tg_threads}u) {{
                        if (hc < TOP_C) {{
                            uint ch = (uint)Khi_idx[kv_blk * TOP_C + hc];
                            for (uint ks_i = 0u; ks_i < K_SUB; ++ks_i) {{
                                float ks_v = 4.0f * float(Ks[(kv_blk * K_SUB + ks_i) * HEAD_DIM + ch]);
                                for (uint g = 0u; g < G_HEADS; ++g) {{
                                    sh_qs_hi[(ks_i * G_HEADS + g) * TOP_C_PAD + hc] =
                                        {qs_conv}(ks_v * float(sh_q[g * HEAD_DIM + ch]));
                                }}
                            }}
                        }} else {{
                            for (uint ks_i = 0u; ks_i < K_SUB; ++ks_i) {{
                                for (uint g = 0u; g < G_HEADS; ++g) {{
                                    sh_qs_hi[(ks_i * G_HEADS + g) * TOP_C_PAD + hc] = ({qs_t})0.0f;
                                }}
                            }}
                        }}
                    }}
                }}
                uint khi_off = (k_blk * K_WORDS + w_start) * TOP_C;
                threadgroup uint *sh_khi_w = sh_khi + warp * TOP_C_PAD;
                {khi_load_loop}
            """
            hi_dot_code = f"""
                threadgroup const {qs_t} *qs_hi_ptr = sh_qs_hi + ks * G_HEADS * TOP_C_PAD;
                for (uint hc4 = 0u; hc4 < (TOP_C_PAD / 8u); ++hc4) {{
                    uint hc = hc4 * 8u + lane_half * 4u;
                    uint4 phi4 = *(threadgroup const uint4 *)(sh_khi_w + hc);
                    uint4 h4 = (phi4 >> uint4(k_shift)) & uint4(3u);
                    float4 h4f = float4(h4);
                    for (uint g = 0u; g < G_HEADS; ++g) {{
                        float4 qshi4 = float4(*(threadgroup const {qs_vec} *)(qs_hi_ptr + g * TOP_C_PAD + hc));
                        score[g] += metal::dot(qshi4, h4f);
                    }}
                }}
            """
    else:
        hi_decl = ""
        hi_load_blk = ""
        hi_dot_code = ""

    if v_rht_flag:
        cen, _ = _get_rht_lloyd_max_table(head_dim, v_b)
        v_cen_decl = f"const float v_cen[{1 << v_b}] = {{" + ", ".join(f"{float(v):.8f}f" for v in cen) + "};"
    else:
        v_cen_decl = ""

    if head_dim == 128:
        kq_load_code = """
            for (uint wk = 0u; wk < W_K_COUNT; ++wk) {
                uint kw_off = (k_blk * K_WORDS + w_start + wk) * HEAD_DIM;
                *(threadgroup uint4 *)(sh_warp_u + wk * KQ_STRIDE + lane * 4u) =
                    *(device const uint4 *)(Kq + kw_off + lane * 4u);
            }
        """
        if v_rht_flag:
            v_unpack_expr = f"""{fvec}(
                        v_cen[v_raw & V_MASK],
                        v_cen[(v_raw >> V_BITS) & V_MASK],
                        v_cen[(v_raw >> (2u * V_BITS)) & V_MASK],
                        v_cen[(v_raw >> (3u * V_BITS)) & V_MASK]
                    )"""
        else:
            v_unpack_expr = f"""{fvec}(
                        float(v_raw & V_MASK),
                        float((v_raw >> V_BITS) & V_MASK),
                        float((v_raw >> (2u * V_BITS)) & V_MASK),
                        float((v_raw >> (3u * V_BITS)) & V_MASK)
                    )"""
    else:
        kq_load_code = """
            for (uint wk = 0u; wk < W_K_COUNT; ++wk) {
                uint kw_off = (k_blk * K_WORDS + w_start + wk) * HEAD_DIM;
                if (lane < 16u) {
                    *(threadgroup uint4 *)(sh_warp_u + wk * KQ_STRIDE + lane * 4u) =
                        *(device const uint4 *)(Kq + kw_off + lane * 4u);
                }
            }
        """
        if v_rht_flag:
            v_unpack_expr = f"{fvec}(v_cen[v_raw & V_MASK], v_cen[(v_raw >> V_BITS) & V_MASK])"
        else:
            v_unpack_expr = f"{fvec}(float(v_raw & V_MASK), float((v_raw >> V_BITS) & V_MASK))"

    if n_v_groups == 1:
        vq_grp_decode = "uint g_dl = 0u;\n            uint u4_in = u4_i;"
    elif (v_grp_u4 & (v_grp_u4 - 1)) == 0:
        vq_grp_decode = "uint g_dl = u4_i / V_GRP_U4;\n            uint u4_in = u4_i % V_GRP_U4;"
    elif n_v_groups == 2:
        vq_grp_decode = "uint g_dl = (u4_i >= V_GRP_U4) ? 1u : 0u;\n            uint u4_in = u4_i - g_dl * V_GRP_U4;"
    else:
        vq_grp_decode = (
            "uint g_dl = (u4_i < V_GRP_U4) ? 0u : ((u4_i < 2u * V_GRP_U4) ? 1u : "
            "((u4_i < 3u * V_GRP_U4) ? 2u : 3u));\n            uint u4_in = u4_i - g_dl * V_GRP_U4;"
        )

    vq_load_code = f"""
        for (uint u4_i = lane; u4_i < V_TOT_U4; u4_i += 32u) {{
            {vq_grp_decode}
            uint vq_off = ((kv_blk * NV_GRPS + g_dl) * 64u + tok_base) * V_WORDS + u4_in * 4u;
            *(threadgroup uint4 *)(sh_warp_u + g_dl * VQ_STRIDE + u4_in * 4u) =
                *(device const uint4 *)(Vq + vq_off);
        }}
    """

    if v_rht_flag:
        v_bias_code = """
            if (lane < 16u) {
                sh_vs[warp][0][lane] = float(Vs[kv_blk * 64u + tok_base + lane]);
            }
        """
    elif n_v_groups == 1:
        v_bias_code = f"""
            float vb_reg = (lane < 16u) ? float(Vb[kv_blk * 64u + tok_base + lane]) : 0.0f;
            if (lane < 16u) {{
                sh_vs[warp][0][lane] = float(Vs[kv_blk * 64u + tok_base + lane]);
            }}
            for (uint g = 0u; g < G_HEADS; ++g) {{
                float pb = (lane < 16u) ? ({p_lane} * vb_reg) : 0.0f;
                float b_blk = metal::simd_sum(pb);
                b_acc[g] = b_acc[g] * alpha[g] + b_blk;
            }}
        """
    elif n_v_groups == 2:
        v_bias_code = f"""
            uint t_gd = lane & 15u;
            uint vb_idx = (kv_blk * 2u + my_gd) * 64u + tok_base + t_gd;
            sh_vs[warp][my_gd][t_gd] = float(Vs[vb_idx]);
            float vb_reg = float(Vb[vb_idx]);
            for (uint g = 0u; g < G_HEADS; ++g) {{
                float pb = {p_read_gd} * vb_reg;
                pb += metal::simd_shuffle_xor(pb, 1u);
                pb += metal::simd_shuffle_xor(pb, 2u);
                pb += metal::simd_shuffle_xor(pb, 4u);
                pb += metal::simd_shuffle_xor(pb, 8u);
                b_acc[g] = b_acc[g] * alpha[g] + pb;
            }}
        """
    else:
        v_bias_code = f"""
            float b_step[G_HEADS];
            for (uint g = 0u; g < G_HEADS; ++g) {{ b_step[g] = 0.0f; }}
            for (uint ts = 0u; ts < 16u; ts += 8u) {{
                uint t_gd = ts + (lane & 7u);
                uint vb_idx = (kv_blk * 4u + my_gd) * 64u + tok_base + t_gd;
                sh_vs[warp][my_gd][t_gd] = float(Vs[vb_idx]);
                float vb_reg = float(Vb[vb_idx]);
                for (uint g = 0u; g < G_HEADS; ++g) {{
                    float pb = {p_read_gd} * vb_reg;
                    pb += metal::simd_shuffle_xor(pb, 1u);
                    pb += metal::simd_shuffle_xor(pb, 2u);
                    pb += metal::simd_shuffle_xor(pb, 4u);
                    b_step[g] += pb;
                }}
            }}
            for (uint g = 0u; g < G_HEADS; ++g) {{
                b_acc[g] = b_acc[g] * alpha[g] + b_step[g];
            }}
        """

    ov_final_expr = "o_v[g]" if v_rht_flag else "(o_v[g] + b_acc[g])"
    ov_final_expr1 = "o_v[g + 1u]" if v_rht_flag else "(o_v[g + 1u] + b_acc[g + 1u])"
    if g_pack >= 4:
        # sh_q holds 2 * G_HEADS * HEAD_DIM bytes >= 8 * HEAD_DIM bytes == 2 * HEAD_DIM floats
        end_reduce_code = f"""
            threadgroup float *sh_o0 = (threadgroup float *)sh_scratch;
            threadgroup float *sh_o1 = (threadgroup float *)sh_q;
            for (uint g = 0u; g < G_HEADS; g += 2u) {{
                bool has_g1 = (g + 1u) < G_HEADS;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                *(threadgroup {fvec} *)(sh_o0 + warp * HEAD_DIM + lane * D_PER_LANE) = {ov_final_expr};
                if (has_g1) {{
                    *(threadgroup {fvec} *)(sh_o1 + warp * HEAD_DIM + lane * D_PER_LANE) = {ov_final_expr1};
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (warp == 0u || (warp == 1u && has_g1)) {{
                    uint hg = g + warp;
                    threadgroup float *sh_src = (warp == 0u) ? sh_o0 : sh_o1;
                    float m0 = sh_m[0][hg], m1 = sh_m[1][hg];
                    float l0 = sh_l[0][hg], l1 = sh_l[1][hg];
                    float m_tot = -INFINITY;
                    if (l0 > 0.0f) m_tot = metal::max(m_tot, m0);
                    if (l1 > 0.0f) m_tot = metal::max(m_tot, m1);
                    float l_tot = 0.0f;
                    {fvec} acc = {fvec}(0.0f);
                    if (l0 > 0.0f) {{
                        float sc0 = metal::fast::exp2(m0 - m_tot);
                        l_tot += l0 * sc0;
                        acc += *(threadgroup const {fvec} *)(sh_src + 0u * HEAD_DIM + lane * D_PER_LANE) * sc0;
                    }}
                    if (l1 > 0.0f) {{
                        float sc1 = metal::fast::exp2(m1 - m_tot);
                        l_tot += l1 * sc1;
                        acc += *(threadgroup const {fvec} *)(sh_src + 1u * HEAD_DIM + lane * D_PER_LANE) * sc1;
                    }}
                    uint bh_q = bh_kv * GQA_RATIO + pack_idx * G_HEADS + hg;
                    uint p_idx = bh_q * n_splits + split_idx;
                    if (lane == 0u) {{
                        PartM[p_idx] = m_tot;
                        PartL[p_idx] = l_tot;
                    }}
                    *(device {fvec} *)(PartO + p_idx * HEAD_DIM + lane * D_PER_LANE) = acc;
                }}
            }}
        """
    else:
        end_reduce_code = f"""
            threadgroup float *sh_o = (threadgroup float *)sh_scratch;
            for (uint g = 0u; g < G_HEADS; ++g) {{
                threadgroup_barrier(mem_flags::mem_threadgroup);
                *(threadgroup {fvec} *)(sh_o + warp * HEAD_DIM + lane * D_PER_LANE) = {ov_final_expr};
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (warp == 0u) {{
                    float m_tot = -INFINITY;
                    for (uint w = 0u; w < N_WARPS; ++w) {{
                        if (sh_l[w][g] > 0.0f) {{
                            m_tot = metal::max(m_tot, sh_m[w][g]);
                        }}
                    }}
                    float l_tot = 0.0f;
                    {fvec} acc = {fvec}(0.0f);
                    for (uint w = 0u; w < N_WARPS; ++w) {{
                        if (sh_l[w][g] > 0.0f) {{
                            float sc = metal::fast::exp2(sh_m[w][g] - m_tot);
                            l_tot += sh_l[w][g] * sc;
                            acc += *(threadgroup const {fvec} *)(sh_o + w * HEAD_DIM + lane * D_PER_LANE) * sc;
                        }}
                    }}
                    uint bh_q = bh_kv * GQA_RATIO + pack_idx * G_HEADS + g;
                    uint p_idx = bh_q * n_splits + split_idx;
                    if (lane == 0u) {{
                        PartM[p_idx] = m_tot;
                        PartL[p_idx] = l_tot;
                    }}
                    *(device {fvec} *)(PartO + p_idx * HEAD_DIM + lane * D_PER_LANE) = acc;
                }}
            }}
        """

    if use_pre_qs:
        k_sram_decl = f"""
        threadgroup float4 sh_qs_buf[(G_HEADS * HEAD_DIM * sizeof({qs_t}) + 15u) / 16u];
        threadgroup float sh_warp_base[N_WARPS][G_HEADS];
        threadgroup {qs_t} *sh_qs = (threadgroup {qs_t} *)sh_qs_buf;
        """
        k_sram_prep = f"""
                if (ss == 0u || K_GROUP_SIZE == 32u) {{
                    uint k_blk_grp = kv_blk * K_SUB + ((K_GROUP_SIZE == 64u) ? 0u : ss);
                    float my_b[G_HEADS];
                    for (uint g = 0u; g < G_HEADS; ++g) {{ my_b[g] = 0.0f; }}
                    for (uint ch2 = lid * 2u; ch2 < HEAD_DIM; ch2 += {tg_threads * 2}u) {{
                        uint s_idx = k_blk_grp * HEAD_DIM + ch2;
                        float2 ks2 = float2(*(device const {glob_vec2} *)(Ks + s_idx));
                        float2 kb2 = float2(*(device const {glob_vec2} *)(Kb + s_idx));
                        for (uint g = 0u; g < G_HEADS; ++g) {{
                            float2 q2 = float2(*(threadgroup const {sh_vec2} *)(sh_q + g * HEAD_DIM + ch2));
                            *(threadgroup {qs_vec2} *)(sh_qs + g * HEAD_DIM + ch2) = {qs_conv2}(q2 * ks2);
                            my_b[g] += metal::dot(q2, kb2);
                        }}
                    }}
                    for (uint g = 0u; g < G_HEADS; ++g) {{
                        float bs = metal::simd_sum(my_b[g]);
                        if (lane == 0u) {{ sh_warp_base[warp][g] = bs; }}
                    }}
                }}
        """
        k_prep_barrier = """
                if (ss == 0u || K_GROUP_SIZE == 32u) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                } else {
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
        """
        k_dot_code = f"""
                float score[G_HEADS];
                for (uint g = 0u; g < G_HEADS; ++g) {{
                    score[g] = (lane_half == 0u) ? (sh_warp_base[0][g] + sh_warp_base[1][g]) : 0.0f;
                }}
                threadgroup const uint *kq_ptr = sh_warp_u + w_idx * KQ_STRIDE;
                for (uint c4 = 0u; c4 < (HEAD_DIM / 8u); ++c4) {{
                    uint ch = c4 * 8u + lane_half * 4u;
                    uint4 pk4 = *(threadgroup const uint4 *)(kq_ptr + ch);
                    float4 k_u = float4((pk4 >> uint4(k_shift)) & uint4(K_MASK));
                    for (uint g = 0u; g < G_HEADS; ++g) {{
                        float4 qks4 = float4(*(threadgroup const {qs_vec} *)(sh_qs + g * HEAD_DIM + ch));
                        score[g] += metal::dot(qks4, k_u);
                    }}
                }}
        """
        ss_end_barrier = """
                if (ss == SUB_STEPS - 1u || K_GROUP_SIZE == 32u) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                } else {
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
        """
    else:
        qs_conv4 = qs_vec if is_half_dt else ""
        k_sram_decl = f"""
        threadgroup float4 sh_ks_buf[(K_SUB * HEAD_DIM * sizeof({qs_t}) + 15u) / 16u];
        threadgroup float4 sh_kb_buf[(K_SUB * HEAD_DIM * sizeof({qs_t}) + 15u) / 16u];
        threadgroup {qs_t} *sh_ks = (threadgroup {qs_t} *)sh_ks_buf;
        threadgroup {qs_t} *sh_kb = (threadgroup {qs_t} *)sh_kb_buf;
        """
        k_sram_prep = f"""
                if (ss == 0u) {{
                    for (uint idx4 = lid * 4u; idx4 < K_SUB * HEAD_DIM; idx4 += {tg_threads * 4}u) {{
                        uint ks_i = idx4 / HEAD_DIM;
                        uint ch_i = idx4 % HEAD_DIM;
                        uint s_idx = (kv_blk * K_SUB + ks_i) * HEAD_DIM + ch_i;
                        *(threadgroup {qs_vec} *)(sh_ks + idx4) = {qs_conv4}(*(device const {glob_vec} *)(Ks + s_idx));
                        *(threadgroup {qs_vec} *)(sh_kb + idx4) = {qs_conv4}(*(device const {glob_vec} *)(Kb + s_idx));
                    }}
                }}
        """
        k_prep_barrier = """
                if (ss == 0u) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                } else {
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
        """
        k_dot_code = f"""
                float score[G_HEADS];
                for (uint g = 0u; g < G_HEADS; ++g) {{
                    score[g] = 0.0f;
                }}
                threadgroup const uint *kq_ptr = sh_warp_u + w_idx * KQ_STRIDE;
                threadgroup const {qs_t} *ks_ptr = sh_ks + ks * HEAD_DIM;
                threadgroup const {qs_t} *kb_ptr = sh_kb + ks * HEAD_DIM;
                for (uint c4 = 0u; c4 < (HEAD_DIM / 8u); ++c4) {{
                    uint ch = c4 * 8u + lane_half * 4u;
                    uint4 pk4 = *(threadgroup const uint4 *)(kq_ptr + ch);
                    float4 ks4 = float4(*(threadgroup const {qs_vec} *)(ks_ptr + ch));
                    float4 kb4 = float4(*(threadgroup const {qs_vec} *)(kb_ptr + ch));
                    float4 k_deq = float4((pk4 >> uint4(k_shift)) & uint4(K_MASK)) * ks4 + kb4;
                    for (uint g = 0u; g < G_HEADS; ++g) {{
                        float4 q4 = float4(*(threadgroup const {sh_vec} *)(sh_q + g * HEAD_DIM + ch));
                        score[g] += metal::dot(q4, k_deq);
                    }}
                }}
        """
        ss_end_barrier = """
                if (ss == SUB_STEPS - 1u) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                } else {
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
        """

    b_acc_decl = "" if v_rht_flag else "float b_acc[G_HEADS];"
    b_acc_init = "" if v_rht_flag else "b_acc[g] = 0.0f;"

    source = f"""
        constexpr uint HEAD_DIM = {head_dim}u;
        constexpr uint N_WARPS = {n_warps}u;
        constexpr uint SUB_STEPS = {sub_steps}u;
        constexpr uint BITS = {bits}u;
        constexpr uint GQA_RATIO = {gqa_ratio}u;
        constexpr uint N_PACKS = {n_packs}u;
        constexpr uint G_HEADS = {g_pack}u;
        constexpr uint K_GROUP_SIZE = {k_group_size}u;
        constexpr uint K_SUB = {k_sub}u;
        constexpr uint K_WORDS = {k_words}u;
        constexpr uint K_PACKS = {k_packs}u;
        constexpr uint K_MASK = {k_mask}u;
        constexpr uint W_K_COUNT = {w_k_count}u;
        constexpr uint V_BITS = {v_b}u;
        constexpr uint V_WORDS = {v_words}u;
        constexpr uint V_MASK = {v_mask}u;
        constexpr uint NV_GRPS = {n_v_groups}u;
        constexpr uint V_GRP_U4 = {v_grp_u4}u;
        constexpr uint V_TOT_U4 = {v_tot_u4}u;
        constexpr uint D_PER_LANE = {d_per_lane}u;
        constexpr uint TOP_C = {top_c}u;
        constexpr uint TOP_C_PAD = {top_c_pad}u;
        constexpr uint KQ_STRIDE = {kq_stride}u;
        constexpr uint VQ_STRIDE = {vq_stride}u;
        constexpr uint SCRATCH_PER_WARP = {scratch_per_warp}u;
        {v_cen_decl}

        uint n_blocks = info[0];
        uint cap_blocks = info[1];
        uint n_splits = info[3];
        uint tail_toks = {f"info[{5 if sp_flag else 4}]" if pt_flag else "64u"};
        float scale_log2 = scale_buf[0];

        uint split_idx = threadgroup_position_in_grid.x;
        uint gy = threadgroup_position_in_grid.y;
        uint bh_kv = (N_PACKS == 1u) ? gy : (gy / N_PACKS);
        uint pack_idx = (N_PACKS == 1u) ? 0u : (gy - bh_kv * N_PACKS);

        uint lid = thread_position_in_threadgroup.x;
        uint warp = lid >> 5;
        uint lane = lid & 31u;
        uint tok = lane >> 1;
        uint lane_half = lane & 1u;

        uint lanes_per_grp = 32u / NV_GRPS;
        uint my_gd = lane / lanes_per_grp;
        uint c_in_grp = (lane % lanes_per_grp) * D_PER_LANE;
        uint my_bit = c_in_grp * V_BITS;
        uint my_wv = my_bit >> 5;
        uint my_vshift = my_bit & 31u;
        bool v_cross = (V_BITS == 3u) && (my_vshift > (32u - D_PER_LANE * 3u));
        uint v_hi_shift = 32u - my_vshift;
        uint v_base_lane = my_gd * VQ_STRIDE + my_wv;

        threadgroup float4 sh_q_buf[(G_HEADS * HEAD_DIM * sizeof({sh_t}) + 15u) / 16u];
        {k_sram_decl}
        threadgroup uint4 sh_scratch_buf[(N_WARPS * SCRATCH_PER_WARP + 3u) / 4u];
        threadgroup {p_t} sh_p[N_WARPS][G_HEADS][16];
        threadgroup float sh_vs[N_WARPS][NV_GRPS][16];
        threadgroup float sh_m[N_WARPS][G_HEADS];
        threadgroup float sh_l[N_WARPS][G_HEADS];
        threadgroup {sh_t} *sh_q = (threadgroup {sh_t} *)sh_q_buf;
        threadgroup uint *sh_scratch = (threadgroup uint *)sh_scratch_buf;
        threadgroup uint *sh_warp_u = sh_scratch + warp * SCRATCH_PER_WARP;
        {hi_decl}

        uint q_base = (bh_kv * GQA_RATIO + pack_idx * G_HEADS) * HEAD_DIM;
        for (uint idx4 = lid * 4u; idx4 < G_HEADS * HEAD_DIM; idx4 += {tg_threads * 4}u) {{
            *(threadgroup {sh_vec} *)(sh_q + idx4) = {sh_load_conv}(*(device const {glob_vec} *)(Qf + q_base + idx4));
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint chunk = (n_blocks + n_splits - 1u) / n_splits;
        uint blk_start = split_idx * chunk;
        uint blk_end = min(blk_start + chunk, n_blocks);

        float m_w[G_HEADS];
        float l_w[G_HEADS];
        {b_acc_decl}
        {fvec} o_v[G_HEADS];
        for (uint g = 0u; g < G_HEADS; ++g) {{
            m_w[g] = -INFINITY;
            l_w[g] = 0.0f;
            {b_acc_init}
            o_v[g] = {fvec}(0.0f);
        }}

        uint kv_base = {"(bh_kv % info[4])" if sp_flag else "bh_kv"} * cap_blocks;
        uint w_idx = (W_K_COUNT == 1u) ? 0u : (tok >> 3);
        uint k_shift = (W_K_COUNT == 1u) ? (tok * 2u) : ((tok & 7u) * 4u);

        for (uint blk = blk_start; blk < blk_end; ++blk) {{
            uint kv_blk = kv_base + blk;
            uint blk_valid_toks = (blk == (n_blocks - 1u)) ? tail_toks : 64u;
            for (uint ss = 0u; ss < SUB_STEPS; ++ss) {{
                uint tok_base = (ss * N_WARPS + warp) * 16u;
                uint ks = tok_base / K_GROUP_SIZE;
                uint k_blk = kv_blk * K_SUB + ks;
                uint w_start = (tok_base % K_GROUP_SIZE) / K_PACKS;

                {k_sram_prep}
                {kq_load_code}
                {hi_load_blk}
                {k_prep_barrier}

                {k_dot_code}
                {hi_dot_code}

                float alpha[G_HEADS];
                bool tok_valid = ((tok_base + tok) < blk_valid_toks);
                for (uint g = 0u; g < G_HEADS; ++g) {{
                    float sc_raw = (score[g] + metal::simd_shuffle_xor(score[g], 1u)) * scale_log2;
                    float sc_tok = tok_valid ? sc_raw : -INFINITY;
                    float m_blk = metal::simd_max(sc_tok);
                    if (metal::isfinite(m_blk)) {{
                        float m_new = metal::max(m_w[g], m_blk);
                        float al = (l_w[g] > 0.0f) ? metal::fast::exp2(m_w[g] - m_new) : 0.0f;
                        alpha[g] = al;
                        float p = tok_valid ? metal::fast::exp2(sc_tok - m_new) : 0.0f;
                        float l_blk = metal::simd_sum((lane_half == 0u) ? p : 0.0f);
                        m_w[g] = m_new;
                        l_w[g] = l_w[g] * al + l_blk;
                        if (lane_half == 0u) {{
                            sh_p[warp][g][tok] = {p_conv}p;
                        }}
                    }} else {{
                        alpha[g] = 1.0f;
                        if (lane_half == 0u) {{
                            sh_p[warp][g][tok] = {p_conv}0.0f;
                        }}
                    }}
                }}
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

                {v_bias_code}
                {vq_load_code}
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

                for (uint g = 0u; g < G_HEADS; ++g) {{
                    o_v[g] *= alpha[g];
                }}
                uint v_base_u = v_base_lane;
                for (uint t = 0u; t < 16u; ++t, v_base_u += V_WORDS) {{
                    float st = sh_vs[warp][my_gd][t];
                    uint vp = sh_warp_u[v_base_u];
                    uint v_raw = vp >> my_vshift;
                    if (v_cross) {{
                        v_raw |= (sh_warp_u[v_base_u + 1u] << v_hi_shift);
                    }}
                    {fvec} v_deq = {v_unpack_expr} * st;
                    for (uint g = 0u; g < G_HEADS; ++g) {{
                        o_v[g] += {p_read} * v_deq;
                    }}
                }}
                {ss_end_barrier}
            }}
        }}

        if (lane == 0u) {{
            for (uint g = 0u; g < G_HEADS; ++g) {{
                sh_m[warp][g] = m_w[g];
                sh_l[warp][g] = l_w[g];
            }}
        }}
        {end_reduce_code}
    """
    kernel = mx.fast.metal_kernel(
        name=f"fermat_kivi_gqa_stage1_v15_d{head_dim}_b{bits}_vb{v_b}_kg{k_group_size}_vg{v_gs}_tc{top_c}_g{gqa_ratio}_gp{g_pack}_rht{int(v_rht_flag)}_sp{int(sp_flag)}_pt{int(pt_flag)}_{sh_kind}",
        input_names=["Qf", "Kq", "Ks", "Kb", "Khi_q", "Khi_idx", "Vq", "Vs", "Vb", "info", "scale_buf"],
        output_names=["PartO", "PartM", "PartL"],
        source=source,
        ensure_row_contiguous=True,
    )
    _KIVI_GQA_STAGE1_CACHE[key] = kernel
    return kernel


def _get_kivi_reduce_and_residual_kernel(
    head_dim: int,
    has_splits: bool = True,
    has_sinks: bool = False,
    dtype_tag: str = "fp32",
    v_rht: bool = False,
    output_lse: bool = False,
    shared_prefix: bool = False,
):
    """Single-warp barrier-free Split-K reduction with exact FP16/BF16 attention-sink, RHT V inverse, and residual-tail fusion."""
    dt_kind = dtype_tag if dtype_tag in ("fp16", "bf16", "fp32") else "fp32"
    v_rht_flag = bool(v_rht)
    lse_flag = bool(output_lse)
    sp_flag = bool(shared_prefix)
    key = (head_dim, bool(has_splits), bool(has_sinks), dt_kind, v_rht_flag, lse_flag, sp_flag)
    if key in _KIVI_REDUCE_CACHE:
        return _KIVI_REDUCE_CACHE[key]

    d_per_lane = head_dim // 32
    fvec = f"float{d_per_lane}"
    gvec = f"half{d_per_lane}" if dt_kind == "fp16" else (f"bfloat{d_per_lane}" if dt_kind == "bf16" else fvec)
    n_warps = 1

    def _emit_fp_loop(k_buf: str, v_buf: str, len_var: str, cap_var: str) -> str:
        return f"""
        if ({len_var} > 0u) {{
            uint kv_base = bh_kv * {cap_var} * HEAD_DIM + lane_base;
            for (uint t = warp; t < {len_var}; t += N_WARPS) {{
                uint kv_off = kv_base + t * HEAD_DIM;
                {fvec} k_reg = {fvec}(*(device const {gvec} *)({k_buf} + kv_off));
                {fvec} v_reg = {fvec}(*(device const {gvec} *)({v_buf} + kv_off));
                float score = metal::simd_sum(metal::dot(q_reg, k_reg)) * scale_log2;
                float m_new = metal::max(m_w, score);
                float alpha = (l_w > 0.0f) ? metal::fast::exp2(m_w - m_new) : 0.0f;
                float p = metal::fast::exp2(score - m_new);
                m_w = m_new;
                l_w = l_w * alpha + p;
                acc = acc * alpha + p * v_reg;
            }}
        }}
        """

    split_reduce_code = (
        f"""
        for (uint s = warp; s < n_splits; s += N_WARPS) {{
            float lv = PartL[base + s];
            if (lv > 0.0f) {{
                float ms = PartM[base + s];
                float m_new = metal::max(m_w, ms);
                float alpha = (l_w > 0.0f) ? metal::fast::exp2(m_w - m_new) : 0.0f;
                float sc = metal::fast::exp2(ms - m_new);
                m_w = m_new;
                l_w = l_w * alpha + lv * sc;
                uint po_off = (base + s) * HEAD_DIM + lane_base;
                acc = acc * alpha + (*(device const {fvec} *)(PartO + po_off)) * sc;
            }}
        }}
        """
        if has_splits
        else ""
    )
    if v_rht_flag and has_splits:
        bfly = _build_shuffle_butterfly_code(head_dim)
        rht_inv_code = f"""
        {{
            constexpr float SCALE = {1.0 / math.sqrt(float(head_dim)):.10f}f;
            constexpr uint E = {d_per_lane}u;
            float v[E];
            for (uint i = 0u; i < E; ++i) {{
                v[i] = acc[i];
            }}
            {bfly}
            {fvec} sv = *(device const {fvec} *)(Sign + lane_base);
            for (uint i = 0u; i < E; ++i) {{
                acc[i] = v[i] * SCALE * sv[i];
            }}
        }}
        """
    else:
        rht_inv_code = ""
    sink_code = _emit_fp_loop("Ksink", "Vsink", "sink_len", "sink_cap") if has_sinks else ""
    res_code = _emit_fp_loop("Kres", "Vres", "res_len", "res_cap")
    q_load_cond = "(sink_len > 0u || res_len > 0u)" if has_sinks else "(res_len > 0u)"

    if n_warps > 1:
        finalize_code = f"""
        threadgroup float sh_m[N_WARPS];
        threadgroup float sh_l[N_WARPS];
        threadgroup float4 sh_o_buf[N_WARPS * (HEAD_DIM / 4u)];
        threadgroup float *sh_o = (threadgroup float *)sh_o_buf;
        if (lane == 0u) {{
            sh_m[warp] = m_w;
            sh_l[warp] = l_w;
        }}
        *(threadgroup {fvec} *)(sh_o + warp * HEAD_DIM + lane_base) = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {{
            float m_glob = -INFINITY;
            for (uint w = 0u; w < N_WARPS; ++w) {{
                if (sh_l[w] > 0.0f) {{
                    m_glob = metal::max(m_glob, sh_m[w]);
                }}
            }}
            float l_glob = 0.0f;
            {fvec} acc_tot = {fvec}(0.0f);
            for (uint w = 0u; w < N_WARPS; ++w) {{
                if (sh_l[w] > 0.0f) {{
                    float sc = metal::fast::exp2(sh_m[w] - m_glob);
                    l_glob += sh_l[w] * sc;
                    acc_tot += (*(threadgroup const {fvec} *)(sh_o + w * HEAD_DIM + lane_base)) * sc;
                }}
            }}
            float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
            *(device {gvec} *)(Out + bh_q * HEAD_DIM + lane_base) = {gvec}(acc_tot * inv_l);
            {"if (lane == 0u) { Lse[bh_q] = (l_glob > 0.0f) ? (m_glob * 0.6931471805599453f + metal::log(l_glob)) : -INFINITY; }" if lse_flag else ""}
        }}
        """
    else:
        finalize_code = f"""
        float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
        *(device {gvec} *)(Out + bh_q * HEAD_DIM + lane_base) = {gvec}(acc * inv_l);
        {"if (lane == 0u) { Lse[bh_q] = (l_w > 0.0f) ? (m_w * 0.6931471805599453f + metal::log(l_w)) : -INFINITY; }" if lse_flag else ""}
        """

    source = f"""
        constexpr uint HEAD_DIM = {head_dim}u;
        constexpr uint D_PER_LANE = {d_per_lane}u;
        constexpr uint N_WARPS = {n_warps}u;

        uint bh_q = threadgroup_position_in_grid.y;
        uint lid = thread_position_in_threadgroup.x;
        uint warp = lid >> 5;
        uint lane = lid & 31u;
        uint lane_base = lane * D_PER_LANE;

        uint res_len = info[0];
        uint res_cap = info[1];
        uint gqa_ratio = info[2];
        uint n_splits = info[3];
        uint sink_len = info[4];
        uint sink_cap = info[5];
        float scale_log2 = scale_buf[0];

        uint bh_kv = {"(bh_q / gqa_ratio) % info[6]" if sp_flag else "bh_q / gqa_ratio"};
        uint base = bh_q * n_splits;
        float m_w = -INFINITY;
        float l_w = 0.0f;
        {fvec} acc = {fvec}(0.0f);
        {split_reduce_code}
        {rht_inv_code}

        {fvec} q_reg = {fvec}(0.0f);
        if ({q_load_cond}) {{
            q_reg = {fvec}(*(device const {gvec} *)(Qf + bh_q * HEAD_DIM + lane_base));
        }}
        {sink_code}
        {res_code}
        {finalize_code}
    """
    reduce_inputs = ["PartO", "PartM", "PartL", "Qf", "Ksink", "Vsink", "Kres", "Vres", "info", "scale_buf"]
    if v_rht_flag and has_splits:
        reduce_inputs.append("Sign")
    reduce_outputs = ["Out", "Lse"] if lse_flag else ["Out"]
    kernel = mx.fast.metal_kernel(
        name=f"fermat_kivi_reduce_res_v15_d{head_dim}_hs{int(has_splits)}_hk{int(has_sinks)}_rht{int(v_rht_flag)}_lse{int(lse_flag)}_sp{int(sp_flag)}_{dt_kind}",
        input_names=reduce_inputs,
        output_names=reduce_outputs,
        source=source,
        ensure_row_contiguous=True,
    )
    _KIVI_REDUCE_CACHE[key] = kernel
    return kernel


def _get_kivi_flash_prefill_kernel(
    head_dim: int,
    bits: int,
    k_group_size: int = 64,
    top_c: int = 0,
    v_group_size: int = 64,
    v_bits: Optional[int] = None,
    v_rht: bool = False,
    output_lse: bool = False,
    partial_tail: bool = False,
):
    """Compile zero-materialization online-softmax Flash-KIVI Metal kernel for chunked prefill (L_q >= 1)."""
    v_rht_flag = bool(v_rht)
    lse_flag = bool(output_lse)
    pt_flag = bool(partial_tail)
    v_gs = int(head_dim if v_rht_flag else v_group_size)
    v_b = int(bits if v_bits is None else v_bits)
    key = (int(head_dim), int(bits), int(k_group_size), int(top_c), v_gs, v_b, v_rht_flag, lse_flag, pt_flag)
    if key in _KIVI_FLASH_PREFILL_CACHE:
        return _KIVI_FLASH_PREFILL_CACHE[key]

    if head_dim not in (64, 128):
        raise ValueError(f"head_dim must be 64 or 128 for Metal Flash-KIVI prefill, got {head_dim}")
    if bits not in (2, 4):
        raise ValueError(f"bits must be 2 or 4, got {bits}")
    if 64 % k_group_size != 0 or (k_group_size * bits) % 32 != 0:
        raise ValueError(f"Unsupported k_group_size={k_group_size} for bits={bits}")
    allowed_vb = (1, 2, 3, 4) if v_rht_flag else (2, 3, 4)
    if v_gs not in (32, 64, 128) or v_b not in allowed_vb or (v_gs * v_b) % 32 != 0 or head_dim % v_gs != 0:
        raise ValueError(f"Unsupported v_group_size={v_group_size} for v_bits={v_b}, head_dim={head_dim}")

    c_dim = head_dim // 32
    k_sub = 64 // k_group_size
    k_words = (k_group_size * bits) // 32
    k_packs = 32 // bits
    k_mask = (1 << bits) - 1
    w_k_tile = 16 // k_packs

    v_words = (v_gs * v_b) // 32
    v_packs = 32 // v_b
    v_mask = (1 << v_b) - 1
    n_v_groups = head_dim // v_gs
    v_tile_words = 16 * n_v_groups * v_words

    if top_c > 0:
        hi_k_add = """
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint hc = lid; hc < TOP_C; hc += 128u) {
                uint ch = (uint)Khi_idx[kv_blk * TOP_C + hc];
                float ksc4 = 4.0f * float(Ks[k_blk * HEAD_DIM + ch]);
                uint phi = Khi_q[(k_blk * K_WORDS + w_start) * TOP_C + hc];
                for (uint tok_l = 0u; tok_l < 16u; ++tok_l) {
                    sh_k[tok_l * HEAD_DIM + ch] += ksc4 * float(phi & 3u);
                    phi >>= 2u;
                }
            }
        """
    else:
        hi_k_add = ""

    def _emit_flash_fp_loop(k_buf: str, v_buf: str, len_var: str, cap_var: str, base_pos: str) -> str:
        return f"""
        if ({len_var} > 0u && ({base_pos}) <= q_max_pos) {{
            uint fp_kv_off = bh_kv * {cap_var} * HEAD_DIM;
            for (uint r0 = 0u; r0 < {len_var}; r0 += 16u) {{
                uint tile_pos = ({base_pos}) + r0;
                if (tile_pos > q_max_pos) break;
                uint r_cnt = min(16u, {len_var} - r0);
                for (uint idx = lid; idx < r_cnt * HEAD_DIM; idx += 128u) {{
                    uint tok_l = idx / HEAD_DIM;
                    uint d = idx - tok_l * HEAD_DIM;
                    uint g_off = fp_kv_off + (r0 + tok_l) * HEAD_DIM + d;
                    sh_k[idx] = float({k_buf}[g_off]);
                    sh_v[idx] = float({v_buf}[g_off]);
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (q_valid && tile_pos <= q_pos) {{
                    uint valid_j = min(r_cnt, (q_pos - tile_pos) + 1u);
                    float tile_s[16];
                    float m_tile = -INFINITY;
                    for (uint j = 0u; j < valid_j; ++j) {{
                        float d_sum = 0.0f;
                        uint k_row = j * HEAD_DIM + lane;
                        for (uint c = 0u; c < C_DIM; ++c) {{
                            d_sum += q_c[c] * sh_k[k_row + c * 32u];
                        }}
                        float sc = metal::simd_sum(d_sum) * scale_log2;
                        tile_s[j] = sc;
                        m_tile = metal::max(m_tile, sc);
                    }}
                    float m_new = metal::max(m_w, m_tile);
                    float alpha = (l_w > 0.0f) ? metal::fast::exp2(m_w - m_new) : 0.0f;
                    for (uint c = 0u; c < C_DIM; ++c) {{
                        o_v[c] *= alpha;
                    }}
                    float l_tile = 0.0f;
                    for (uint j = 0u; j < valid_j; ++j) {{
                        float p = metal::fast::exp2(tile_s[j] - m_new);
                        l_tile += p;
                        uint v_row = j * HEAD_DIM + lane;
                        for (uint c = 0u; c < C_DIM; ++c) {{
                            o_v[c] += p * sh_v[v_row + c * 32u];
                        }}
                    }}
                    m_w = m_new;
                    l_w = l_w * alpha + l_tile;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}
        """

    sink_fp_loop = _emit_flash_fp_loop("Ksink", "Vsink", "sink_len", "sink_cap", "0u")
    res_fp_loop = _emit_flash_fp_loop("Kres", "Vres", "res_len", "residual_len", "res_base_pos")

    if v_rht_flag:
        cen, _ = _get_rht_lloyd_max_table(head_dim, v_b)
        v_cen_decl = f"const float v_cen[{1 << v_b}] = {{" + ", ".join(f"{float(v):.8f}f" for v in cen) + "};"
        v_bi_load = ""
        v_deq3_expr = "vsc * v_cen[vp & 7u]"
        v_deq_expr = "vsc * v_cen[vp & V_MASK]"
        sink_before_q = ""
        bfly = _build_shuffle_butterfly_code(head_dim)
        rht_inv_and_sink = f"""
        if (blk_limit > 0u) {{
            constexpr float SCALE = {1.0 / math.sqrt(float(head_dim)):.10f}f;
            constexpr uint E = {c_dim}u;
            threadgroup float *warp_v = sh_v + warp * HEAD_DIM;
            for (uint c = 0u; c < C_DIM; ++c) {{
                warp_v[c * 32u + lane] = o_v[c];
            }}
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            float v[E];
            for (uint i = 0u; i < E; ++i) {{
                v[i] = warp_v[lane * E + i];
            }}
            {bfly}
            float{c_dim} sv = *(device const float{c_dim} *)(Sign + lane * E);
            for (uint i = 0u; i < E; ++i) {{
                warp_v[lane * E + i] = v[i] * SCALE * sv[i];
            }}
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            for (uint c = 0u; c < C_DIM; ++c) {{
                o_v[c] = warp_v[c * 32u + lane];
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        {sink_fp_loop}
        """
    else:
        v_cen_decl = ""
        v_bi_load = "float vbi = float(Vb[vs_idx]);"
        v_deq3_expr = "vsc * float(vp & 7u) + vbi"
        v_deq_expr = "vsc * float(vp & V_MASK) + vbi"
        sink_before_q = sink_fp_loop
        rht_inv_and_sink = ""

    source = f"""
        constexpr uint HEAD_DIM = {head_dim}u;
        constexpr uint BITS = {bits}u;
        constexpr uint K_GROUP_SIZE = {k_group_size}u;
        constexpr uint K_SUB = {k_sub}u;
        constexpr uint K_WORDS = {k_words}u;
        constexpr uint K_PACKS = {k_packs}u;
        constexpr uint K_MASK = {k_mask}u;
        constexpr uint W_K_TILE = {w_k_tile}u;
        constexpr uint V_BITS = {v_b}u;
        constexpr uint V_WORDS = {v_words}u;
        constexpr uint V_PACKS = {v_packs}u;
        constexpr uint V_MASK = {v_mask}u;
        constexpr uint NV_GRPS = {n_v_groups}u;
        constexpr uint V_GROUP_SIZE = {v_gs}u;
        constexpr uint V_TILE_WORDS = {v_tile_words}u;
        constexpr uint TOP_C = {top_c}u;
        constexpr uint C_DIM = {c_dim}u;
        {v_cen_decl}

        uint L_q = info[0];
        uint q_offset = info[1];
        uint n_blocks = info[2];
        uint cap_blocks = info[3];
        uint res_len = info[4];
        uint residual_len = info[5];
        uint gqa_ratio = info[6];
        uint sink_len = info[7];
        uint sink_cap = info[8];
        uint tail_toks = {"info[9]" if pt_flag else "64u"};
        float scale_log2 = scale_buf[0];

        uint lid = thread_position_in_threadgroup.x;
        uint warp = lid >> 5;
        uint lane = lid & 31u;

        uint tg_q_base = threadgroup_position_in_grid.y * 4u;
        uint bh_q = threadgroup_position_in_grid.z;
        uint bh_kv = bh_q / gqa_ratio;

        uint q_idx = tg_q_base + warp;
        bool q_valid = (q_idx < L_q);
        uint q_pos = q_offset + q_idx;
        uint q_max_idx = (L_q > tg_q_base) ? min(4u, L_q - tg_q_base) : 1u;
        uint q_max_pos = q_offset + tg_q_base + q_max_idx - 1u;

        float q_c[C_DIM];
        float o_v[C_DIM];
        for (uint c = 0u; c < C_DIM; ++c) {{
            uint ch = c * 32u + lane;
            q_c[c] = q_valid ? float(Q[(bh_q * L_q + q_idx) * HEAD_DIM + ch]) : 0.0f;
            o_v[c] = 0.0f;
        }}
        float m_w = -INFINITY;
        float l_w = 0.0f;

        threadgroup float sh_k[16u * HEAD_DIM];
        threadgroup float sh_v[16u * HEAD_DIM];

        {sink_before_q}

        uint kv_base = bh_kv * cap_blocks;
        uint blk_limit = (q_max_pos >= sink_len) ? min(n_blocks, ((q_max_pos - sink_len) >> 6) + 1u) : 0u;

        for (uint blk = 0u; blk < blk_limit; ++blk) {{
            uint kv_blk = kv_base + blk;
            uint blk_pos = sink_len + blk * 64u;
            uint blk_valid_toks = (blk == (n_blocks - 1u)) ? tail_toks : 64u;
            for (uint t_sub = 0u; t_sub < 4u; ++t_sub) {{
                uint sub_tok0 = t_sub * 16u;
                if (sub_tok0 >= blk_valid_toks) break;
                uint tile_pos = blk_pos + sub_tok0;
                if (tile_pos > q_max_pos) break;

                uint ks = (t_sub * 16u) / K_GROUP_SIZE;
                uint w_start = ((t_sub * 16u) % K_GROUP_SIZE) / K_PACKS;
                uint k_blk = kv_blk * K_SUB + ks;

                if (lid < HEAD_DIM) {{
                    float ksc = float(Ks[k_blk * HEAD_DIM + lid]);
                    float kbi = float(Kb[k_blk * HEAD_DIM + lid]);
                    for (uint wi = 0u; wi < W_K_TILE; ++wi) {{
                        uint pk = Kq[(k_blk * K_WORDS + w_start + wi) * HEAD_DIM + lid];
                        uint tok_b = wi * K_PACKS;
                        for (uint u = 0u; u < K_PACKS; ++u) {{
                            sh_k[(tok_b + u) * HEAD_DIM + lid] = ksc * float(pk & K_MASK) + kbi;
                            pk >>= BITS;
                        }}
                    }}
                }}
                {hi_k_add}

                if (V_BITS == 3u) {{
                    for (uint idx = lid; idx < (16u * HEAD_DIM) / 4u; idx += 128u) {{
                        uint tok_l = idx / (HEAD_DIM / 4u);
                        uint d4 = (idx - tok_l * (HEAD_DIM / 4u)) * 4u;
                        uint g_d = d4 / V_GROUP_SIZE;
                        uint c_in = d4 - g_d * V_GROUP_SIZE;
                        uint b0 = c_in * 3u;
                        uint w_in = b0 >> 5;
                        uint o0 = b0 & 31u;
                        uint t = t_sub * 16u + tok_l;
                        uint vs_idx = (kv_blk * NV_GRPS + g_d) * 64u + t;
                        float vsc = float(Vs[vs_idx]);
                        {v_bi_load}
                        uint vp0 = Vq[vs_idx * V_WORDS + w_in];
                        uint vp = (o0 <= 20u) ? (vp0 >> o0) : ((vp0 >> o0) | (Vq[vs_idx * V_WORDS + w_in + 1u] << (32u - o0)));
                        for (uint u = 0u; u < 4u; ++u) {{
                            sh_v[tok_l * HEAD_DIM + d4 + u] = {v_deq3_expr};
                            vp >>= 3u;
                        }}
                    }}
                }} else {{
                    for (uint v_idx = lid; v_idx < V_TILE_WORDS; v_idx += 128u) {{
                        uint tok_l = v_idx / (NV_GRPS * V_WORDS);
                        uint rem = v_idx - tok_l * (NV_GRPS * V_WORDS);
                        uint g_d = rem / V_WORDS;
                        uint w_in = rem - g_d * V_WORDS;
                        uint t = t_sub * 16u + tok_l;
                        uint vs_idx = (kv_blk * NV_GRPS + g_d) * 64u + t;
                        float vsc = float(Vs[vs_idx]);
                        {v_bi_load}
                        uint vp = Vq[vs_idx * V_WORDS + w_in];
                        uint d_base = g_d * V_GROUP_SIZE + w_in * V_PACKS;
                        for (uint u = 0u; u < V_PACKS; ++u) {{
                            sh_v[tok_l * HEAD_DIM + d_base + u] = {v_deq_expr};
                            vp >>= V_BITS;
                        }}
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (q_valid && tile_pos <= q_pos) {{
                    uint valid_j = min(min(16u, blk_valid_toks - sub_tok0), (q_pos - tile_pos) + 1u);
                    float tile_s[16];
                    float m_tile = -INFINITY;
                    for (uint j = 0u; j < valid_j; ++j) {{
                        float d_sum = 0.0f;
                        uint k_row = j * HEAD_DIM + lane;
                        for (uint c = 0u; c < C_DIM; ++c) {{
                            d_sum += q_c[c] * sh_k[k_row + c * 32u];
                        }}
                        float sc = metal::simd_sum(d_sum) * scale_log2;
                        tile_s[j] = sc;
                        m_tile = metal::max(m_tile, sc);
                    }}
                    float m_new = metal::max(m_w, m_tile);
                    float alpha = (l_w > 0.0f) ? metal::fast::exp2(m_w - m_new) : 0.0f;
                    for (uint c = 0u; c < C_DIM; ++c) {{
                        o_v[c] *= alpha;
                    }}
                    float l_tile = 0.0f;
                    for (uint j = 0u; j < valid_j; ++j) {{
                        float p = metal::fast::exp2(tile_s[j] - m_new);
                        l_tile += p;
                        uint v_row = j * HEAD_DIM + lane;
                        for (uint c = 0u; c < C_DIM; ++c) {{
                            o_v[c] += p * sh_v[v_row + c * 32u];
                        }}
                    }}
                    m_w = m_new;
                    l_w = l_w * alpha + l_tile;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}

        {rht_inv_and_sink}

        uint quant_toks = (n_blocks > 0u) ? ((n_blocks - 1u) * 64u + tail_toks) : 0u;
        uint res_base_pos = sink_len + quant_toks;
        {res_fp_loop}

        if (q_valid) {{
            float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
            for (uint c = 0u; c < C_DIM; ++c) {{
                Out[(bh_q * L_q + q_idx) * HEAD_DIM + c * 32u + lane] = (T)(o_v[c] * inv_l);
            }}
            {"if (lane == 0u) { Lse[bh_q * L_q + q_idx] = (l_w > 0.0f) ? (m_w * 0.6931471805599453f + metal::log(l_w)) : -INFINITY; }" if lse_flag else ""}
        }}
    """
    flash_inputs = ["Q", "Kq", "Ks", "Kb", "Khi_q", "Khi_idx", "Vq", "Vs", "Vb", "Ksink", "Vsink", "Kres", "Vres", "info", "scale_buf"]
    if v_rht_flag:
        flash_inputs.append("Sign")
    flash_outputs = ["Out", "Lse"] if lse_flag else ["Out"]
    kernel = mx.fast.metal_kernel(
        name=f"fermat_kivi_flash_prefill_v14_d{head_dim}_b{bits}_vb{v_b}_kg{k_group_size}_vg{v_gs}_tc{top_c}_rht{int(v_rht_flag)}_lse{int(lse_flag)}_pt{int(pt_flag)}",
        input_names=flash_inputs,
        output_names=flash_outputs,
        source=source,
        ensure_row_contiguous=True,
    )
    _KIVI_FLASH_PREFILL_CACHE[key] = kernel
    return kernel


def _get_kivi_flash_simd_prefill_kernel(
    head_dim: int,
    bits: int,
    k_group_size: int = 64,
    top_c: int = 0,
    v_group_size: int = 64,
    v_bits: Optional[int] = None,
    v_rht: bool = False,
    output_lse: bool = False,
    partial_tail: bool = False,
):
    """Compile hardware simdgroup_half8x8 -> float32 Flash-KIVI kernel for chunked prefill (L_q >= 8)."""
    v_rht_flag = bool(v_rht)
    lse_flag = bool(output_lse)
    pt_flag = bool(partial_tail)
    v_gs = int(head_dim if v_rht_flag else v_group_size)
    v_b = int(bits if v_bits is None else v_bits)
    key = (int(head_dim), int(bits), int(k_group_size), int(top_c), v_gs, v_b, v_rht_flag, lse_flag, pt_flag)
    if key in _KIVI_FLASH_SIMD_PREFILL_CACHE:
        return _KIVI_FLASH_SIMD_PREFILL_CACHE[key]

    if head_dim not in (64, 128):
        raise ValueError(f"head_dim must be 64 or 128 for SIMD Flash-KIVI prefill, got {head_dim}")
    if bits not in (2, 4):
        raise ValueError(f"bits must be 2 or 4, got {bits}")
    if 64 % k_group_size != 0 or (k_group_size * bits) % 32 != 0:
        raise ValueError(f"Unsupported k_group_size={k_group_size} for bits={bits}")
    allowed_vb = (1, 2, 3, 4) if v_rht_flag else (2, 3, 4)
    if v_gs not in (32, 64, 128) or v_b not in allowed_vb or (v_gs * v_b) % 32 != 0 or head_dim % v_gs != 0:
        raise ValueError(f"Unsupported v_group_size={v_group_size} for v_bits={v_b}, head_dim={head_dim}")

    bk = 32
    kb_tiles = bk // 8
    d_tiles = head_dim // 8
    d_pad = head_dim + 4
    s_pad = bk + 4
    cols_per_lane = bk // 4

    k_sub = 64 // k_group_size
    k_words = (k_group_size * bits) // 32
    k_packs = 32 // bits
    k_mask = (1 << bits) - 1
    w_k_tile = 16 // k_packs

    v_words = (v_gs * v_b) // 32
    v_packs = 32 // v_b
    v_mask = (1 << v_b) - 1
    n_v_groups = head_dim // v_gs
    v_half_words = 32 * n_v_groups * v_words

    if top_c > 0:
        hi_k_add = """
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint hc = tid; hc < TOP_C; hc += 128u) {
                        uint ch = (uint)Khi_idx[kv_blk * TOP_C + hc];
                        float ksc4 = 4.0f * float(Ks[k_blk * D + ch]);
                        uint phi = Khi_q[(k_blk * K_WORDS + w_start) * TOP_C + hc];
                        for (uint tok_l = 0u; tok_l < 16u; ++tok_l) {
                            float cur_v = (float)KV_buf[(t_sub * 16u + tok_l) * DPAD + ch];
                            KV_buf[(t_sub * 16u + tok_l) * DPAD + ch] = (half)(cur_v + ksc4 * float(phi & 3u));
                            phi >>= 2u;
                        }
                    }
        """
    else:
        hi_k_add = ""

    header = "#include <metal_simdgroup_matrix>\nusing namespace metal;\n"
    softmax_and_pv = """
            uint r = tid >> 2;
            uint lane4 = tid & 3u;
            uint q_row = q_start + r;
            uint j0 = lane4 * COLS_PER_LANE;
            float l_max = -INFINITY;
            for (uint off = 0u; off < COLS_PER_LANE; ++off) {
                uint j = j0 + off;
                uint k_pos = tile_pos + j;
                bool valid = (q_row < L_q) && (j < valid_len) && (k_pos <= q_offset + q_row);
                float sv = valid ? (S_tile_f[r][j] * scale) : -INFINITY;
                S_tile_f[r][j] = sv;
                l_max = metal::max(l_max, sv);
            }
            part_buf[r][lane4] = l_max;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float m_tilde = metal::max(
                metal::max(part_buf[r][0], part_buf[r][1]),
                metal::max(part_buf[r][2], part_buf[r][3])
            );
            float m_old = row_m[r];
            float m_new = metal::max(m_old, m_tilde);
            float p_reg[COLS_PER_LANE];
            float l_sum = 0.0f;
            for (uint off = 0u; off < COLS_PER_LANE; ++off) {
                uint j = j0 + off;
                float sv = S_tile_f[r][j];
                float p = (sv == -INFINITY || m_new == -INFINITY) ? 0.0f : metal::exp(sv - m_new);
                p_reg[off] = p;
                l_sum += p;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            part_buf[r][lane4] = l_sum;
            threadgroup half *S_tile_h = (threadgroup half *)S_tile_f;
            for (uint off = 0u; off < COLS_PER_LANE; ++off) {
                S_tile_h[r * SPAD + j0 + off] = (half)p_reg[off];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (lane4 == 0u) {
                float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : metal::exp(m_old - m_new);
                float total_sum = part_buf[r][0] + part_buf[r][1] + part_buf[r][2] + part_buf[r][3];
                row_m[r] = m_new;
                row_l[r] = alpha * row_l[r] + total_sum;
                diag_alpha[r][r & 7u] = alpha;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 a_diag;
            simdgroup_load(a_diag, &diag_alpha[sg * 8u][0], 8);
            simdgroup_half8x8 p_mat[KB_TILES];
            for (uint kb = 0u; kb < KB_TILES; ++kb) {
                simdgroup_load(p_mat[kb], &S_tile_h[sg * 8u * SPAD + kb * 8u], SPAD);
            }
            for (uint d8 = 0u; d8 < D_TILES; ++d8) {
                simdgroup_multiply(o_mat[d8], a_diag, o_mat[d8]);
                for (uint kb = 0u; kb < KB_TILES; ++kb) {
                    simdgroup_half8x8 v_sub;
                    simdgroup_load(v_sub, &KV_buf[kb * 8u * DPAD + d8 * 8u], DPAD);
                    simdgroup_multiply_accumulate(o_mat[d8], p_mat[kb], v_sub, o_mat[d8]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
    """

    def _emit_simd_fp_loop(k_buf: str, v_buf: str, len_var: str, cap_var: str, base_pos: str) -> str:
        return f"""
        if ({len_var} > 0u && ({base_pos}) <= q_max_pos) {{
            uint fp_kv_off = bh_kv * {cap_var} * D;
            for (uint r0 = 0u; r0 < {len_var}; r0 += BK) {{
                uint tile_pos = ({base_pos}) + r0;
                if (tile_pos > q_max_pos) break;
                uint valid_len = min(BK, {len_var} - r0);
                for (uint idx = tid; idx < (BK * D) / 4u; idx += 128u) {{
                    uint elem = idx * 4u;
                    uint k = elem / D;
                    uint d = elem - k * D;
                    if (k < valid_len) {{
                        uint base = fp_kv_off + (r0 + k) * D + d;
                        KV_buf[k * DPAD + d + 0u] = (half)(float){k_buf}[base + 0u];
                        KV_buf[k * DPAD + d + 1u] = (half)(float){k_buf}[base + 1u];
                        KV_buf[k * DPAD + d + 2u] = (half)(float){k_buf}[base + 2u];
                        KV_buf[k * DPAD + d + 3u] = (half)(float){k_buf}[base + 3u];
                    }} else {{
                        KV_buf[k * DPAD + d + 0u] = (half)0.0f;
                        KV_buf[k * DPAD + d + 1u] = (half)0.0f;
                        KV_buf[k * DPAD + d + 2u] = (half)0.0f;
                        KV_buf[k * DPAD + d + 3u] = (half)0.0f;
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_float8x8 s_mat[KB_TILES];
                for (uint kb = 0u; kb < KB_TILES; ++kb) {{
                    s_mat[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }}
                for (uint d8 = 0u; d8 < D_TILES; ++d8) {{
                    for (uint kb = 0u; kb < KB_TILES; ++kb) {{
                        simdgroup_half8x8 k_sub;
                        simdgroup_load(k_sub, &KV_buf[kb * 8u * DPAD + d8 * 8u], DPAD, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(s_mat[kb], q_mat[d8], k_sub, s_mat[kb]);
                    }}
                }}
                for (uint kb = 0u; kb < KB_TILES; ++kb) {{
                    simdgroup_store(s_mat[kb], &S_tile_f[sg * 8u][kb * 8u], SPAD);
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint idx = tid; idx < (BK * D) / 4u; idx += 128u) {{
                    uint elem = idx * 4u;
                    uint k = elem / D;
                    uint d = elem - k * D;
                    if (k < valid_len) {{
                        uint base = fp_kv_off + (r0 + k) * D + d;
                        KV_buf[k * DPAD + d + 0u] = (half)(float){v_buf}[base + 0u];
                        KV_buf[k * DPAD + d + 1u] = (half)(float){v_buf}[base + 1u];
                        KV_buf[k * DPAD + d + 2u] = (half)(float){v_buf}[base + 2u];
                        KV_buf[k * DPAD + d + 3u] = (half)(float){v_buf}[base + 3u];
                    }} else {{
                        KV_buf[k * DPAD + d + 0u] = (half)0.0f;
                        KV_buf[k * DPAD + d + 1u] = (half)0.0f;
                        KV_buf[k * DPAD + d + 2u] = (half)0.0f;
                        KV_buf[k * DPAD + d + 3u] = (half)0.0f;
                    }}
                }}
                {softmax_and_pv}
            }}
        }}
        """

    sink_simd_loop = _emit_simd_fp_loop("Ksink", "Vsink", "sink_len", "sink_cap", "0u")
    res_simd_loop = _emit_simd_fp_loop("Kres", "Vres", "res_len", "residual_len", "res_base_pos")

    if v_rht_flag:
        cen, _ = _get_rht_lloyd_max_table(head_dim, v_b)
        v_cen_decl = f"const float v_cen[{1 << v_b}] = {{" + ", ".join(f"{float(v):.8f}f" for v in cen) + "};"
        v_bi_load = ""
        v_deq3_a = "(half)(vsc * v_cen[t0 & 7u])"
        v_deq3_ab = "(half)(vsc * v_cen[(t0 | ((w_b & 1u) << 2)) & 7u])"
        v_deq3_b = "(half)(vsc * v_cen[t1 & 7u])"
        v_deq3_bc = "(half)(vsc * v_cen[(t1 | ((w_c & 3u) << 1)) & 7u])"
        v_deq3_c = "(half)(vsc * v_cen[t2 & 7u])"
        v_deq_else = "(half)(vsc * v_cen[vp & V_MASK])"
        sink_simd_before = ""
        bfly = _build_shuffle_butterfly_code(head_dim)
        d_per_lane = head_dim // 32
        rht_inv_simd = f"""
        if (blk_limit > 0u) {{
            constexpr float SCALE = {1.0 / math.sqrt(float(head_dim)):.10f}f;
            constexpr uint E = {d_per_lane}u;
            uint lane = tid & 31u;
            threadgroup float *O_f = KV_buf_f;
            float{d_per_lane} sv = *(device const float{d_per_lane} *)(Sign + lane * E);
            for (uint sg_pair = 0u; sg_pair < 2u; ++sg_pair) {{
                if ((sg >> 1) == sg_pair) {{
                    for (uint d8 = 0u; d8 < D_TILES; ++d8) {{
                        simdgroup_store(o_mat[d8], &O_f[(sg & 1u) * 8u * D + d8 * 8u], D);
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint row = sg; row < 16u; row += 4u) {{
                    float v[E];
                    uint r_off = row * D + lane * E;
                    for (uint i = 0u; i < E; ++i) {{
                        v[i] = O_f[r_off + i];
                    }}
                    {bfly}
                    for (uint i = 0u; i < E; ++i) {{
                        O_f[r_off + i] = v[i] * SCALE * sv[i];
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if ((sg >> 1) == sg_pair) {{
                    for (uint d8 = 0u; d8 < D_TILES; ++d8) {{
                        simdgroup_load(o_mat[d8], &O_f[(sg & 1u) * 8u * D + d8 * 8u], D);
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}
        {sink_simd_loop}
        """
    else:
        v_cen_decl = ""
        v_bi_load = "float vbi = float(Vb[vs_idx]);"
        v_deq3_a = "(half)(vsc * float(t0 & 7u) + vbi)"
        v_deq3_ab = "(half)(vsc * float((t0 | ((w_b & 1u) << 2)) & 7u) + vbi)"
        v_deq3_b = "(half)(vsc * float(t1 & 7u) + vbi)"
        v_deq3_bc = "(half)(vsc * float((t1 | ((w_c & 3u) << 1)) & 7u) + vbi)"
        v_deq3_c = "(half)(vsc * float(t2 & 7u) + vbi)"
        v_deq_else = "(half)(vsc * float(vp & V_MASK) + vbi)"
        sink_simd_before = sink_simd_loop
        rht_inv_simd = ""

    source = f"""
        constexpr uint BQ = 32u;
        constexpr uint BK = {bk}u;
        constexpr uint D = {head_dim}u;
        constexpr uint DPAD = {d_pad}u;
        constexpr uint SPAD = {s_pad}u;
        constexpr uint D_TILES = {d_tiles}u;
        constexpr uint KB_TILES = {kb_tiles}u;
        constexpr uint COLS_PER_LANE = {cols_per_lane}u;
        constexpr uint BITS = {bits}u;
        constexpr uint K_GROUP_SIZE = {k_group_size}u;
        constexpr uint K_SUB = {k_sub}u;
        constexpr uint K_WORDS = {k_words}u;
        constexpr uint K_PACKS = {k_packs}u;
        constexpr uint K_MASK = {k_mask}u;
        constexpr uint W_K_TILE = {w_k_tile}u;
        constexpr uint V_BITS = {v_b}u;
        constexpr uint V_WORDS = {v_words}u;
        constexpr uint V_PACKS = {v_packs}u;
        constexpr uint V_MASK = {v_mask}u;
        constexpr uint NV_GRPS = {n_v_groups}u;
        constexpr uint V_GROUP_SIZE = {v_gs}u;
        constexpr uint V_HALF_WORDS = {v_half_words}u;
        constexpr uint TOP_C = {top_c}u;
        {v_cen_decl}

        uint L_q = info[0];
        uint q_offset = info[1];
        uint n_blocks = info[2];
        uint cap_blocks = info[3];
        uint res_len = info[4];
        uint residual_len = info[5];
        uint gqa_ratio = info[6];
        uint sink_len = info[7];
        uint sink_cap = info[8];
        uint tail_toks = {"info[9]" if pt_flag else "64u"};
        float scale = scale_buf[0];

        uint tid = thread_index_in_threadgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint q_start = threadgroup_position_in_grid.y * BQ;
        uint bh_q = threadgroup_position_in_grid.z;
        uint bh_kv = bh_q / gqa_ratio;

        threadgroup float KV_buf_f[(BQ * DPAD + 1u) / 2u];
        threadgroup half *KV_buf = (threadgroup half *)KV_buf_f;
        threadgroup float S_tile_f[BQ][SPAD];
        threadgroup float row_m[BQ];
        threadgroup float row_l[BQ];
        threadgroup float part_buf[BQ][4];
        threadgroup float diag_alpha[BQ][8];

        for (uint idx = tid; idx < BQ * D; idx += 128u) {{
            uint r = idx / D;
            uint d = idx - r * D;
            uint q_row = q_start + r;
            KV_buf[r * DPAD + d] = (q_row < L_q) ? (half)(float)Q[(bh_q * L_q + q_row) * D + d] : (half)0.0f;
        }}
        if (tid < BQ) {{
            row_m[tid] = -INFINITY;
            row_l[tid] = 0.0f;
        }}
        for (uint idx = tid; idx < BQ * 8u; idx += 128u) {{
            diag_alpha[idx >> 3][idx & 7u] = 0.0f;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 q_mat[D_TILES];
        simdgroup_float8x8 o_mat[D_TILES];
        for (uint d8 = 0u; d8 < D_TILES; ++d8) {{
            simdgroup_load(q_mat[d8], &KV_buf[sg * 8u * DPAD + d8 * 8u], DPAD);
            o_mat[d8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint q_max_idx = (L_q > q_start) ? min(BQ, L_q - q_start) : 1u;
        uint q_max_pos = q_offset + q_start + q_max_idx - 1u;

        {sink_simd_before}

        uint kv_base = bh_kv * cap_blocks;
        uint blk_limit = (q_max_pos >= sink_len) ? min(n_blocks, ((q_max_pos - sink_len) >> 6) + 1u) : 0u;

        for (uint blk = 0u; blk < blk_limit; ++blk) {{
            uint kv_blk = kv_base + blk;
            uint blk_pos = sink_len + blk * 64u;
            uint blk_valid_toks = (blk == (n_blocks - 1u)) ? tail_toks : 64u;
            for (uint t_half = 0u; t_half < 2u; ++t_half) {{
                uint half_tok0 = t_half * 32u;
                if (half_tok0 >= blk_valid_toks) break;
                uint tile_pos = blk_pos + half_tok0;
                if (tile_pos > q_max_pos) break;
                uint valid_len = min(32u, blk_valid_toks - half_tok0);

                for (uint t_sub = 0u; t_sub < 2u; ++t_sub) {{
                    uint sub_tok0 = t_half * 32u + t_sub * 16u;
                    uint ks = sub_tok0 / K_GROUP_SIZE;
                    uint w_start = (sub_tok0 % K_GROUP_SIZE) / K_PACKS;
                    uint k_blk = kv_blk * K_SUB + ks;
                    if (tid < D) {{
                        float ksc = float(Ks[k_blk * D + tid]);
                        float kbi = float(Kb[k_blk * D + tid]);
                        for (uint wi = 0u; wi < W_K_TILE; ++wi) {{
                            uint pk = Kq[(k_blk * K_WORDS + w_start + wi) * D + tid];
                            uint tok_b = t_sub * 16u + wi * K_PACKS;
                            for (uint u = 0u; u < K_PACKS; ++u) {{
                                KV_buf[(tok_b + u) * DPAD + tid] = (half)(ksc * float(pk & K_MASK) + kbi);
                                pk >>= BITS;
                            }}
                        }}
                    }}
                    {hi_k_add}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_float8x8 s_mat[KB_TILES];
                for (uint kb = 0u; kb < KB_TILES; ++kb) {{
                    s_mat[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }}
                for (uint d8 = 0u; d8 < D_TILES; ++d8) {{
                    for (uint kb = 0u; kb < KB_TILES; ++kb) {{
                        simdgroup_half8x8 k_sub;
                        simdgroup_load(k_sub, &KV_buf[kb * 8u * DPAD + d8 * 8u], DPAD, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(s_mat[kb], q_mat[d8], k_sub, s_mat[kb]);
                    }}
                }}
                for (uint kb = 0u; kb < KB_TILES; ++kb) {{
                    simdgroup_store(s_mat[kb], &S_tile_f[sg * 8u][kb * 8u], SPAD);
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (V_BITS == 3u) {{
                    constexpr uint V3_CHUNKS_PER_TOK = D / 32u;
                    for (uint idx = tid; idx < 32u * V3_CHUNKS_PER_TOK; idx += 128u) {{
                        uint tok_l = idx / V3_CHUNKS_PER_TOK;
                        uint d32 = (idx % V3_CHUNKS_PER_TOK) * 32u;
                        uint g_d = d32 / V_GROUP_SIZE;
                        uint w0 = ((d32 - g_d * V_GROUP_SIZE) >> 5) * 3u;
                        uint t = t_half * 32u + tok_l;
                        uint vs_idx = (kv_blk * NV_GRPS + g_d) * 64u + t;
                        float vsc = float(Vs[vs_idx]);
                        {v_bi_load}
                        uint vp_off = vs_idx * V_WORDS + w0;
                        uint w_a = Vq[vp_off];
                        uint w_b = Vq[vp_off + 1u];
                        uint w_c = Vq[vp_off + 2u];
                        uint buf_off = tok_l * DPAD + d32;

                        uint t0 = w_a;
                        for (uint u = 0u; u < 10u; ++u) {{
                            KV_buf[buf_off + u] = {v_deq3_a};
                            t0 >>= 3u;
                        }}
                        KV_buf[buf_off + 10u] = {v_deq3_ab};

                        uint t1 = w_b >> 1u;
                        for (uint u = 0u; u < 10u; ++u) {{
                            KV_buf[buf_off + 11u + u] = {v_deq3_b};
                            t1 >>= 3u;
                        }}
                        KV_buf[buf_off + 21u] = {v_deq3_bc};

                        uint t2 = w_c >> 2u;
                        for (uint u = 0u; u < 10u; ++u) {{
                            KV_buf[buf_off + 22u + u] = {v_deq3_c};
                            t2 >>= 3u;
                        }}
                    }}
                }} else {{
                    for (uint v_idx = tid; v_idx < V_HALF_WORDS; v_idx += 128u) {{
                        uint tok_l = v_idx / (NV_GRPS * V_WORDS);
                        uint rem = v_idx - tok_l * (NV_GRPS * V_WORDS);
                        uint g_d = rem / V_WORDS;
                        uint w_in = rem - g_d * V_WORDS;
                        uint t = t_half * 32u + tok_l;
                        uint vs_idx = (kv_blk * NV_GRPS + g_d) * 64u + t;
                        float vsc = float(Vs[vs_idx]);
                        {v_bi_load}
                        uint vp = Vq[vs_idx * V_WORDS + w_in];
                        uint d_base = g_d * V_GROUP_SIZE + w_in * V_PACKS;
                        for (uint u = 0u; u < V_PACKS; ++u) {{
                            KV_buf[tok_l * DPAD + d_base + u] = {v_deq_else};
                            vp >>= V_BITS;
                        }}
                    }}
                }}
                {softmax_and_pv}
            }}
        }}

        {rht_inv_simd}

        uint quant_toks = (n_blocks > 0u) ? ((n_blocks - 1u) * 64u + tail_toks) : 0u;
        uint res_base_pos = sink_len + quant_toks;
        {res_simd_loop}

        for (uint d_chunk = 0u; d_chunk < D_TILES; d_chunk += 4u) {{
            uint n_cols = min(4u, D_TILES - d_chunk);
            for (uint dc = 0u; dc < n_cols; ++dc) {{
                simdgroup_store(o_mat[d_chunk + dc], &S_tile_f[sg * 8u][dc * 8u], SPAD);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint chunk_d = n_cols * 8u;
            for (uint idx = tid; idx < BQ * chunk_d; idx += 128u) {{
                uint r = idx / chunk_d;
                uint d_local = idx - r * chunk_d;
                uint q_row = q_start + r;
                if (q_row < L_q) {{
                    float inv_l = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f;
                    O[(bh_q * L_q + q_row) * D + d_chunk * 8u + d_local] = (T)(S_tile_f[r][d_local] * inv_l);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        {"if (tid < BQ && (q_start + tid) < L_q) { Lse[bh_q * L_q + q_start + tid] = (row_l[tid] > 0.0f) ? (row_m[tid] + metal::log(row_l[tid])) : -INFINITY; }" if lse_flag else ""}
    """
    flash_simd_inputs = ["Q", "Kq", "Ks", "Kb", "Khi_q", "Khi_idx", "Vq", "Vs", "Vb", "Ksink", "Vsink", "Kres", "Vres", "info", "scale_buf"]
    if v_rht_flag:
        flash_simd_inputs.append("Sign")
    flash_simd_outputs = ["O", "Lse"] if lse_flag else ["O"]
    kernel = mx.fast.metal_kernel(
        name=f"fermat_kivi_flash_simd_prefill_v15_d{head_dim}_b{bits}_vb{v_b}_kg{k_group_size}_vg{v_gs}_tc{top_c}_rht{int(v_rht_flag)}_lse{int(lse_flag)}_pt{int(pt_flag)}",
        input_names=flash_simd_inputs,
        output_names=flash_simd_outputs,
        header=header,
        source=source,
        ensure_row_contiguous=True,
    )
    _KIVI_FLASH_SIMD_PREFILL_CACHE[key] = kernel
    return kernel


class QuantizedKVCache:
    """KIVI asymmetric KV cache (block-grouped per-channel Key + per-token Value) with FP residual tail.

    Compresses past blocks of 64 tokens into 2-bit or 4-bit MLX uint32 words while keeping
    up to ``residual_len = 64`` recent tokens in full precision so autoregressive steps
    incur zero per-token re-quantization overhead. Keys are partitioned along the sequence
    axis into blocks of ``k_group_size`` tokens (default 64) with per-channel affine scales
    and biases ``(B, H_kv, N_k_blocks, D)``; at 2-bit, salient outlier channels per block
    receive an exact 2-bit residual promotion (4-bit effective, 5.06x net KV compression).
    During decode (``L_q == 1``), a custom Metal FlashDecode-KIVI kernel attends directly
    over compressed uint32 storage without materializing FP16 K/V buffers.
    """

    def __init__(
        self,
        bits: int = 2,
        group_size: int = 64,
        residual_len: int = 64,
        block_step: int = 8,
        k_group_size: int = 64,
        k_outlier_ratio: Optional[float] = None,
        sink_tokens: int = 0,
        k_salient_metric: str = "rms",
        k_hi_crest_limit: Optional[float] = None,
        v_group_size: Optional[int] = None,
        v_bits: Optional[int] = None,
        v_quant_mode: str = "affine",
    ) -> None:
        if bits not in (2, 4):
            raise ValueError(f"QuantizedKVCache bits must be 2 or 4, got {bits}")
        if group_size != 64 or residual_len != 64:
            raise ValueError("QuantizedKVCache requires group_size == 64 and residual_len == 64")
        if block_step < 1:
            raise ValueError("block_step must be >= 1")
        if k_group_size not in (16, 32, 64) or (k_group_size * bits) % 32 != 0:
            raise ValueError(f"k_group_size must be in (16, 32, 64) and compatible with bits={bits}")
        if sink_tokens < 0:
            raise ValueError(f"sink_tokens must be >= 0, got {sink_tokens}")
        if k_salient_metric not in ("rms", "var", "var_range"):
            raise ValueError(f"k_salient_metric must be 'rms', 'var', or 'var_range', got {k_salient_metric}")
        if k_hi_crest_limit is not None and float(k_hi_crest_limit) <= 0.0:
            raise ValueError(f"k_hi_crest_limit must be > 0, got {k_hi_crest_limit}")
        if v_quant_mode not in ("affine", "rht_lm"):
            raise ValueError(f"v_quant_mode must be 'affine' or 'rht_lm', got {v_quant_mode}")

        if v_bits is None:
            v_bits = bits
        v_bits = int(v_bits)
        allowed_v_bits = (1, 2, 3, 4) if v_quant_mode == "rht_lm" else (2, 3, 4)
        if v_bits not in allowed_v_bits:
            raise ValueError(f"v_bits must be in {allowed_v_bits} for v_quant_mode={v_quant_mode!r}, got {v_bits}")

        if v_quant_mode == "rht_lm":
            if v_group_size is not None:
                v_gs = int(v_group_size)
                if v_gs not in (64, 128) or (v_gs * v_bits) % 32 != 0:
                    raise ValueError(
                        f"v_group_size for rht_lm must match head_dim in (64, 128), got {v_group_size}"
                    )
                self._v_group_size_explicit: Optional[int] = v_gs
                v_group_size_resolved = v_gs
            else:
                self._v_group_size_explicit = None
                v_group_size_resolved = 0
        else:
            if v_group_size is None:
                v_group_size_resolved = group_size
            else:
                v_group_size_resolved = int(v_group_size)
            if v_group_size_resolved not in (32, 64, 128) or (v_group_size_resolved * v_bits) % 32 != 0:
                raise ValueError(
                    f"v_group_size must be in (32, 64, 128) and compatible with v_bits={v_bits}, got {v_group_size_resolved}"
                )
            self._v_group_size_explicit = None

        if k_outlier_ratio is None:
            k_outlier_ratio = 0.625 if bits == 2 else 0.0
        if not (0.0 <= float(k_outlier_ratio) <= 1.0):
            raise ValueError(f"k_outlier_ratio must be in [0.0, 1.0], got {k_outlier_ratio}")

        self.bits = int(bits)
        self.v_bits = int(v_bits)
        self.v_quant_mode = str(v_quant_mode)
        self.group_size = int(group_size)
        self.residual_len = int(residual_len)
        self.block_step = int(block_step)
        self.k_group_size = int(k_group_size)
        self.v_group_size = int(v_group_size_resolved)
        self.k_outlier_ratio = float(k_outlier_ratio) if self.bits == 2 else 0.0
        self.sink_tokens = int(sink_tokens)
        self.k_salient_metric = str(k_salient_metric)
        self.k_hi_crest_limit = float(k_hi_crest_limit) if k_hi_crest_limit is not None else None
        self._n_k_sub = self.group_size // self.k_group_size

        self.offset: int = 0
        self.sink_len: int = 0
        self.n_blocks: int = 0
        self.tail_block_len: int = self.group_size
        self.cap_blocks: int = 0
        self.res_len: int = 0

        self._batch: int = 0
        self._n_kv_heads: int = 0
        self._head_dim: int = 0
        self._top_c: int = 0
        self._dtype: Optional[mx.Dtype] = None
        self._idx_dtype: mx.Dtype = mx.uint8

        # Packed quantized block buffers:
        # k_q:      (B, H_kv, cap_k_blocks, k_words, D)      uint32
        # k_scales: (B, H_kv, cap_k_blocks, D)               T
        # k_biases: (B, H_kv, cap_k_blocks, D)               T
        # k_hi_q:   (B, H_kv, cap_k_blocks, k_words, top_c)  uint32 (optional 2-bit outlier promotion)
        # k_hi_idx: (B, H_kv, cap_blocks, top_c)             uint8 or uint16 (uint16 when D > 256)
        # v_q:      (B, H_kv, cap_blocks, n_v_grps, 64, v_words) uint32
        # v_scales: (B, H_kv, cap_blocks, n_v_grps, 64)      T
        # v_biases: (B, H_kv, cap_blocks, n_v_grps, 64)      T
        self.k_q: Optional[mx.array] = None
        self.k_scales: Optional[mx.array] = None
        self.k_biases: Optional[mx.array] = None
        self.k_hi_q: Optional[mx.array] = None
        self.k_hi_idx: Optional[mx.array] = None
        self.v_q: Optional[mx.array] = None
        self.v_scales: Optional[mx.array] = None
        self.v_biases: Optional[mx.array] = None

        # Preallocated unquantized attention-sink buffers: (B, H_kv, sink_tokens, D) T
        self.k_sink: Optional[mx.array] = None
        self.v_sink: Optional[mx.array] = None

        # Preallocated residual tail buffers: (B, H_kv, 64, D) T
        self.k_res: Optional[mx.array] = None
        self.v_res: Optional[mx.array] = None

        # Cached dispatch metadata & flattened view buffers to avoid per-token Metal graph/array allocation
        self._scale_log2_cache: dict[float, mx.array] = {}
        self._s1_info_cache: dict[tuple[int, ...], mx.array] = {}
        self._s2_info_cache: dict[tuple[int, ...], mx.array] = {}
        self._block_flat_cache: Optional[tuple[mx.array, ...]] = None
        self._sink_flat_cache: Optional[tuple[mx.array, mx.array]] = None
        self._res_flat_cache: Optional[tuple[mx.array, mx.array]] = None
        self._decode_fast_plan: Optional[tuple[Any, ...]] = None

    @property
    def words_per_group(self) -> int:
        return (self.group_size * self.bits) // 32

    @property
    def v_words_per_group(self) -> int:
        return (self.v_group_size * self.v_bits) // 32

    @property
    def k_words_per_group(self) -> int:
        return (self.k_group_size * self.bits) // 32

    def arrays(self) -> list[mx.array]:
        """Return active non-None underlying MLX arrays for unified graph evaluation."""
        out = [
            arr
            for arr in (
                self.k_sink,
                self.v_sink,
                self.k_q,
                self.k_scales,
                self.k_biases,
                self.k_hi_q,
                self.k_hi_idx,
                self.v_q,
                self.v_scales,
                self.v_biases,
                self.k_res,
                self.v_res,
            )
            if arr is not None
        ]
        return out

    @property
    def nbytes_used(self) -> int:
        """Exact active compressed KV bytes (attention sinks + quantized blocks + residual tail)."""
        if self._dtype is None or self.offset == 0:
            return 0
        B, H_kv, D = self._batch, self._n_kv_heads, self._head_dim
        tsize = self._dtype.size
        sink_bytes = 2 * B * H_kv * self.sink_len * D * tsize
        blk_bytes = 0
        if self.n_blocks > 0:
            n_v_grps = D // self.v_group_size
            v_words = self.v_words_per_group
            k_words = self.k_words_per_group
            n_k_blks = self.n_blocks * self._n_k_sub
            kq_b = B * H_kv * n_k_blks * k_words * D * 4
            ks_b = 2 * B * H_kv * n_k_blks * D * tsize
            khi_b = 0
            if self._top_c > 0:
                khi_idx_b = (
                    int(self.k_hi_idx[..., : self.n_blocks, :].nbytes)
                    if self.k_hi_idx is not None
                    else (B * H_kv * self.n_blocks * self._top_c * self._idx_dtype.size)
                )
                khi_b = (B * H_kv * n_k_blks * k_words * self._top_c * 4) + khi_idx_b
            vq_b = B * H_kv * self.n_blocks * n_v_grps * self.group_size * v_words * 4
            vs_b = (1 if self.v_quant_mode == "rht_lm" else 2) * B * H_kv * self.n_blocks * n_v_grps * self.group_size * tsize
            blk_bytes = kq_b + ks_b + khi_b + vq_b + vs_b
        res_bytes = 2 * B * H_kv * self.res_len * D * tsize
        return int(sink_bytes + blk_bytes + res_bytes)

    def nbytes(self) -> int:
        """Return exact active compressed KV bytes."""
        return self.nbytes_used

    @property
    def effective_bpw(self) -> float:
        """Exact active bits per cached KV scalar element: ``(nbytes_used * 8) / total_kv_elements``."""
        if self._dtype is None or self.offset == 0:
            return 0.0
        total_kv_elements = 2 * self._batch * self._n_kv_heads * self.offset * self._head_dim
        if total_kv_elements <= 0:
            return 0.0
        return float((self.nbytes_used * 8) / total_kv_elements)

    @property
    def nbytes_allocated(self) -> int:
        """Total allocated backing buffer footprint across block storage and tail buffers."""
        return int(sum(arr.nbytes for arr in self.arrays()))

    def allocated_bytes(self) -> int:
        """Alias for ``nbytes_allocated``."""
        return self.nbytes_allocated

    def _ensure_residual(self, B: int, H_kv: int, D: int, dtype: mx.Dtype) -> None:
        if self.k_res is None:
            if self.v_quant_mode == "rht_lm":
                if D not in (64, 128):
                    raise ValueError(f"v_quant_mode='rht_lm' requires head_dim in (64, 128), got {D}")
                if self._v_group_size_explicit is not None and self._v_group_size_explicit != D:
                    raise ValueError(
                        f"v_quant_mode='rht_lm' requires v_group_size == head_dim ({D}), got {self._v_group_size_explicit}"
                    )
                self.v_group_size = D
            if D % self.group_size != 0 or D % self.v_group_size != 0:
                raise ValueError(
                    f"head_dim ({D}) must be divisible by group_size ({self.group_size}) "
                    f"and v_group_size ({self.v_group_size})"
                )
            self._batch = B
            self._n_kv_heads = H_kv
            self._head_dim = D
            self._idx_dtype = mx.uint16 if D > 256 else mx.uint8
            self._top_c = (
                max(0, min(D, int(round(D * self.k_outlier_ratio))))
                if (self.bits == 2 and self.k_outlier_ratio > 0.0)
                else 0
            )
            self._dtype = dtype
            if self.sink_tokens > 0 and (self.k_sink is None or self.v_sink is None):
                self.k_sink = mx.zeros((B, H_kv, self.sink_tokens, D), dtype=dtype)
                self.v_sink = mx.zeros((B, H_kv, self.sink_tokens, D), dtype=dtype)
                self._sink_flat_cache = None
            self.k_res = mx.zeros((B, H_kv, self.residual_len, D), dtype=dtype)
            self.v_res = mx.zeros((B, H_kv, self.residual_len, D), dtype=dtype)
            self._res_flat_cache = None

    def reserve_blocks(self, needed_blocks: int) -> None:
        """Pre-allocate quantized block capacity cleanly (once initialized) to avoid incremental copies."""
        if self._dtype is not None and needed_blocks > self.cap_blocks:
            self._grow_block_capacity(int(needed_blocks), exact=True)

    def _grow_block_capacity(self, needed_blocks: int, *, exact: bool = False) -> None:
        if needed_blocks <= self.cap_blocks:
            return
        B, H_kv, D = self._batch, self._n_kv_heads, self._head_dim
        dtype = self._dtype
        assert dtype is not None
        if exact:
            new_cap = int(needed_blocks)
        else:
            step_aligned = ((needed_blocks + self.block_step - 1) // self.block_step) * self.block_step
            is_small_tail_step = self.cap_blocks >= 64 and (needed_blocks - self.cap_blocks) <= 2
            if not is_small_tail_step and self.block_step >= 8 and self.cap_blocks >= self.block_step:
                # Bounded geometric capacity growth cuts 32K O(N^2) resize copies 8x without 2x RAM spikes,
                # while single-block decode overflows beyond 4K stay strictly bounded to +block_step.
                growth_cap = min(max(self.cap_blocks * 2, self.block_step), self.cap_blocks + 128)
                growth_aligned = ((growth_cap + self.block_step - 1) // self.block_step) * self.block_step
                new_cap = max(step_aligned, growth_aligned)
            else:
                new_cap = step_aligned
        new_cap_k = new_cap * self._n_k_sub
        n_v_grps = D // self.v_group_size
        v_words = self.v_words_per_group
        k_words = self.k_words_per_group

        if self.k_q is None:
            self.k_q = mx.zeros((B, H_kv, new_cap_k, k_words, D), dtype=mx.uint32)
            self.k_scales = mx.zeros((B, H_kv, new_cap_k, D), dtype=dtype)
            self.k_biases = mx.zeros((B, H_kv, new_cap_k, D), dtype=dtype)
            if self._top_c > 0:
                self.k_hi_q = mx.zeros((B, H_kv, new_cap_k, k_words, self._top_c), dtype=mx.uint32)
                self.k_hi_idx = mx.zeros((B, H_kv, new_cap, self._top_c), dtype=self._idx_dtype)
            self.v_q = mx.zeros((B, H_kv, new_cap, n_v_grps, self.group_size, v_words), dtype=mx.uint32)
            self.v_scales = mx.zeros((B, H_kv, new_cap, n_v_grps, self.group_size), dtype=dtype)
            if self.v_quant_mode != "rht_lm":
                self.v_biases = mx.zeros((B, H_kv, new_cap, n_v_grps, self.group_size), dtype=dtype)
        else:
            pad = new_cap - self.cap_blocks
            pad_k = pad * self._n_k_sub
            self.k_q = mx.concatenate([self.k_q, mx.zeros((B, H_kv, pad_k, k_words, D), dtype=mx.uint32)], axis=2)
            self.k_scales = mx.concatenate([self.k_scales, mx.zeros((B, H_kv, pad_k, D), dtype=dtype)], axis=2)
            self.k_biases = mx.concatenate([self.k_biases, mx.zeros((B, H_kv, pad_k, D), dtype=dtype)], axis=2)
            if self._top_c > 0:
                assert self.k_hi_q is not None and self.k_hi_idx is not None
                self.k_hi_q = mx.concatenate(
                    [self.k_hi_q, mx.zeros((B, H_kv, pad_k, k_words, self._top_c), dtype=mx.uint32)], axis=2
                )
                self.k_hi_idx = mx.concatenate(
                    [self.k_hi_idx, mx.zeros((B, H_kv, pad, self._top_c), dtype=self._idx_dtype)], axis=2
                )
            self.v_q = mx.concatenate(
                [self.v_q, mx.zeros((B, H_kv, pad, n_v_grps, self.group_size, v_words), dtype=mx.uint32)], axis=2
            )
            self.v_scales = mx.concatenate(
                [self.v_scales, mx.zeros((B, H_kv, pad, n_v_grps, self.group_size), dtype=dtype)], axis=2
            )
            if self.v_quant_mode != "rht_lm":
                self.v_biases = mx.concatenate(
                    [self.v_biases, mx.zeros((B, H_kv, pad, n_v_grps, self.group_size), dtype=dtype)], axis=2
                )
        self.cap_blocks = new_cap
        self._block_flat_cache = None

    def _pop_partial_tail_block(self) -> None:
        """Restore a flushed partial trailing block (< group_size) back into FP residual storage."""
        if self.n_blocks <= 0 or self.tail_block_len >= self.group_size:
            return
        assert self.k_res is not None and self.v_res is not None
        prev_blk = self.n_blocks - 1
        t_len = int(self.tail_block_len)
        k_blk, v_blk = self._dequantize_blocks_range(prev_blk, self.n_blocks)
        self.k_res[..., :t_len, :] = k_blk[..., :t_len, :]
        self.v_res[..., :t_len, :] = v_blk[..., :t_len, :]
        self.n_blocks = prev_blk
        self.tail_block_len = self.group_size
        self.res_len = t_len
        self._block_flat_cache = None
        self._res_flat_cache = None
        self._decode_fast_plan = None

    def _quantize_and_append_blocks(
        self,
        k_blk_all: mx.array,
        v_blk_all: mx.array,
        full_blocks: int,
        *,
        k_sal_override: Optional[mx.array] = None,
        last_block_len: Optional[int] = None,
    ) -> None:
        """Quantize ``full_blocks * group_size`` tokens from ``(k_blk_all, v_blk_all)`` into blocks."""
        if full_blocks <= 0:
            return
        assert self._dtype is not None
        work_dtype = self._dtype
        B, H_kv, quant_toks, D = k_blk_all.shape
        n_k_sub = self._n_k_sub
        k_gs = self.k_group_size
        k_words = self.k_words_per_group
        n_v_grps = D // self.v_group_size
        v_words = self.v_words_per_group

        k_blk_t = k_blk_all.reshape(B, H_kv, full_blocks, self.group_size, D)
        khi_q: Optional[mx.array] = None
        hi_idx: Optional[mx.array] = None

        if self.bits == 2:
            top_c = self._top_c
            if _has_metal() and D <= 256 and self.group_size == 64 and k_gs in (16, 32, 64):
                n_k_blk = B * H_kv * full_blocks * n_k_sub
                k_in = k_blk_t.reshape(n_k_blk, k_gs, D)
                if top_c > 0:
                    sal = (
                        k_sal_override
                        if k_sal_override is not None
                        else _compute_k_salience(k_blk_t, self.k_salient_metric)
                    )
                    hi_idx = mx.argsort(sal, axis=-1)[..., -top_c:].astype(self._idx_dtype)
                    slots = mx.full((B, H_kv, full_blocks, D), -1, dtype=mx.int16)
                    slots = mx.put_along_axis(
                        slots,
                        hi_idx.astype(mx.uint32),
                        _get_kivi_arange_i16(top_c),
                        axis=-1,
                    )
                    slots_flat = slots.reshape(-1)
                else:
                    slots_flat = _get_kivi_dummy_i16()

                hi_crest_val = float(self.k_hi_crest_limit) if self.k_hi_crest_limit is not None else 0.0
                k_quant_ker = _get_kivi_quant_pack_k_mixed_kernel(k_gs, D, top_c, hi_crest_val)
                khi_shape = (B, H_kv, full_blocks * n_k_sub, k_words, top_c) if top_c > 0 else (1,)
                kq, ks, kb, khi_out = k_quant_ker(
                    inputs=[k_in.reshape(-1), slots_flat],
                    template=[("T", work_dtype)],
                    output_shapes=[
                        (B, H_kv, full_blocks * n_k_sub, k_words, D),
                        (B, H_kv, full_blocks * n_k_sub, D),
                        (B, H_kv, full_blocks * n_k_sub, D),
                        khi_shape,
                    ],
                    output_dtypes=[mx.uint32, work_dtype, work_dtype, mx.uint32],
                    grid=(n_k_blk * D, 1, 1),
                    threadgroup=(D, 1, 1),
                )
                if top_c > 0:
                    khi_q = khi_out
            else:
                k_sub = k_blk_t.reshape(B, H_kv, full_blocks, n_k_sub, k_gs, D).swapaxes(-1, -2)
                if top_c > 0:
                    sal = (
                        k_sal_override
                        if k_sal_override is not None
                        else _compute_k_salience(k_blk_t, self.k_salient_metric)
                    )
                    order = mx.argsort(sal, axis=-1)
                    hi_idx = order[..., -top_c:].astype(self._idx_dtype)
                    hi_idx_sub = mx.broadcast_to(
                        hi_idx.astype(mx.uint32)[..., None, :], (B, H_kv, full_blocks, n_k_sub, top_c)
                    )
                    k_hi = mx.take_along_axis(k_sub, hi_idx_sub[..., None], axis=-2)
                    q_hi, sc_hi, bi_hi = _quant_opt_affine(
                        k_hi, 4, work_dtype, crest_limit=self.k_hi_crest_limit
                    )
                    q_hi_base = q_hi & mx.array(3, dtype=mx.uint32)
                    q_hi_res = (q_hi >> mx.array(2, dtype=mx.uint32)) & mx.array(3, dtype=mx.uint32)

                    if top_c < D:
                        lo_idx_sub = mx.broadcast_to(
                            order[..., :-top_c].astype(mx.uint32)[..., None, :],
                            (B, H_kv, full_blocks, n_k_sub, D - top_c),
                        )
                        k_lo = mx.take_along_axis(k_sub, lo_idx_sub[..., None], axis=-2)
                        q_lo, sc_lo, bi_lo = _quant_opt_affine(k_lo, 2, work_dtype)
                        k_q_int = mx.zeros((B, H_kv, full_blocks, n_k_sub, D, k_gs), dtype=mx.uint32)
                        k_q_int = mx.put_along_axis(k_q_int, lo_idx_sub[..., None], q_lo, axis=-2)
                        k_q_int = mx.put_along_axis(k_q_int, hi_idx_sub[..., None], q_hi_base, axis=-2)
                        ks_s = mx.zeros((B, H_kv, full_blocks, n_k_sub, D), dtype=work_dtype)
                        ks_s = mx.put_along_axis(ks_s, lo_idx_sub, sc_lo, axis=-1)
                        ks_s = mx.put_along_axis(ks_s, hi_idx_sub, sc_hi, axis=-1)
                        kb_s = mx.zeros((B, H_kv, full_blocks, n_k_sub, D), dtype=work_dtype)
                        kb_s = mx.put_along_axis(kb_s, lo_idx_sub, bi_lo, axis=-1)
                        kb_s = mx.put_along_axis(kb_s, hi_idx_sub, bi_hi, axis=-1)
                    else:
                        k_q_int = mx.put_along_axis(
                            mx.zeros((B, H_kv, full_blocks, n_k_sub, D, k_gs), dtype=mx.uint32),
                            hi_idx_sub[..., None],
                            q_hi_base,
                            axis=-2,
                        )
                        ks_s = mx.put_along_axis(
                            mx.zeros((B, H_kv, full_blocks, n_k_sub, D), dtype=work_dtype), hi_idx_sub, sc_hi, axis=-1
                        )
                        kb_s = mx.put_along_axis(
                            mx.zeros((B, H_kv, full_blocks, n_k_sub, D), dtype=work_dtype), hi_idx_sub, bi_hi, axis=-1
                        )

                    kq = _pack_bits_u32(k_q_int, 2).swapaxes(-1, -2).reshape(
                        B, H_kv, full_blocks * n_k_sub, k_words, D
                    )
                    khi_q = _pack_bits_u32(q_hi_res, 2).swapaxes(-1, -2).reshape(
                        B, H_kv, full_blocks * n_k_sub, k_words, top_c
                    )
                    ks = ks_s.reshape(B, H_kv, full_blocks * n_k_sub, D)
                    kb = kb_s.reshape(B, H_kv, full_blocks * n_k_sub, D)
                else:
                    k_q_int, ks_s, kb_s = _quant_opt_affine(k_sub, 2, work_dtype)
                    kq = _pack_bits_u32(k_q_int, 2).swapaxes(-1, -2).reshape(
                        B, H_kv, full_blocks * n_k_sub, k_words, D
                    )
                    ks = ks_s.reshape(B, H_kv, full_blocks * n_k_sub, D)
                    kb = kb_s.reshape(B, H_kv, full_blocks * n_k_sub, D)
        else:
            k_sub = k_blk_t.reshape(B, H_kv, full_blocks, n_k_sub, k_gs, D).swapaxes(-1, -2)
            if k_gs in (32, 64):
                kq_raw, ks_s, kb_s = mx.quantize(k_sub, group_size=k_gs, bits=4)
                kq = kq_raw.swapaxes(-1, -2).reshape(B, H_kv, full_blocks * n_k_sub, k_words, D)
                ks = ks_s.squeeze(-1).reshape(B, H_kv, full_blocks * n_k_sub, D)
                kb = kb_s.squeeze(-1).reshape(B, H_kv, full_blocks * n_k_sub, D)
            else:
                k_q_int, ks_s, kb_s = _quant_opt_affine(k_sub, 4, work_dtype)
                kq = _pack_bits_u32(k_q_int, 4).swapaxes(-1, -2).reshape(
                    B, H_kv, full_blocks * n_k_sub, k_words, D
                )
                ks = ks_s.reshape(B, H_kv, full_blocks * n_k_sub, D)
                kb = kb_s.reshape(B, H_kv, full_blocks * n_k_sub, D)

        # Values: orthogonal RHT + Beta(D/2) Lloyd-Max OR fused Metal affine pack OR MLX quantize
        vb: Optional[mx.array] = None
        if self.v_quant_mode == "rht_lm":
            sign_arr = _get_rht_sign_mx(D)
            if _has_metal():
                v_in = v_blk_all.reshape(B * H_kv * quant_toks, D)
                n_v_toks = B * H_kv * quant_toks
                v_quant_ker = _get_kivi_quant_pack_v_rht_kernel(D, self.v_bits)
                v_info = _get_kivi_v_info(n_v_toks)
                vq, vs = v_quant_ker(
                    inputs=[v_in.reshape(-1), sign_arr, v_info],
                    template=[("T", work_dtype)],
                    output_shapes=[
                        (B, H_kv, full_blocks, 1, self.group_size, v_words),
                        (B, H_kv, full_blocks, 1, self.group_size),
                    ],
                    output_dtypes=[mx.uint32, work_dtype],
                    grid=(((n_v_toks + 3) // 4) * 128, 1, 1),
                    threadgroup=(128, 1, 1),
                )
            else:
                v_in = v_blk_all.reshape(B, H_kv, full_blocks, 1, self.group_size, D)
                vq, vs = _quant_pack_v_rht_mlx(v_in, sign_arr, D, self.v_bits, work_dtype)
        elif _has_metal() and self.v_bits in (2, 3) and D <= 256 and self.group_size == 64:
            v_blk_in = v_blk_all.reshape(
                B, H_kv, full_blocks, self.group_size, n_v_grps, self.v_group_size
            )
            n_v_groups = B * H_kv * full_blocks * self.group_size * n_v_grps
            v_quant_ker = _get_kivi_quant_pack_v_kernel(self.v_group_size, self.v_bits)
            v_info = _get_kivi_v_info(n_v_groups)
            vq_raw, vs_raw, vb_raw = v_quant_ker(
                inputs=[v_blk_in.reshape(-1), v_info],
                template=[("T", work_dtype)],
                output_shapes=[
                    (B, H_kv, full_blocks, self.group_size, n_v_grps, v_words),
                    (B, H_kv, full_blocks, self.group_size, n_v_grps),
                    (B, H_kv, full_blocks, self.group_size, n_v_grps),
                ],
                output_dtypes=[mx.uint32, work_dtype, work_dtype],
                grid=(((n_v_groups + 3) // 4) * 128, 1, 1),
                threadgroup=(128, 1, 1),
            )
            vq = vq_raw.swapaxes(-2, -3)
            vs = vs_raw.swapaxes(-1, -2)
            vb = vb_raw.swapaxes(-1, -2)
        elif self.v_bits in (2, 3):
            v_blk = v_blk_all.reshape(
                B, H_kv, full_blocks, self.group_size, n_v_grps, self.v_group_size
            )
            vq_int, vs, vb = _quant_opt_affine(
                v_blk, self.v_bits, work_dtype, crest_limit=(6.5 if self.v_bits == 2 else 8.5)
            )
            vq = _pack_rht_bits_u32(vq_int, self.v_bits).swapaxes(-2, -3)
            vs = vs.swapaxes(-1, -2)
            vb = vb.swapaxes(-1, -2)
        else:
            v_blk = v_blk_all.reshape(B, H_kv, full_blocks, self.group_size, D)
            vq, vs, vb = mx.quantize(v_blk, group_size=self.v_group_size, bits=self.v_bits)
            vq = vq.reshape(B, H_kv, full_blocks, self.group_size, n_v_grps, v_words).swapaxes(-2, -3)
            vs = vs.swapaxes(-1, -2)
            vb = vb.swapaxes(-1, -2)

        start_blk = self.n_blocks
        end_blk = start_blk + full_blocks
        start_k = start_blk * n_k_sub
        end_k = end_blk * n_k_sub
        self._grow_block_capacity(end_blk)
        assert self.k_q is not None and self.k_scales is not None and self.k_biases is not None
        assert self.v_q is not None and self.v_scales is not None

        self.k_q[..., start_k:end_k, :, :] = kq
        self.k_scales[..., start_k:end_k, :] = ks
        self.k_biases[..., start_k:end_k, :] = kb
        if self._top_c > 0:
            assert self.k_hi_q is not None and self.k_hi_idx is not None
            assert khi_q is not None and hi_idx is not None
            self.k_hi_q[..., start_k:end_k, :, :] = khi_q
            self.k_hi_idx[..., start_blk:end_blk, :] = hi_idx
        self.v_q[..., start_blk:end_blk, :, :, :] = vq
        self.v_scales[..., start_blk:end_blk, :, :] = vs
        if self.v_quant_mode != "rht_lm":
            assert self.v_biases is not None and vb is not None
            self.v_biases[..., start_blk:end_blk, :, :] = vb

        self.n_blocks = end_blk
        self.tail_block_len = int(last_block_len) if last_block_len is not None else self.group_size
        self._block_flat_cache = None
        self._decode_fast_plan = None

    def flush_residual(self) -> int:
        """Pack any partial FP residual tail (< ``group_size``) into a masked quantized block.

        Eliminates boundary precision mismatches between an independently prefilled prompt
        checkpoint (whose length leaves a partial FP tail) and a longer merged prompt where
        the same seam tokens were quantized into KIVI blocks. Returns the number of flushed
        residual tokens (``0`` if the residual buffer was already empty).
        """
        r = int(self.res_len)
        if r <= 0 or self._dtype is None or self.k_res is None or self.v_res is None:
            return 0
        self._pop_partial_tail_block()
        r = int(self.res_len)
        if r <= 0:
            return 0
        k_real = self.k_res[..., :r, :]
        v_real = self.v_res[..., :r, :]
        pad = self.group_size - r
        if pad > 0:
            k_blk_all = mx.concatenate([k_real, mx.repeat(k_real[..., -1:, :], pad, axis=2)], axis=2)
            v_blk_all = mx.concatenate([v_real, mx.repeat(v_real[..., -1:, :], pad, axis=2)], axis=2)
        else:
            k_blk_all = k_real
            v_blk_all = v_real
        k_sal = _compute_k_salience(k_real[:, :, None, :, :], self.k_salient_metric) if self.bits == 2 and self._top_c > 0 else None
        self._quantize_and_append_blocks(
            k_blk_all,
            v_blk_all,
            1,
            k_sal_override=k_sal,
            last_block_len=r,
        )
        self.res_len = 0
        self._res_flat_cache = None
        return r

    def update(self, k: mx.array, v: mx.array) -> None:
        """Append ``(k, v)`` of shape ``(B, H_kv, L_new, D)`` into KIVI blocks + tail."""
        B, H_kv, L_new, D = k.shape
        if L_new <= 0:
            return
        if self._dtype is not None and k.dtype != self._dtype:
            k = k.astype(self._dtype)
        if self._dtype is not None and v.dtype != self._dtype:
            v = v.astype(self._dtype)
        work_dtype = mx.result_type(k, v) if self._dtype is None else self._dtype
        if k.dtype != work_dtype:
            k = k.astype(work_dtype)
        if v.dtype != work_dtype:
            v = v.astype(work_dtype)

        self._ensure_residual(B, H_kv, D, work_dtype)
        assert self.k_res is not None and self.v_res is not None

        if self.sink_len < self.sink_tokens:
            assert self.k_sink is not None and self.v_sink is not None
            take = min(self.sink_tokens - self.sink_len, L_new)
            self.k_sink[..., self.sink_len : self.sink_len + take, :] = k[..., :take, :]
            self.v_sink[..., self.sink_len : self.sink_len + take, :] = v[..., :take, :]
            self.sink_len += take
            self.offset += take
            self._sink_flat_cache = None
            if take == L_new:
                return
            k = k[..., take:, :]
            v = v[..., take:, :]
            L_new -= take

        if self.n_blocks > 0 and self.tail_block_len < self.group_size:
            self._pop_partial_tail_block()

        if self.res_len + L_new < self.residual_len:
            self.k_res[..., self.res_len : self.res_len + L_new, :] = k
            self.v_res[..., self.res_len : self.res_len + L_new, :] = v
            self._res_flat_cache = None
            self.res_len += L_new
            self.offset += L_new
            return

        if self.res_len > 0:
            k_comb = mx.concatenate([self.k_res[..., : self.res_len, :], k], axis=2)
            v_comb = mx.concatenate([self.v_res[..., : self.res_len, :], v], axis=2)
        else:
            k_comb = k
            v_comb = v

        total_tail = self.res_len + L_new
        full_blocks = total_tail // self.group_size
        rem = total_tail % self.group_size
        quant_toks = full_blocks * self.group_size
        self._quantize_and_append_blocks(
            k_comb[..., :quant_toks, :],
            v_comb[..., :quant_toks, :],
            full_blocks,
            last_block_len=self.group_size,
        )
        if rem > 0:
            self.k_res[..., :rem, :] = k_comb[..., quant_toks:, :]
            self.v_res[..., :rem, :] = v_comb[..., quant_toks:, :]
            self._res_flat_cache = None
        self.res_len = rem
        self.offset += L_new

    def _dequantize_blocks_range(self, start_blk: int, end_blk: int) -> tuple[mx.array, mx.array]:
        """Dequantize quantized blocks ``[start_blk, end_blk)`` into ``(K, V)`` of dtype ``self._dtype``."""
        assert self._dtype is not None
        assert self.k_q is not None and self.k_scales is not None and self.k_biases is not None
        assert self.v_q is not None and self.v_scales is not None
        B, H_kv, D = self._batch, self._n_kv_heads, self._head_dim
        nb = end_blk - start_blk
        sb_k = start_blk * self._n_k_sub
        eb_k = end_blk * self._n_k_sub
        nb_k = eb_k - sb_k

        if _has_metal() and D <= 256 and self.group_size == 64 and self.k_group_size in (16, 32, 64) and (self._top_c == 0 or self._idx_dtype == mx.uint8):
            if self._top_c > 0:
                assert self.k_hi_q is not None and self.k_hi_idx is not None
                khi_q_in = self.k_hi_q[..., sb_k:eb_k, :, :].reshape(-1)
                khi_idx_in = self.k_hi_idx[..., start_blk:end_blk, :].reshape(-1)
            else:
                khi_q_in = _get_kivi_dummy_u32()
                khi_idx_in = _get_kivi_dummy_u8()
            n_k_blk_tot = B * H_kv * nb_k
            k_unpack_ker = _get_kivi_unpack_k_mixed_kernel(self.k_group_size, D, self.bits, self._top_c)
            (k_dec,) = k_unpack_ker(
                inputs=[
                    self.k_q[..., sb_k:eb_k, :, :].reshape(-1),
                    self.k_scales[..., sb_k:eb_k, :].reshape(-1),
                    self.k_biases[..., sb_k:eb_k, :].reshape(-1),
                    khi_q_in,
                    khi_idx_in,
                ],
                template=[("T", self._dtype)],
                output_shapes=[(B, H_kv, nb * self.group_size, D)],
                output_dtypes=[self._dtype],
                grid=(n_k_blk_tot * D, 1, 1),
                threadgroup=(D, 1, 1),
            )
        else:
            k_base_u = _unpack_bits_u32(self.k_q[..., sb_k:eb_k, :, :].swapaxes(-1, -2), self.bits)
            if self._top_c > 0:
                assert self.k_hi_q is not None and self.k_hi_idx is not None
                k_hi_u = _unpack_bits_u32(self.k_hi_q[..., sb_k:eb_k, :, :].swapaxes(-1, -2), 2)
                hi_sub = mx.broadcast_to(
                    self.k_hi_idx[..., start_blk:end_blk, :].astype(mx.uint32)[..., None, :],
                    (B, H_kv, nb, self._n_k_sub, self._top_c),
                ).reshape(B, H_kv, nb_k, self._top_c)
                k_base_u = k_base_u + mx.put_along_axis(
                    mx.zeros_like(k_base_u), hi_sub[..., None], k_hi_u << mx.array(2, dtype=mx.uint32), axis=-2
                )
            k_dec = (
                k_base_u.astype(mx.float32) * self.k_scales[..., sb_k:eb_k, :].astype(mx.float32)[..., None]
                + self.k_biases[..., sb_k:eb_k, :].astype(mx.float32)[..., None]
            ).astype(self._dtype)
            k_dec = k_dec.swapaxes(-1, -2).reshape(B, H_kv, nb * self.group_size, D)

        if self.v_quant_mode == "rht_lm":
            sign_arr = _get_rht_sign_mx(D)
            if _has_metal():
                n_v_toks = B * H_kv * nb * self.group_size
                v_unpack_ker = _get_kivi_unpack_v_rht_kernel(D, self.v_bits)
                v_info = _get_kivi_v_info(n_v_toks)
                (v_dec,) = v_unpack_ker(
                    inputs=[
                        self.v_q[..., start_blk:end_blk, :, :, :].reshape(-1),
                        self.v_scales[..., start_blk:end_blk, :, :].reshape(-1),
                        sign_arr,
                        v_info,
                    ],
                    template=[("T", self._dtype)],
                    output_shapes=[(B, H_kv, nb * self.group_size, D)],
                    output_dtypes=[self._dtype],
                    grid=(((n_v_toks + 3) // 4) * 128, 1, 1),
                    threadgroup=(128, 1, 1),
                )
            else:
                v_dec = _unpack_v_rht_mlx(
                    self.v_q[..., start_blk:end_blk, :, :, :],
                    self.v_scales[..., start_blk:end_blk, :, :],
                    sign_arr,
                    D,
                    self.v_bits,
                    self._dtype,
                ).reshape(B, H_kv, nb * self.group_size, D)
        else:
            assert self.v_biases is not None
            v_words = self.v_words_per_group
            n_v_grps = D // self.v_group_size
            v_q_rec = (
                self.v_q[..., start_blk:end_blk, :, :, :]
                .swapaxes(-2, -3)
                .reshape(B, H_kv, nb, self.group_size, n_v_grps * v_words)
            )
            v_dec = mx.dequantize(
                v_q_rec,
                self.v_scales[..., start_blk:end_blk, :, :].swapaxes(-1, -2),
                self.v_biases[..., start_blk:end_blk, :, :].swapaxes(-1, -2),
                group_size=self.v_group_size,
                bits=self.v_bits,
                dtype=self._dtype,
            ).reshape(B, H_kv, nb * self.group_size, D)
        if end_blk == self.n_blocks and self.tail_block_len < self.group_size and nb > 0:
            trim_tail = self.group_size - self.tail_block_len
            k_dec = k_dec[..., :-trim_tail, :]
            v_dec = v_dec[..., :-trim_tail, :]
        return k_dec, v_dec

    def fetch_dequantized(self) -> tuple[mx.array, mx.array]:
        """Materialize full dequantized ``(K, V)`` of shape ``(B, H_kv, offset, D)``."""
        if self._dtype is None or self.offset == 0:
            raise RuntimeError("Cannot fetch from an empty QuantizedKVCache")
        parts_k: list[mx.array] = []
        parts_v: list[mx.array] = []

        if self.sink_len > 0:
            assert self.k_sink is not None and self.v_sink is not None
            parts_k.append(self.k_sink[..., : self.sink_len, :])
            parts_v.append(self.v_sink[..., : self.sink_len, :])

        if self.n_blocks > 0:
            k_dec, v_dec = self._dequantize_blocks_range(0, self.n_blocks)
            parts_k.append(k_dec)
            parts_v.append(v_dec)

        if self.res_len > 0:
            assert self.k_res is not None and self.v_res is not None
            parts_k.append(self.k_res[..., : self.res_len, :])
            parts_v.append(self.v_res[..., : self.res_len, :])

        if len(parts_k) == 1:
            return parts_k[0], parts_v[0]
        return mx.concatenate(parts_k, axis=2), mx.concatenate(parts_v, axis=2)

    def supports_sparse_gather(self) -> bool:
        """Return True if fused zero-materialization Metal sparse gather is supported for this cache."""
        if not _has_metal() or self._dtype is None or self.offset <= 0:
            return False
        D = int(self._head_dim)
        return (
            D <= 256
            and self.group_size == 64
            and self.k_group_size in (16, 32, 64)
            and self.v_group_size in (16, 32, 64)
            and (D % self.v_group_size == 0)
            and self.bits in (2, 4)
            and self.v_bits in (2, 4)
            and self.v_quant_mode == "affine"
            and (self._top_c == 0 or (self.bits == 2 and self._idx_dtype == mx.uint8))
        )

    def gather_dequant(self, indices: mx.array) -> tuple[mx.array, mx.array]:
        """Gather & dequantize ONLY selected token positions ``indices`` of shape ``(B, M_sel)``.

        Avoids full-context FP16 materialization (e.g. dequantizes only 2,052 selected positions
        instead of all 16,384 or 32,768 tokens during QSAIndexer sparse decode).
        """
        if self._dtype is None or self.offset == 0:
            raise RuntimeError("Cannot gather from an empty QuantizedKVCache")
        idx_i32 = indices.astype(mx.int32)
        if idx_i32.ndim == 1:
            idx_i32 = idx_i32[None, :]
        B, M_sel = int(idx_i32.shape[0]), int(idx_i32.shape[1])
        H_kv, D = int(self._n_kv_heads), int(self._head_dim)

        if self.supports_sparse_gather() and B == int(self._batch) and M_sel > 0:
            dummy_u32 = _get_kivi_dummy_u32()
            dummy_u8 = _get_kivi_dummy_u8()
            dummy_t = _get_kivi_dummy_half(self._dtype)

            k_sink_in = self.k_sink if self.k_sink is not None else dummy_t
            v_sink_in = self.v_sink if self.v_sink is not None else dummy_t
            sink_cap = int(self.k_sink.shape[2]) if self.k_sink is not None else 1

            quant_toks = (
                (self.n_blocks - 1) * self.group_size + self.tail_block_len
                if self.n_blocks > 0
                else 0
            )
            quant_end = int(self.sink_len) + int(quant_toks)
            cap_blocks = int(self.cap_blocks) if self.v_q is not None else 1
            cap_k = int(self.cap_blocks * self._n_k_sub) if self.k_q is not None else 1

            k_q_in = self.k_q if self.k_q is not None else dummy_u32
            k_s_in = self.k_scales if self.k_scales is not None else dummy_t
            k_b_in = self.k_biases if self.k_biases is not None else dummy_t
            if self._top_c > 0 and self.k_hi_q is not None and self.k_hi_idx is not None:
                khi_q_in = self.k_hi_q
                khi_idx_in = self.k_hi_idx
            else:
                khi_q_in = dummy_u32
                khi_idx_in = dummy_u8
            v_q_in = self.v_q if self.v_q is not None else dummy_u32
            v_s_in = self.v_scales if self.v_scales is not None else dummy_t
            v_b_in = self.v_biases if self.v_biases is not None else dummy_t

            k_res_in = self.k_res if self.k_res is not None else dummy_t
            v_res_in = self.v_res if self.v_res is not None else dummy_t
            res_cap = int(self.k_res.shape[2]) if self.k_res is not None else 1

            info = mx.array(
                [
                    M_sel,
                    H_kv,
                    int(self.sink_len),
                    sink_cap,
                    quant_end,
                    cap_blocks,
                    cap_k,
                    res_cap,
                    int(self.offset),
                ],
                dtype=mx.uint32,
            )
            ker = _get_kivi_gather_kv_kernel(
                head_dim=D,
                k_group_size=self.k_group_size,
                k_bits=self.bits,
                v_group_size=self.v_group_size,
                v_bits=self.v_bits,
                top_c=self._top_c,
                group_size=self.group_size,
            )
            k_out, v_out = ker(
                inputs=[
                    idx_i32,
                    k_sink_in,
                    v_sink_in,
                    k_q_in,
                    k_s_in,
                    k_b_in,
                    khi_q_in,
                    khi_idx_in,
                    v_q_in,
                    v_s_in,
                    v_b_in,
                    k_res_in,
                    v_res_in,
                    info,
                ],
                template=[("T", self._dtype)],
                output_shapes=[(B, H_kv, M_sel, D), (B, H_kv, M_sel, D)],
                output_dtypes=[self._dtype, self._dtype],
                grid=(B * H_kv * M_sel * D, 1, 1),
                threadgroup=(D, 1, 1),
            )
            return k_out, v_out

        # Exact reference fallback for non-Metal / non-affine configs
        k_all, v_all = self.fetch_dequantized()
        T = int(k_all.shape[2])
        idx_clamped = mx.clip(idx_i32, 0, max(0, T - 1))
        first = mx.arange(0, B * H_kv * T, T, dtype=mx.int32).reshape(B, H_kv, 1)
        rows = first + idx_clamped[:, None, :]
        k_sel = mx.take(k_all.reshape(-1, D), rows, axis=0)
        v_sel = mx.take(v_all.reshape(-1, D), rows, axis=0)
        return k_sel, v_sel

    def trim(self, n: int) -> int:
        """Roll back ``n`` trailing tokens cleanly across residual, block, and sink boundaries."""
        n_req = int(n)
        if n_req < 0:
            raise ValueError(f"trim count must be non-negative, got {n}")
        n_trim = min(self.offset, n_req)
        if n_trim == 0:
            return 0

        new_offset = self.offset - n_trim
        quant_start = self.sink_len
        quant_toks = ((self.n_blocks - 1) * self.group_size + self.tail_block_len) if self.n_blocks > 0 else 0
        quant_end = quant_start + quant_toks
        self._decode_fast_plan = None
        if new_offset >= quant_end:
            self.res_len = new_offset - quant_end
            self.offset = new_offset
            self._res_flat_cache = None
            return n_trim

        if new_offset >= quant_start:
            rel = new_offset - quant_start
            new_n_blocks = rel // self.group_size
            new_res_len = rel % self.group_size
            if new_res_len > 0:
                if self.k_res is None or self.v_res is None:
                    assert self._dtype is not None
                    self._ensure_residual(self._batch, self._n_kv_heads, self._head_dim, self._dtype)
                assert self.k_res is not None and self.v_res is not None
                k_blk, v_blk = self._dequantize_blocks_range(new_n_blocks, new_n_blocks + 1)
                self.k_res[..., :new_res_len, :] = k_blk[..., :new_res_len, :]
                self.v_res[..., :new_res_len, :] = v_blk[..., :new_res_len, :]
            self.n_blocks = new_n_blocks
            self.tail_block_len = self.group_size
            self.res_len = new_res_len
            self.offset = new_offset
            self._block_flat_cache = None
            self._res_flat_cache = None
            return n_trim

        self.sink_len = new_offset
        self.n_blocks = 0
        self.tail_block_len = self.group_size
        self.res_len = 0
        self.offset = new_offset
        self._block_flat_cache = None
        self._res_flat_cache = None
        self._sink_flat_cache = None
        return n_trim

    def rewind(self, n: int) -> int:
        """Alias for :meth:`trim` rolling back ``n`` trailing tokens."""
        return self.trim(n)

    def truncate(self, n: int) -> int:
        """Alias for :meth:`trim` rolling back ``n`` trailing tokens."""
        return self.trim(n)

    def update_and_fetch(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
        """Update cache with ``(k, v)`` and return ``(K, V)`` for attention.

        For prefill (``L_q > 1``) at ``offset == 0``, stores the quantized representation
        while returning the exact incoming full-precision ``(k, v)``. For chunked prefill
        (``L_q > 1, offset > 0``), concatenates ``fetch_dequantized()`` of prior tokens
        with the exact incoming ``(k, v)`` before quantizing the incoming chunk.
        """
        L_new = int(k.shape[2])
        if L_new > 1:
            if self.offset == 0:
                self.update(k, v)
                return k, v
            k_prior, v_prior = self.fetch_dequantized()
            assert self._dtype is not None
            k_tail = k if k.dtype == self._dtype else k.astype(self._dtype)
            v_tail = v if v.dtype == self._dtype else v.astype(self._dtype)
            self.update(k, v)
            return mx.concatenate([k_prior, k_tail], axis=2), mx.concatenate([v_prior, v_tail], axis=2)
        self.update(k, v)
        return self.fetch_dequantized()

    def attend_with_lse(
        self,
        q: mx.array,
        scale: Optional[float] = None,
        gqa_packed: bool = True,
        n_splits: Optional[int] = None,
        autotune_splits: bool = True,
        *,
        backend: str = "metal",
        causal: bool = False,
        shared_prefix_batch: bool = False,
    ) -> tuple[mx.array, mx.array]:
        """Read-only attention over committed KV blocks plus natural-log LSE for online softmax merge."""
        B, H_q, L_q, _ = q.shape
        if self.offset == 0 or self._dtype is None or L_q == 0:
            return mx.zeros_like(q), mx.full((B, H_q, L_q), -float("inf"), dtype=mx.float32)
        return self._decode_attention_impl(
            q,
            scale=scale,
            backend=backend,
            gqa_packed=gqa_packed,
            n_splits=n_splits,
            autotune_splits=autotune_splits,
            output_lse=True,
            read_only_cross=not bool(causal),
            shared_prefix_batch=shared_prefix_batch,
        )

    def decode_attention(
        self,
        q: mx.array,
        k_new: Optional[mx.array] = None,
        v_new: Optional[mx.array] = None,
        scale: Optional[float] = None,
        backend: str = "metal",
        gqa_packed: bool = True,
        n_splits: Optional[int] = None,
        autotune_splits: bool = True,
    ) -> mx.array:
        """Append optional ``(k_new, v_new)`` and compute single-token fused KIVI attention."""
        if k_new is not None and v_new is not None:
            self.update(k_new, v_new)
        if self.offset == 0 or self._dtype is None:
            raise RuntimeError("QuantizedKVCache has zero tokens; cannot decode attention")
        return self._decode_attention_impl(
            q,
            scale=scale,
            backend=backend,
            gqa_packed=gqa_packed,
            n_splits=n_splits,
            autotune_splits=autotune_splits,
            output_lse=False,
            read_only_cross=False,
        )

    def _decode_attention_impl(
        self,
        q: mx.array,
        *,
        scale: Optional[float] = None,
        backend: str = "metal",
        gqa_packed: bool = True,
        n_splits: Optional[int] = None,
        autotune_splits: bool = True,
        output_lse: bool = False,
        read_only_cross: bool = False,
        shared_prefix_batch: bool = False,
    ) -> Any:
        B, H_q, L_q, D = q.shape
        H_kv = self._n_kv_heads
        if H_q % H_kv != 0:
            raise ValueError(f"Query heads H_q ({H_q}) must be divisible by KV heads H_kv ({H_kv})")
        sp_active = bool(shared_prefix_batch and B > 1 and self._batch == 1)
        if self._dtype is not None and B != self._batch and not sp_active:
            raise ValueError(f"Query batch B ({B}) does not match QuantizedKVCache batch ({self._batch})")
        if scale is None:
            scale = 1.0 / math.sqrt(D)

        if L_q == 0:
            z = mx.zeros_like(q)
            return (z, mx.full((B, H_q, 0), -float("inf"), dtype=mx.float32)) if output_lse else z

        is_v_rht = self.v_quant_mode == "rht_lm"
        sign_arr = _get_rht_sign_mx(D) if is_v_rht else None
        use_metal = (backend in ("metal", "auto")) and _has_metal()

        if (
            use_metal
            and L_q > 1
            and D in (64, 128)
            and (read_only_cross or L_q <= self.offset)
            and (self.n_blocks > 0 or self.res_len > 0 or self.sink_len > 0)
        ):
            out_dtype = q.dtype
            assert self._dtype is not None
            work_dtype = self._dtype
            if q.dtype != work_dtype:
                q = q.astype(work_dtype)

            BH_q = B * H_q
            BH_kv = B * H_kv
            # Above 8K with BH_kv <= 2 and large prefill chunks (L_q >= 64), fetch_dequantized() + Apple causal SDPA
            # avoids 8x-redundant GQA tile scans in SIMD Flash-KIVI prefill (5x-8x faster through 65K) while keeping
            # per-layer dequantized memory strictly bounded (<= 64 MB at 65K on Qwen2.5-3B).
            if (not output_lse) and L_q >= 64 and BH_kv <= 2 and self.offset >= 8192:
                k_full, v_full = self.fetch_dequantized()
                if k_full.dtype != q.dtype:
                    k_full = k_full.astype(q.dtype)
                if v_full.dtype != q.dtype:
                    v_full = v_full.astype(q.dtype)
                out = mx.fast.scaled_dot_product_attention(q, k_full, v_full, scale=scale, mask="causal")
                return out.astype(out_dtype) if out.dtype != out_dtype else out

            gqa_ratio = H_q // H_kv
            q_offset = self.offset if read_only_cross else (self.offset - L_q)
            scale_val = float(scale)
            scale_log2_arr = self._scale_log2_cache.get(scale_val)
            if scale_log2_arr is None:
                scale_log2_arr = mx.array([scale_val * 1.4426950408889634], dtype=mx.float32)
                self._scale_log2_cache[scale_val] = scale_log2_arr

            assert self.k_res is not None and self.v_res is not None
            res_flat = self._res_flat_cache
            if res_flat is None:
                res_flat = (
                    self.k_res.reshape(BH_kv * self.residual_len * D),
                    self.v_res.reshape(BH_kv * self.residual_len * D),
                )
                self._res_flat_cache = res_flat
            kres_flat, vres_flat = res_flat

            if self.sink_len > 0:
                assert self.k_sink is not None and self.v_sink is not None
                sink_flat = self._sink_flat_cache
                if sink_flat is None:
                    sink_flat = (
                        self.k_sink.reshape(BH_kv * self.sink_tokens * D),
                        self.v_sink.reshape(BH_kv * self.sink_tokens * D),
                    )
                    self._sink_flat_cache = sink_flat
                ksink_flat, vsink_flat = sink_flat
            else:
                ksink_flat, vsink_flat = kres_flat, vres_flat

            dummy_t = _get_kivi_dummy_half(work_dtype)

            if self.n_blocks > 0:
                blk_flat = self._block_flat_cache
                if blk_flat is None:
                    khi_q_flat = self.k_hi_q.reshape(-1) if self.k_hi_q is not None else _get_kivi_dummy_u32()
                    khi_idx_flat = self.k_hi_idx.reshape(-1) if self.k_hi_idx is not None else _get_kivi_dummy_u8()

                    assert self.k_q is not None and self.k_scales is not None and self.k_biases is not None
                    assert self.v_q is not None and self.v_scales is not None
                    vb_flat = self.v_biases.reshape(-1) if self.v_biases is not None else dummy_t
                    blk_flat = (
                        self.k_q.reshape(-1),
                        self.k_scales.reshape(-1),
                        self.k_biases.reshape(-1),
                        khi_q_flat,
                        khi_idx_flat,
                        self.v_q.reshape(-1),
                        self.v_scales.reshape(-1),
                        vb_flat,
                    )
                    self._block_flat_cache = blk_flat
                kq_flat, ks_flat, kb_flat, khi_q_flat, khi_idx_flat, vq_flat, vs_flat, vb_flat = blk_flat
            else:
                dummy_u32 = _get_kivi_dummy_u32()
                kq_flat = vq_flat = khi_q_flat = dummy_u32
                khi_idx_flat = _get_kivi_dummy_u8()
                ks_flat = kb_flat = vs_flat = vb_flat = dummy_t

            has_partial_tail = self.n_blocks > 0 and self.tail_block_len < self.group_size
            use_simd_prefill = (L_q >= 8) and (work_dtype in (mx.float16, mx.bfloat16))
            if use_simd_prefill:
                scale_arr = self._scale_raw_cache.get(scale_val) if hasattr(self, "_scale_raw_cache") else None
                if scale_arr is None:
                    if not hasattr(self, "_scale_raw_cache"):
                        self._scale_raw_cache = {}
                    scale_arr = mx.array([scale_val], dtype=mx.float32)
                    self._scale_raw_cache[scale_val] = scale_arr
                k_prefill = _get_kivi_flash_simd_prefill_kernel(
                    D,
                    self.bits,
                    self.k_group_size,
                    self._top_c,
                    v_group_size=self.v_group_size,
                    v_bits=self.v_bits,
                    v_rht=is_v_rht,
                    output_lse=output_lse,
                    partial_tail=has_partial_tail,
                )
                n_q_tiles = (L_q + 31) // 32
                scale_in = scale_arr
            else:
                k_prefill = _get_kivi_flash_prefill_kernel(
                    D,
                    self.bits,
                    self.k_group_size,
                    self._top_c,
                    v_group_size=self.v_group_size,
                    v_bits=self.v_bits,
                    v_rht=is_v_rht,
                    output_lse=output_lse,
                    partial_tail=has_partial_tail,
                )
                n_q_tiles = (L_q + 3) // 4
                scale_in = scale_log2_arr
            p_info = _get_kivi_p_info(
                (
                    L_q,
                    q_offset,
                    self.n_blocks,
                    self.cap_blocks,
                    self.res_len,
                    self.residual_len,
                    gqa_ratio,
                    self.sink_len,
                    self.sink_tokens,
                    self.tail_block_len,
                )
            )
            prefill_inputs = [
                q.reshape(BH_q * L_q * D),
                kq_flat,
                ks_flat,
                kb_flat,
                khi_q_flat,
                khi_idx_flat,
                vq_flat,
                vs_flat,
                vb_flat,
                ksink_flat,
                vsink_flat,
                kres_flat,
                vres_flat,
                p_info,
                scale_in,
            ]
            if sign_arr is not None:
                prefill_inputs.append(sign_arr)
            if output_lse:
                out_flat, lse_flat = k_prefill(
                    inputs=prefill_inputs,
                    template=[("T", work_dtype)],
                    output_shapes=[(BH_q * L_q * D,), (BH_q * L_q,)],
                    output_dtypes=[work_dtype, mx.float32],
                    grid=(128, n_q_tiles, BH_q),
                    threadgroup=(128, 1, 1),
                )
                out = out_flat.reshape(B, H_q, L_q, D)
                out_c = out.astype(out_dtype) if out.dtype != out_dtype else out
                return out_c, lse_flat.reshape(B, H_q, L_q)
            (out_flat,) = k_prefill(
                inputs=prefill_inputs,
                template=[("T", work_dtype)],
                output_shapes=[(BH_q * L_q * D,)],
                output_dtypes=[work_dtype],
                grid=(128, n_q_tiles, BH_q),
                threadgroup=(128, 1, 1),
            )
            out = out_flat.reshape(B, H_q, L_q, D)
            return out.astype(out_dtype) if out.dtype != out_dtype else out

        if (not use_metal) or L_q != 1 or D not in (64, 128):
            k_full, v_full = self.fetch_dequantized()
            if output_lse:
                L_k = self.offset
                gqa_r = H_q // H_kv
                k_gqa = mx.repeat(k_full, gqa_r, axis=1) if gqa_r > 1 else k_full
                v_gqa = mx.repeat(v_full, gqa_r, axis=1) if gqa_r > 1 else v_full
                sc32 = mx.matmul(q.astype(mx.float32), k_gqa.astype(mx.float32).swapaxes(-1, -2)) * float(scale)
                if not read_only_cross and L_q > 1:
                    rinds = mx.arange(L_k)
                    linds = mx.arange(L_k - L_q, L_k)
                    cmask = linds[:, None] >= rinds[None, :]
                    sc32 = mx.where(cmask[None, None, :, :], sc32, mx.array(-1e9, dtype=mx.float32))
                m32 = mx.max(sc32, axis=-1)
                p32 = mx.exp(sc32 - m32[..., None])
                l32 = mx.sum(p32, axis=-1)
                lse32 = m32 + mx.log(mx.maximum(l32, mx.array(1e-30, dtype=mx.float32)))
                out32 = mx.matmul(p32, v_gqa.astype(mx.float32)) / mx.maximum(l32, mx.array(1e-30, dtype=mx.float32))[..., None]
                return out32.astype(q.dtype), lse32
            if L_q > 1:
                L_k = self.offset
                if L_q > L_k:
                    raise ValueError(f"Query length L_q ({L_q}) exceeds cached KV length ({L_k})")
                if k_full.dtype != q.dtype:
                    k_full = k_full.astype(q.dtype)
                if v_full.dtype != q.dtype:
                    v_full = v_full.astype(q.dtype)
                if L_q == L_k:
                    fb_backend = "sdpa" if (D > 256 or (D not in (64, 128) and backend == "metal")) else backend
                    return flash_tiled_attention(q, k_full, v_full, causal=True, scale=scale, backend=fb_backend)
                # Bottom-right aligned causal mask for speculative verification / chunked append (1 < L_q < L_k).
                return mx.fast.scaled_dot_product_attention(q, k_full, v_full, scale=scale, mask="causal")
            fb_backend = "sdpa" if (D > 256 or (D not in (64, 128) and backend == "metal")) else backend
            return flash_tiled_attention(q, k_full, v_full, causal=False, scale=scale, backend=fb_backend)

        raw_q_dtype = q.dtype
        work_dtype = self._dtype
        scale_val = float(scale)
        BH_q = B * H_q
        H_kv = self._n_kv_heads
        gqa_ratio = H_q // H_kv
        s2_tg = 32

        fast_plan = self._decode_fast_plan if self.n_blocks > 0 else None
        plan_hit = False
        if fast_plan is not None:
            (
                p_key,
                p_out_dtype,
                p_k1,
                p_k2,
                p_n_splits,
                p_s1_tg,
                p_grid_y,
                p_blk_flat,
                p_res_flat,
                p_sink_flat,
                p_s1_info,
                p_scale_log2_arr,
                p_split_key,
                p_split_expected,
                p_k2_lse,
            ) = fast_plan
            p_has_sinks = self.sink_len > 0
            if (
                p_key
                == (
                    B,
                    H_q,
                    raw_q_dtype,
                    scale_val,
                    self.n_blocks,
                    self.tail_block_len,
                    self.cap_blocks,
                    self.sink_len,
                    gqa_packed,
                    autotune_splits,
                    n_splits,
                    sp_active,
                )
                and self._block_flat_cache is p_blk_flat
                and self._res_flat_cache is p_res_flat
                and (not p_has_sinks or self._sink_flat_cache is p_sink_flat)
                and (p_split_key is None or _KIVI_SPLITK_AUTOTUNE_CACHE.get(p_split_key) == p_split_expected)
            ):
                plan_hit = True
                out_dtype = p_out_dtype
                if raw_q_dtype != work_dtype:
                    q = q.astype(work_dtype)
                q_flat = q.reshape(BH_q * D)
                k1, k2, k2_lse = p_k1, p_k2, p_k2_lse
                n_splits_used = p_n_splits
                s1_tg, grid_y = p_s1_tg, p_grid_y
                kq_flat, ks_flat, kb_flat, khi_q_flat, khi_idx_flat, vq_flat, vs_flat, vb_flat = p_blk_flat
                kres_flat, vres_flat = p_res_flat
                ksink_flat, vsink_flat = p_sink_flat
                s1_info = p_s1_info
                scale_log2_arr = p_scale_log2_arr

        if not plan_hit:
            out_dtype = raw_q_dtype
            if q.dtype != work_dtype:
                q = q.astype(work_dtype)
            dt_tag = "fp16" if work_dtype == mx.float16 else ("bf16" if work_dtype == mx.bfloat16 else "fp32")

            BH_kv = B * H_kv
            use_gqa_packed = gqa_packed and (1 <= gqa_ratio <= 8)
            q_flat = q.reshape(BH_q * D)
            scale_log2_arr = self._scale_log2_cache.get(scale_val)
            if scale_log2_arr is None:
                scale_log2_arr = mx.array([scale_val * 1.4426950408889634], dtype=mx.float32)
                self._scale_log2_cache[scale_val] = scale_log2_arr

            assert self.k_res is not None and self.v_res is not None
            res_flat = self._res_flat_cache
            if res_flat is None:
                res_flat = (
                    self.k_res.reshape(-1),
                    self.v_res.reshape(-1),
                )
                self._res_flat_cache = res_flat
            kres_flat, vres_flat = res_flat

            has_sinks = self.sink_len > 0
            if has_sinks:
                assert self.k_sink is not None and self.v_sink is not None
                sink_flat = self._sink_flat_cache
                if sink_flat is None:
                    sink_flat = (
                        self.k_sink.reshape(-1),
                        self.v_sink.reshape(-1),
                    )
                    self._sink_flat_cache = sink_flat
            else:
                sink_flat = res_flat
            ksink_flat, vsink_flat = sink_flat

            if self.n_blocks > 0:
                assert self.k_q is not None and self.k_scales is not None and self.k_biases is not None
                assert self.v_q is not None and self.v_scales is not None
                if use_gqa_packed:
                    if BH_kv <= 2 and self.n_blocks >= 192:
                        default_splits = min(30, self.n_blocks)
                    elif BH_kv >= 4:
                        default_splits = min(max(4, (96 + BH_kv - 1) // BH_kv), self.n_blocks)
                    else:
                        default_splits = min(max(8, min(32, (64 + BH_kv - 1) // BH_kv)), self.n_blocks)
                elif BH_q >= 8 and self.n_blocks >= 96:
                    default_splits = min(8, self.n_blocks)
                elif BH_q * 16 >= 64:
                    default_splits = min(16, self.n_blocks)
                else:
                    default_splits = min(32, self.n_blocks)

                blk_flat = self._block_flat_cache
                if blk_flat is None:
                    khi_q_flat = self.k_hi_q.reshape(-1) if self.k_hi_q is not None else _get_kivi_dummy_u32()
                    khi_idx_flat = self.k_hi_idx.reshape(-1) if self.k_hi_idx is not None else _get_kivi_dummy_u8()
                    dummy_t = _get_kivi_dummy_half(work_dtype)
                    vb_flat = self.v_biases.reshape(-1) if self.v_biases is not None else dummy_t

                    blk_flat = (
                        self.k_q.reshape(-1),
                        self.k_scales.reshape(-1),
                        self.k_biases.reshape(-1),
                        khi_q_flat,
                        khi_idx_flat,
                        self.v_q.reshape(-1),
                        self.v_scales.reshape(-1),
                        vb_flat,
                    )
                    self._block_flat_cache = blk_flat
                kq_flat, ks_flat, kb_flat, khi_q_flat, khi_idx_flat, vq_flat, vs_flat, vb_flat = blk_flat

                def _get_s1_info(nsp: int) -> mx.array:
                    s1_key = (
                        (self.n_blocks, self.cap_blocks, gqa_ratio, nsp, H_kv, self.tail_block_len)
                        if sp_active
                        else (self.n_blocks, self.cap_blocks, gqa_ratio, nsp, self.tail_block_len)
                    )
                    arr = self._s1_info_cache.get(s1_key)
                    if arr is None:
                        arr = mx.array(list(s1_key), dtype=mx.uint32)
                        if len(self._s1_info_cache) > 16:
                            self._s1_info_cache.clear()
                        self._s1_info_cache[s1_key] = arr
                    return arr

                def _get_s2_info_local(nsp: int) -> mx.array:
                    s2_k = (
                        (self.res_len, self.residual_len, gqa_ratio, nsp, self.sink_len, self.sink_tokens, H_kv)
                        if sp_active
                        else (self.res_len, self.residual_len, gqa_ratio, nsp, self.sink_len, self.sink_tokens)
                    )
                    arr = self._s2_info_cache.get(s2_k)
                    if arr is None:
                        arr = mx.array(list(s2_k), dtype=mx.uint32)
                        if len(self._s2_info_cache) > 64:
                            self._s2_info_cache.clear()
                        self._s2_info_cache[s2_k] = arr
                    return arr

                k2 = _get_kivi_reduce_and_residual_kernel(
                    D, has_splits=True, has_sinks=has_sinks, dtype_tag=dt_tag, v_rht=is_v_rht, shared_prefix=sp_active
                )
                k2_lse = _get_kivi_reduce_and_residual_kernel(
                    D,
                    has_splits=True,
                    has_sinks=has_sinks,
                    dtype_tag=dt_tag,
                    v_rht=is_v_rht,
                    output_lse=True,
                    shared_prefix=sp_active,
                )
                s1_tg = 64 if use_gqa_packed else 128

                split_key = None
                split_expected = None
                g_pack_used = gqa_ratio if use_gqa_packed else 1
                if n_splits is not None:
                    n_splits_used = min(max(1, int(n_splits)), self.n_blocks)
                elif autotune_splits and self.n_blocks >= 48:
                    bucket = _kivi_block_bucket(self.n_blocks)
                    split_key = (
                        _kivi_chip_name(),
                        int(BH_kv),
                        int(gqa_ratio if use_gqa_packed else -BH_q),
                        int(D),
                        int(self.bits),
                        int(self.k_group_size),
                        1 if self._top_c > 0 else 0,
                        int(bucket),
                        f"{dt_tag}_sp" if sp_active else dt_tag,
                    )
                    cached_sp = _KIVI_SPLITK_AUTOTUNE_CACHE.get(split_key)
                    if cached_sp is not None:
                        g_pack_used, n_splits_used = _decode_kivi_splitk_choice(
                            cached_sp, gqa_ratio=gqa_ratio, use_gqa_packed=use_gqa_packed, n_blocks=self.n_blocks
                        )
                        split_expected = cached_sp
                    else:
                        if use_gqa_packed and gqa_ratio == 8 and BH_kv <= 2 and self.n_blocks >= 192:
                            # Include Split-H (gqa_pack=4 encoded as 4000+splits) to lift SM occupancy on single-query GQA-8.
                            cands_tuple = (4012, 4016, 4020, 4024, 16, 20, 24, 30, 32, 40, 48)
                        elif use_gqa_packed and BH_kv >= 4:
                            cands_tuple = (8, 12, 16) if self.n_blocks < 128 else (8, 12, 16, 24)
                        elif use_gqa_packed and self.n_blocks >= 192:
                            cands_tuple = (16, 20, 24, 30, 32, 40, 48)
                        elif self.n_blocks >= 384:
                            cands_tuple = (16, 20, 24, 30, 32, 40, 48, 64)
                        elif self.n_blocks >= 192:
                            cands_tuple = (8, 16, 20, 24, 30, 32, 48, 64, 96)
                        else:
                            cands_tuple = (8, 16, 24, 30, 32, 48, 64)
                        cands = [
                            c
                            for c in cands_tuple
                            if _decode_kivi_splitk_choice(
                                c, gqa_ratio=gqa_ratio, use_gqa_packed=use_gqa_packed, n_blocks=self.n_blocks
                            )[1]
                            <= self.n_blocks
                            and c != default_splits
                        ]
                        if not cands:
                            chosen_code = default_splits
                        else:
                            eval_arrs = [
                                q_flat,
                                kq_flat,
                                ks_flat,
                                kb_flat,
                                khi_q_flat,
                                khi_idx_flat,
                                vq_flat,
                                vs_flat,
                                vb_flat,
                                kres_flat,
                                vres_flat,
                                scale_log2_arr,
                            ]
                            if has_sinks:
                                eval_arrs.extend((ksink_flat, vsink_flat))
                            if sign_arr is not None:
                                eval_arrs.append(sign_arr)
                            mx.eval(*eval_arrs)
                            has_pt = self.n_blocks > 0 and self.tail_block_len < self.group_size

                            def _make_split_fn(cand_code: int) -> Callable[[], mx.array]:
                                gp_c, nsp_c = _decode_kivi_splitk_choice(
                                    cand_code,
                                    gqa_ratio=gqa_ratio,
                                    use_gqa_packed=use_gqa_packed,
                                    n_blocks=self.n_blocks,
                                )
                                s1i = _get_s1_info(nsp_c)
                                s2i = _get_s2_info_local(nsp_c)
                                mx.eval(s1i, s2i)
                                if use_gqa_packed:
                                    k1_c = _get_kivi_gqa_decode_stage1_kernel(
                                        D,
                                        self.bits,
                                        self.k_group_size,
                                        self._top_c,
                                        gqa_ratio,
                                        dtype_tag=dt_tag,
                                        v_group_size=self.v_group_size,
                                        v_bits=self.v_bits,
                                        v_rht=is_v_rht,
                                        gqa_pack=gp_c,
                                        shared_prefix=sp_active,
                                        partial_tail=has_pt,
                                    )
                                    gy_c = BH_kv * (gqa_ratio // gp_c)
                                else:
                                    k1_c = _get_kivi_decode_stage1_kernel(
                                        D,
                                        self.bits,
                                        self.k_group_size,
                                        self._top_c,
                                        v_group_size=self.v_group_size,
                                        v_bits=self.v_bits,
                                        v_rht=is_v_rht,
                                        shared_prefix=sp_active,
                                        partial_tail=has_pt,
                                    )
                                    gy_c = BH_q

                                def _run() -> mx.array:
                                    po, pm, pl = k1_c(
                                        inputs=[
                                            q_flat,
                                            kq_flat,
                                            ks_flat,
                                            kb_flat,
                                            khi_q_flat,
                                            khi_idx_flat,
                                            vq_flat,
                                            vs_flat,
                                            vb_flat,
                                            s1i,
                                            scale_log2_arr,
                                        ],
                                        template=[("T", work_dtype)],
                                        output_shapes=[(BH_q * nsp_c * D,), (BH_q * nsp_c,), (BH_q * nsp_c,)],
                                        output_dtypes=[mx.float32, mx.float32, mx.float32],
                                        grid=(s1_tg * nsp_c, gy_c, 1),
                                        threadgroup=(s1_tg, 1, 1),
                                    )
                                    k2_c_in = [
                                        po,
                                        pm,
                                        pl,
                                        q_flat,
                                        ksink_flat,
                                        vsink_flat,
                                        kres_flat,
                                        vres_flat,
                                        s2i,
                                        scale_log2_arr,
                                    ]
                                    if sign_arr is not None:
                                        k2_c_in.append(sign_arr)
                                    return k2(
                                        inputs=k2_c_in,
                                        template=[("T", work_dtype)],
                                        output_shapes=[(BH_q * D,)],
                                        output_dtypes=[work_dtype],
                                        grid=(s2_tg, BH_q, 1),
                                        threadgroup=(s2_tg, 1, 1),
                                    )[0]

                                return _run

                            base_fn = _make_split_fn(default_splits)
                            best_code = default_splits
                            best_ratio = 1.0
                            for cand_code in cands:
                                t_base, t_cand = _bench_kivi_pair_ms(base_fn, _make_split_fn(cand_code))
                                ratio = t_cand / max(t_base, 1e-9)
                                if ratio < 0.94 and ratio < best_ratio:
                                    best_ratio = ratio
                                    best_code = cand_code
                            chosen_code = best_code
                        split_expected = int(chosen_code)
                        _KIVI_SPLITK_AUTOTUNE_CACHE[split_key] = split_expected
                        if _KIVI_SPLITK_ON_UPDATE is not None:
                            _KIVI_SPLITK_ON_UPDATE(split_key, split_expected)
                        g_pack_used, n_splits_used = _decode_kivi_splitk_choice(
                            chosen_code, gqa_ratio=gqa_ratio, use_gqa_packed=use_gqa_packed, n_blocks=self.n_blocks
                        )
                else:
                    n_splits_used = default_splits

                has_pt = self.n_blocks > 0 and self.tail_block_len < self.group_size
                if use_gqa_packed:
                    k1 = _get_kivi_gqa_decode_stage1_kernel(
                        D,
                        self.bits,
                        self.k_group_size,
                        self._top_c,
                        gqa_ratio,
                        dtype_tag=dt_tag,
                        v_group_size=self.v_group_size,
                        v_bits=self.v_bits,
                        v_rht=is_v_rht,
                        gqa_pack=g_pack_used,
                        shared_prefix=sp_active,
                        partial_tail=has_pt,
                    )
                    grid_y = BH_kv * (gqa_ratio // g_pack_used)
                else:
                    k1 = _get_kivi_decode_stage1_kernel(
                        D,
                        self.bits,
                        self.k_group_size,
                        self._top_c,
                        v_group_size=self.v_group_size,
                        v_bits=self.v_bits,
                        v_rht=is_v_rht,
                        shared_prefix=sp_active,
                        partial_tail=has_pt,
                    )
                    grid_y = BH_q

                s1_info = _get_s1_info(n_splits_used)
                self._decode_fast_plan = (
                    (
                        B,
                        H_q,
                        raw_q_dtype,
                        scale_val,
                        self.n_blocks,
                        self.tail_block_len,
                        self.cap_blocks,
                        self.sink_len,
                        gqa_packed,
                        autotune_splits,
                        n_splits,
                        sp_active,
                    ),
                    out_dtype,
                    k1,
                    k2,
                    n_splits_used,
                    s1_tg,
                    grid_y,
                    blk_flat,
                    res_flat,
                    sink_flat,
                    s1_info,
                    scale_log2_arr,
                    split_key,
                    split_expected,
                    k2_lse,
                )
            else:
                n_splits_used = 0
                k2 = _get_kivi_reduce_and_residual_kernel(
                    D, has_splits=False, has_sinks=has_sinks, dtype_tag=dt_tag, v_rht=is_v_rht, shared_prefix=sp_active
                )
                k2_lse = _get_kivi_reduce_and_residual_kernel(
                    D,
                    has_splits=False,
                    has_sinks=has_sinks,
                    dtype_tag=dt_tag,
                    v_rht=is_v_rht,
                    output_lse=True,
                    shared_prefix=sp_active,
                )

        if n_splits_used > 0:
            part_o, part_m, part_l = k1(
                inputs=[
                    q_flat,
                    kq_flat,
                    ks_flat,
                    kb_flat,
                    khi_q_flat,
                    khi_idx_flat,
                    vq_flat,
                    vs_flat,
                    vb_flat,
                    s1_info,
                    scale_log2_arr,
                ],
                template=[("T", work_dtype)],
                output_shapes=[(BH_q * n_splits_used * D,), (BH_q * n_splits_used,), (BH_q * n_splits_used,)],
                output_dtypes=[mx.float32, mx.float32, mx.float32],
                grid=(s1_tg * n_splits_used, grid_y, 1),
                threadgroup=(s1_tg, 1, 1),
            )
        else:
            dummy_f32 = _get_kivi_dummy_f32()
            part_o = dummy_f32
            part_m = dummy_f32
            part_l = dummy_f32

        s2_key = (
            (self.res_len, self.residual_len, gqa_ratio, n_splits_used, self.sink_len, self.sink_tokens, H_kv)
            if sp_active
            else (self.res_len, self.residual_len, gqa_ratio, n_splits_used, self.sink_len, self.sink_tokens)
        )
        s2_info = self._s2_info_cache.get(s2_key)
        if s2_info is None:
            s2_info = mx.array(list(s2_key), dtype=mx.uint32)
            if len(self._s2_info_cache) > 64:
                self._s2_info_cache.clear()
            self._s2_info_cache[s2_key] = s2_info

        k2_inputs = [part_o, part_m, part_l, q_flat, ksink_flat, vsink_flat, kres_flat, vres_flat, s2_info, scale_log2_arr]
        if sign_arr is not None and n_splits_used > 0:
            k2_inputs.append(sign_arr)
        if output_lse:
            out_flat, lse_flat = k2_lse(
                inputs=k2_inputs,
                template=[("T", work_dtype)],
                output_shapes=[(BH_q * D,), (BH_q,)],
                output_dtypes=[work_dtype, mx.float32],
                grid=(s2_tg, BH_q, 1),
                threadgroup=(s2_tg, 1, 1),
            )
            out = out_flat.reshape(B, H_q, 1, D)
            out_c = out.astype(out_dtype) if out.dtype != out_dtype else out
            return out_c, lse_flat.reshape(B, H_q, 1)
        (out_flat,) = k2(
            inputs=k2_inputs,
            template=[("T", work_dtype)],
            output_shapes=[(BH_q * D,)],
            output_dtypes=[work_dtype],
            grid=(s2_tg, BH_q, 1),
            threadgroup=(s2_tg, 1, 1),
        )
        out = out_flat.reshape(B, H_q, 1, D)
        return out.astype(out_dtype) if out.dtype != out_dtype else out


class FermatKIVICache:
    """Drop-in ``mlx_lm`` KV-cache adapter backed by block-grouped KIVI 2-bit / 4-bit storage.

    Note: Exposes ``kivi_bits`` instead of ``.bits`` so ``mlx_lm.models.base.scaled_dot_product_attention``
    treats returned prefill tensors from :meth:`update_and_fetch` as normal floating tensors while
    single-token autoregressive steps route through :meth:`decode_attention` without full KV
    materialization when attached via :func:`make_kivi_prompt_cache`.
    """

    def __init__(
        self,
        bits: int = 4,
        group_size: int = 64,
        residual_len: int = 64,
        block_step: int = 8,
        k_group_size: int = 64,
        k_outlier_ratio: Optional[float] = None,
        sink_tokens: int = 0,
        k_salient_metric: str = "rms",
        k_hi_crest_limit: Optional[float] = None,
        v_group_size: Optional[int] = None,
        v_bits: Optional[int] = None,
        v_quant_mode: str = "affine",
    ) -> None:
        self._kivi = QuantizedKVCache(
            bits=bits,
            group_size=group_size,
            residual_len=residual_len,
            block_step=block_step,
            k_group_size=k_group_size,
            k_outlier_ratio=k_outlier_ratio,
            sink_tokens=sink_tokens,
            k_salient_metric=k_salient_metric,
            k_hi_crest_limit=k_hi_crest_limit,
            v_group_size=v_group_size,
            v_bits=v_bits,
            v_quant_mode=v_quant_mode,
        )
        self.kivi_bits = int(bits)
        self.v_bits = int(self._kivi.v_bits)
        self.v_quant_mode = str(self._kivi.v_quant_mode)
        self.k_group_size = int(k_group_size)
        self.k_outlier_ratio = float(self._kivi.k_outlier_ratio)
        self.sink_tokens = int(self._kivi.sink_tokens)
        self.k_salient_metric = str(self._kivi.k_salient_metric)
        self.k_hi_crest_limit = self._kivi.k_hi_crest_limit
        self.group_size = int(group_size)

    @property
    def v_group_size(self) -> int:
        return self._kivi.v_group_size

    @property
    def offset(self) -> int:
        return self._kivi.offset

    def size(self) -> int:
        return self._kivi.offset

    def empty(self) -> bool:
        return self._kivi.offset == 0

    @property
    def nbytes(self) -> int:
        return self._kivi.nbytes_used

    @property
    def effective_bpw(self) -> float:
        return self._kivi.effective_bpw

    @property
    def nbytes_used(self) -> int:
        return self._kivi.nbytes_used

    @property
    def nbytes_allocated(self) -> int:
        return self._kivi.nbytes_allocated

    @property
    def state(self) -> tuple[mx.array, ...]:
        return tuple(self._kivi.arrays())

    def is_trimmable(self) -> bool:
        return True

    def flush_residual(self) -> int:
        return self._kivi.flush_residual()

    def trim(self, n: int) -> int:
        return self._kivi.trim(n)

    def rewind(self, n: int) -> int:
        return self._kivi.rewind(n)

    def truncate(self, n: int) -> int:
        return self._kivi.truncate(n)

    def make_mask(self, N: int, return_array: bool = False, window_size: Optional[int] = None) -> Any:
        offset = self._kivi.offset
        if N == 1 and not return_array and (window_size is None or offset < window_size):
            return None
        if not return_array and (window_size is None or offset + N <= window_size):
            return "causal"
        rinds = mx.arange(offset + N)
        linds = mx.arange(offset, offset + N) if offset else rinds
        mask = linds[:, None] >= rinds[None, :]
        if window_size is not None:
            mask = mask & (linds[:, None] < rinds[None, :] + window_size)
        return mask

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        return self._kivi.update_and_fetch(keys, values)

    def update_only(self, keys: mx.array, values: mx.array) -> None:
        """Append ``(keys, values)`` into KIVI storage WITHOUT materializing full FP16 KV."""
        self._kivi.update(keys, values)

    def supports_sparse_gather(self) -> bool:
        return self._kivi.supports_sparse_gather()

    def gather_dequant(self, indices: mx.array) -> tuple[mx.array, mx.array]:
        """Gather & dequantize ONLY selected token positions ``indices`` of shape ``(B, M_sel)``."""
        return self._kivi.gather_dequant(indices)

    def reserve_blocks(self, needed_blocks: int) -> None:
        self._kivi.reserve_blocks(needed_blocks)

    def fetch_dequantized(self) -> tuple[mx.array, mx.array]:
        return self._kivi.fetch_dequantized()

    def decode_attention(
        self,
        queries: mx.array,
        keys_new: Optional[mx.array] = None,
        values_new: Optional[mx.array] = None,
        scale: Optional[float] = None,
        backend: str = "metal",
        gqa_packed: bool = True,
        n_splits: Optional[int] = None,
        autotune_splits: bool = True,
    ) -> mx.array:
        return self._kivi.decode_attention(
            queries,
            keys_new,
            values_new,
            scale=scale,
            backend=backend,
            gqa_packed=gqa_packed,
            n_splits=n_splits,
            autotune_splits=autotune_splits,
        )

    def attend_with_lse(
        self,
        queries: mx.array,
        scale: Optional[float] = None,
        gqa_packed: bool = True,
        n_splits: Optional[int] = None,
        autotune_splits: bool = True,
        *,
        backend: str = "metal",
        causal: bool = False,
    ) -> tuple[mx.array, mx.array]:
        return self._kivi.attend_with_lse(
            queries,
            scale=scale,
            gqa_packed=gqa_packed,
            n_splits=n_splits,
            autotune_splits=autotune_splits,
            backend=backend,
            causal=causal,
        )


def _get_merge_flash_lse_kernel(
    head_dim: int,
    dtype_tag: str = "fp16",
    output_lse: bool = True,
):
    """Single-dispatch SIMD Flash-LSE online-softmax reduction across two segments."""
    dt_kind = dtype_tag if dtype_tag in ("fp16", "bf16", "fp32") else "fp32"
    lse_flag = bool(output_lse)
    key = (int(head_dim), dt_kind, lse_flag)
    if key in _KIVI_MERGE_LSE_CACHE:
        return _KIVI_MERGE_LSE_CACHE[key]

    d_per_lane = head_dim // 32
    fvec = f"float{d_per_lane}"
    gvec = f"half{d_per_lane}" if dt_kind == "fp16" else (f"bfloat{d_per_lane}" if dt_kind == "bf16" else fvec)
    lse_write = "if (lane == 0u) { LseOut[row] = lse_o; }" if lse_flag else ""
    source = f"""
        constexpr uint HEAD_DIM = {head_dim}u;
        constexpr uint D_PER_LANE = {d_per_lane}u;
        uint row = threadgroup_position_in_grid.y;
        uint lane = thread_position_in_threadgroup.x & 31u;
        uint lane_base = lane * D_PER_LANE;

        float la = LseA[row];
        float lb = LseB[row];
        bool fa = metal::isfinite(la);
        bool fb = metal::isfinite(lb);
        float wa = 0.0f;
        float wb = 0.0f;
        float lse_o = -INFINITY;
        if (fa && fb) {{
            float m = metal::max(la, lb);
            float ea = metal::exp(la - m);
            float eb = metal::exp(lb - m);
            float denom = ea + eb;
            float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            wa = ea * inv;
            wb = eb * inv;
            lse_o = (denom > 0.0f) ? (m + metal::log(denom)) : -INFINITY;
        }} else if (fa) {{
            wa = 1.0f;
            lse_o = la;
        }} else if (fb) {{
            wb = 1.0f;
            lse_o = lb;
        }}
        uint off = row * HEAD_DIM + lane_base;
        {fvec} va = {fvec}(*(device const {gvec} *)(OutA + off));
        {fvec} vb = {fvec}(*(device const {gvec} *)(OutB + off));
        *(device {gvec} *)(Out + off) = {gvec}(va * wa + vb * wb);
        {lse_write}
    """
    outs = ["Out", "LseOut"] if lse_flag else ["Out"]
    kernel = mx.fast.metal_kernel(
        name=f"fermat_merge_flash_lse_d{head_dim}_lse{int(lse_flag)}_{dt_kind}",
        input_names=["OutA", "LseA", "OutB", "LseB"],
        output_names=outs,
        source=source,
        ensure_row_contiguous=True,
    )
    _KIVI_MERGE_LSE_CACHE[key] = kernel
    return kernel


def _get_suffix_res_merge_kernel(
    head_dim: int,
    dtype_tag: str = "fp16",
    has_mask: bool = False,
    output_lse: bool = False,
):
    """Fused single-warp suffix residual attention (with optional per-client left padding) + prefix LSE merge."""
    dt_kind = dtype_tag if dtype_tag in ("fp16", "bf16", "fp32") else "fp32"
    mask_flag = bool(has_mask)
    lse_flag = bool(output_lse)
    key = (int(head_dim), dt_kind, mask_flag, lse_flag)
    if key in _KIVI_SUFFIX_MERGE_CACHE:
        return _KIVI_SUFFIX_MERGE_CACHE[key]

    d_per_lane = head_dim // 32
    fvec = f"float{d_per_lane}"
    gvec = f"half{d_per_lane}" if dt_kind == "fp16" else (f"bfloat{d_per_lane}" if dt_kind == "bf16" else fvec)
    start_stmt = (
        """
        uint b_idx = bh_q / h_q;
        int lp_raw = LeftPad[b_idx];
        uint t_start = (lp_raw > 0) ? metal::min(uint(lp_raw), res_len) : 0u;
        """
        if mask_flag
        else "uint t_start = 0u;"
    )
    lse_write = (
        "if (lane == 0u) { Lse[bh_q] = (l_w > 0.0f) ? (m_w * 0.6931471805599453f + metal::log(l_w)) : -INFINITY; }"
        if lse_flag
        else ""
    )
    source = f"""
        constexpr uint HEAD_DIM = {head_dim}u;
        constexpr uint D_PER_LANE = {d_per_lane}u;
        constexpr float LOG2E = 1.4426950408889634074f;

        uint bh_q = threadgroup_position_in_grid.y;
        uint lane = thread_position_in_threadgroup.x & 31u;
        uint lane_base = lane * D_PER_LANE;

        uint res_len = info[0];
        uint res_cap = info[1];
        uint gqa_ratio = info[2];
        uint h_q = info[3];
        float scale_log2 = scale_buf[0];

        float lse_p = LsePre[bh_q];
        float m_w = -INFINITY;
        float l_w = 0.0f;
        {fvec} acc = {fvec}(0.0f);
        if (metal::isfinite(lse_p)) {{
            m_w = lse_p * LOG2E;
            l_w = 1.0f;
            acc = {fvec}(*(device const {gvec} *)(OutPre + bh_q * HEAD_DIM + lane_base));
        }}

        {start_stmt}
        if (t_start < res_len) {{
            {fvec} q_reg = {fvec}(*(device const {gvec} *)(Qf + bh_q * HEAD_DIM + lane_base));
            uint bh_kv = bh_q / gqa_ratio;
            uint kv_base = bh_kv * res_cap * HEAD_DIM + lane_base;
            for (uint t = t_start; t < res_len; ++t) {{
                uint kv_off = kv_base + t * HEAD_DIM;
                {fvec} k_reg = {fvec}(*(device const {gvec} *)(Kres + kv_off));
                {fvec} v_reg = {fvec}(*(device const {gvec} *)(Vres + kv_off));
                float score = metal::simd_sum(metal::dot(q_reg, k_reg)) * scale_log2;
                float m_new = metal::max(m_w, score);
                float alpha = (l_w > 0.0f) ? metal::fast::exp2(m_w - m_new) : 0.0f;
                float p = metal::fast::exp2(score - m_new);
                m_w = m_new;
                l_w = l_w * alpha + p;
                acc = acc * alpha + p * v_reg;
            }}
        }}
        float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
        *(device {gvec} *)(Out + bh_q * HEAD_DIM + lane_base) = {gvec}(acc * inv_l);
        {lse_write}
    """
    outs = ["Out", "Lse"] if lse_flag else ["Out"]
    kernel = mx.fast.metal_kernel(
        name=f"fermat_suf_res_merge_d{head_dim}_m{int(mask_flag)}_lse{int(lse_flag)}_{dt_kind}",
        input_names=["OutPre", "LsePre", "Qf", "Kres", "Vres", "LeftPad", "info", "scale_buf"],
        output_names=outs,
        source=source,
        ensure_row_contiguous=True,
    )
    _KIVI_SUFFIX_MERGE_CACHE[key] = kernel
    return kernel


def merge_flash_lse(
    out_a: mx.array,
    lse_a: mx.array,
    out_b: mx.array,
    lse_b: mx.array,
    *,
    out_dtype: Optional[mx.Dtype] = None,
    backend: str = "metal",
) -> tuple[mx.array, mx.array]:
    """Exact float32 online-softmax reduction merging two ``(out, natural_log_lse)`` segments."""
    target_dtype = out_a.dtype if out_dtype is None else out_dtype
    if (
        backend in ("metal", "auto")
        and _has_metal()
        and out_a.ndim >= 2
        and int(out_a.shape[-1]) in (64, 128)
        and int(lse_a.size) > 0
        and tuple(lse_a.shape) == tuple(out_a.shape[:-1])
        and tuple(out_b.shape) == tuple(out_a.shape)
        and tuple(lse_b.shape) == tuple(lse_a.shape)
        and target_dtype in (mx.float16, mx.bfloat16, mx.float32)
    ):
        head_dim = int(out_a.shape[-1])
        n_rows = int(lse_a.size)
        dt_tag = "fp16" if target_dtype == mx.float16 else ("bf16" if target_dtype == mx.bfloat16 else "fp32")
        oa = out_a if out_a.dtype == target_dtype else out_a.astype(target_dtype)
        ob = out_b if out_b.dtype == target_dtype else out_b.astype(target_dtype)
        la = lse_a if lse_a.dtype == mx.float32 else lse_a.astype(mx.float32)
        lb = lse_b if lse_b.dtype == mx.float32 else lse_b.astype(mx.float32)
        k_merge = _get_merge_flash_lse_kernel(head_dim, dt_tag, output_lse=True)
        out_flat, lse_flat = k_merge(
            inputs=[oa.reshape(n_rows * head_dim), la.reshape(n_rows), ob.reshape(n_rows * head_dim), lb.reshape(n_rows)],
            template=[("T", target_dtype)],
            output_shapes=[(n_rows * head_dim,), (n_rows,)],
            output_dtypes=[target_dtype, mx.float32],
            grid=(32, n_rows, 1),
            threadgroup=(32, 1, 1),
        )
        return out_flat.reshape(out_a.shape), lse_flat.reshape(lse_a.shape)

    fin_a = mx.isfinite(lse_a)
    fin_b = mx.isfinite(lse_b)
    both_neg = (~fin_a) & (~fin_b)
    m_all = mx.maximum(lse_a, lse_b)
    m_safe = mx.where(both_neg, mx.zeros_like(m_all), m_all)
    ea = mx.where(fin_a, mx.exp(lse_a - m_safe), mx.zeros_like(m_all))
    eb = mx.where(fin_b, mx.exp(lse_b - m_safe), mx.zeros_like(m_all))
    denom = ea + eb
    safe_den = mx.where(denom > 0.0, denom, mx.ones_like(denom))
    merged = (ea / safe_den)[..., None] * out_a.astype(mx.float32) + (eb / safe_den)[..., None] * out_b.astype(
        mx.float32
    )
    if merged.dtype != target_dtype:
        merged = merged.astype(target_dtype)
    lse_out = mx.where(both_neg, mx.full(m_all.shape, -float("inf"), dtype=mx.float32), m_safe + mx.log(safe_den))
    return merged, lse_out


def _resolve_kivi_pair(cache: Any) -> tuple[Any, QuantizedKVCache]:
    if isinstance(cache, FermatKIVICache):
        return cache, cache._kivi
    if isinstance(cache, QuantizedKVCache):
        return cache, cache
    raise TypeError(f"Expected FermatKIVICache or QuantizedKVCache, got {type(cache).__name__}")


def _build_matching_kivi_suffix(prefix: Any, core: QuantizedKVCache) -> Any:
    kwargs = dict(
        bits=int(core.bits),
        group_size=int(core.group_size),
        residual_len=int(core.residual_len),
        block_step=int(core.block_step),
        k_group_size=int(core.k_group_size),
        k_outlier_ratio=float(core.k_outlier_ratio),
        sink_tokens=0 if core.offset > 0 else int(core.sink_tokens),
        k_salient_metric=str(core.k_salient_metric),
        k_hi_crest_limit=core.k_hi_crest_limit,
        v_group_size=(core._v_group_size_explicit if core.v_quant_mode == "rht_lm" else int(core.v_group_size)),
        v_bits=int(core.v_bits),
        v_quant_mode=str(core.v_quant_mode),
    )
    return FermatKIVICache(**kwargs) if isinstance(prefix, FermatKIVICache) else QuantizedKVCache(**kwargs)


def _clone_kivi_empty_like(core: QuantizedKVCache) -> QuantizedKVCache:
    return QuantizedKVCache(
        bits=int(core.bits),
        group_size=int(core.group_size),
        residual_len=int(core.residual_len),
        block_step=int(core.block_step),
        k_group_size=int(core.k_group_size),
        k_outlier_ratio=float(core.k_outlier_ratio),
        sink_tokens=int(core.sink_tokens),
        k_salient_metric=str(core.k_salient_metric),
        k_hi_crest_limit=core.k_hi_crest_limit,
        v_group_size=(core._v_group_size_explicit if core.v_quant_mode == "rht_lm" else int(core.v_group_size)),
        v_bits=int(core.v_bits),
        v_quant_mode=str(core.v_quant_mode),
    )


def _invalidate_kivi_caches(core: QuantizedKVCache) -> None:
    core._block_flat_cache = None
    core._sink_flat_cache = None
    core._res_flat_cache = None
    core._decode_fast_plan = None


_KIVI_STATE_ATTR_UNITS: tuple[tuple[str, Optional[str]], ...] = (
    ("k_sink", None),
    ("v_sink", None),
    ("k_res", None),
    ("v_res", None),
    ("k_q", "k"),
    ("k_scales", "k"),
    ("k_biases", "k"),
    ("k_hi_q", "k"),
    ("k_hi_idx", "v"),
    ("v_q", "v"),
    ("v_scales", "v"),
    ("v_biases", "v"),
)


def _copy_kivi_state(dst: QuantizedKVCache, src: QuantizedKVCache) -> None:
    dst.offset = int(src.offset)
    dst.sink_len = int(src.sink_len)
    dst.n_blocks = int(src.n_blocks)
    dst.tail_block_len = int(src.tail_block_len)
    dst.cap_blocks = int(src.cap_blocks)
    dst.res_len = int(src.res_len)
    dst._batch = int(src._batch)
    dst._n_kv_heads = int(src._n_kv_heads)
    dst._head_dim = int(src._head_dim)
    dst.v_group_size = int(src.v_group_size)
    dst._top_c = int(src._top_c)
    dst._dtype = src._dtype
    dst._idx_dtype = src._idx_dtype
    for attr, _ in _KIVI_STATE_ATTR_UNITS:
        setattr(dst, attr, getattr(src, attr))
    _invalidate_kivi_caches(dst)


def _filter_kivi_batch(core: QuantizedKVCache, idx_mx: mx.array) -> None:
    new_b = int(idx_mx.shape[0])
    if core._dtype is None or core.offset == 0:
        if core._dtype is not None:
            core._batch = new_b
            for attr, _ in _KIVI_STATE_ATTR_UNITS:
                val = getattr(core, attr)
                if val is not None:
                    setattr(core, attr, val[idx_mx])
            _invalidate_kivi_caches(core)
        return
    core._batch = new_b
    for attr, _ in _KIVI_STATE_ATTR_UNITS:
        val = getattr(core, attr)
        if val is not None:
            setattr(core, attr, val[idx_mx])
    _invalidate_kivi_caches(core)


def _slice_kivi_batch_head(core: QuantizedKVCache, new_b: int) -> None:
    """Shrink batch dimension in-place to leading ``[:new_b]`` rows without index gather."""
    if core._dtype is None:
        return
    _invalidate_kivi_caches(core)
    core._batch = int(new_b)
    for attr, _ in _KIVI_STATE_ATTR_UNITS:
        val = getattr(core, attr)
        if val is not None:
            setattr(core, attr, val[:new_b])


def _copy_kivi_row_from(
    dst_core: QuantizedKVCache,
    dst_idx: int,
    src_core: QuantizedKVCache,
    src_idx: int,
) -> None:
    """Overwrite batch row ``dst_idx`` in ``dst_core`` from ``src_core[src_idx]`` across active buffers."""
    _invalidate_kivi_caches(dst_core)
    nb = int(dst_core.n_blocks)
    nk = nb * int(dst_core._n_k_sub)
    for attr, unit in _KIVI_STATE_ATTR_UNITS:
        d_arr = getattr(dst_core, attr, None)
        s_arr = getattr(src_core, attr, None)
        if d_arr is None or s_arr is None:
            continue
        if unit is None:
            n_fp = int(dst_core.sink_len) if attr in ("k_sink", "v_sink") else int(dst_core.res_len)
            if n_fp > 0:
                d_arr[dst_idx : dst_idx + 1, :, :n_fp, :] = s_arr[src_idx : src_idx + 1, :, :n_fp, :]
        elif nb > 0:
            n_ax = nk if unit == "k" else nb
            d_arr[dst_idx : dst_idx + 1, :, :n_ax, ...] = s_arr[src_idx : src_idx + 1, :, :n_ax, ...]
    _invalidate_kivi_caches(dst_core)


def _clone_kivi_slice(core: QuantizedKVCache, idx: int) -> QuantizedKVCache:
    cloned = _clone_kivi_empty_like(core)
    if core._dtype is None or core.offset == 0:
        if core._dtype is not None:
            cloned._batch = 1
            cloned._n_kv_heads = int(core._n_kv_heads)
            cloned._head_dim = int(core._head_dim)
            cloned._dtype = core._dtype
        return cloned
    idx_mx = mx.array([int(idx)], dtype=mx.int32)
    _copy_kivi_state(cloned, core)
    _filter_kivi_batch(cloned, idx_mx)
    return cloned


def _shift_kivi_left(core: QuantizedKVCache, n_shift: int) -> None:
    n_s = int(n_shift)
    if n_s <= 0 or core._dtype is None or core.offset == 0:
        return
    if n_s >= core.offset:
        _copy_kivi_state(core, _clone_kivi_empty_like(core))
        return
    if core.n_blocks == 0 and core.sink_len == 0:
        assert core.k_res is not None and core.v_res is not None
        keep = int(core.res_len - n_s)
        k_new = mx.zeros((core._batch, core._n_kv_heads, core.residual_len, core._head_dim), dtype=core._dtype)
        v_new = mx.zeros((core._batch, core._n_kv_heads, core.residual_len, core._head_dim), dtype=core._dtype)
        if keep > 0:
            k_new[:, :, :keep, :] = core.k_res[:, :, n_s : core.res_len, :]
            v_new[:, :, :keep, :] = core.v_res[:, :, n_s : core.res_len, :]
        core.k_res = k_new
        core.v_res = v_new
        core.res_len = keep
        core.offset = keep
        _invalidate_kivi_caches(core)
        return
    k_all, v_all = core.fetch_dequantized()
    rebuilt = _clone_kivi_empty_like(core)
    rebuilt.update(k_all[:, :, n_s:, :], v_all[:, :, n_s:, :])
    _copy_kivi_state(core, rebuilt)


def _roll_tensor_right_by_batch(x: mx.array, shift: mx.array) -> mx.array:
    t_len = int(x.shape[2])
    idx = mx.arange(t_len, dtype=mx.int32)[None, :] - shift.astype(mx.int32)[:, None]
    valid = idx >= 0
    safe_idx = mx.maximum(idx, 0)[:, None, :, None]
    rolled = mx.take_along_axis(x, safe_idx, axis=2)
    return mx.where(valid[:, None, :, None], rolled, mx.zeros((), dtype=x.dtype))


def _roll_kivi_right(core: QuantizedKVCache, right_pad: mx.array) -> None:
    if core._dtype is None or core.offset == 0:
        return
    if core.n_blocks == 0 and core.sink_len == 0:
        assert core.k_res is not None and core.v_res is not None
        r_len = int(core.res_len)
        core.k_res[:, :, :r_len, :] = _roll_tensor_right_by_batch(core.k_res[:, :, :r_len, :], right_pad)
        core.v_res[:, :, :r_len, :] = _roll_tensor_right_by_batch(core.v_res[:, :, :r_len, :], right_pad)
        _invalidate_kivi_caches(core)
        return
    k_all, v_all = core.fetch_dequantized()
    rebuilt = _clone_kivi_empty_like(core)
    rebuilt.update(_roll_tensor_right_by_batch(k_all, right_pad), _roll_tensor_right_by_batch(v_all, right_pad))
    _copy_kivi_state(core, rebuilt)


def _pad_kivi_left_to(
    core: QuantizedKVCache,
    batch_cnt: int,
    h_kv: int,
    head_dim: int,
    dtype: mx.Dtype,
    pad_left: int,
) -> QuantizedKVCache:
    if pad_left == 0:
        return core
    if core._dtype is None or core.offset == 0:
        out = _clone_kivi_empty_like(core)
        z = mx.zeros((batch_cnt, h_kv, pad_left, head_dim), dtype=dtype)
        out.update(z, z)
        return out
    if core.n_blocks == 0 and core.sink_len == 0 and (core.res_len + pad_left) < core.residual_len:
        assert core.k_res is not None and core.v_res is not None
        out = _clone_kivi_empty_like(core)
        _copy_kivi_state(out, core)
        k_buf = mx.zeros((batch_cnt, h_kv, core.residual_len, head_dim), dtype=dtype)
        v_buf = mx.zeros((batch_cnt, h_kv, core.residual_len, head_dim), dtype=dtype)
        k_buf[:, :, pad_left : pad_left + core.res_len, :] = core.k_res[:, :, : core.res_len, :]
        v_buf[:, :, pad_left : pad_left + core.res_len, :] = core.v_res[:, :, : core.res_len, :]
        out.k_res = k_buf
        out.v_res = v_buf
        out.res_len = int(core.res_len + pad_left)
        out.offset = int(core.offset + pad_left)
        _invalidate_kivi_caches(out)
        return out
    k_cur, v_cur = core.fetch_dequantized()
    z = mx.zeros((batch_cnt, h_kv, pad_left, head_dim), dtype=dtype)
    out = _clone_kivi_empty_like(core)
    out.update(mx.concatenate([z, k_cur], axis=2), mx.concatenate([z, v_cur], axis=2))
    return out


def _extend_kivi_caches(
    dst: QuantizedKVCache,
    src: QuantizedKVCache,
    *,
    b_dst: int,
    b_src: int,
) -> None:
    max_len = max(int(dst.offset), int(src.offset))
    if max_len == 0:
        if dst._dtype is not None:
            dst._batch = b_dst + b_src
        return
    ref = dst if dst._dtype is not None else src
    assert ref._dtype is not None
    h_kv = int(ref._n_kv_heads)
    head_dim = int(ref._head_dim)
    dtype = ref._dtype
    c_a = _pad_kivi_left_to(dst, b_dst, h_kv, head_dim, dtype, max_len - int(dst.offset))
    c_b = _pad_kivi_left_to(src, b_src, h_kv, head_dim, dtype, max_len - int(src.offset))
    if c_a.tail_block_len != c_b.tail_block_len:
        if c_a is dst:
            c_a = _clone_kivi_empty_like(dst)
            _copy_kivi_state(c_a, dst)
        if c_b is src:
            c_b = _clone_kivi_empty_like(src)
            _copy_kivi_state(c_b, src)
        c_a._pop_partial_tail_block()
        c_b._pop_partial_tail_block()
    nb = int(c_a.n_blocks)
    n_k_blks = nb * int(c_a._n_k_sub)

    def _cat_blk(a: Optional[mx.array], b: Optional[mx.array], k_axis_blks: int) -> Optional[mx.array]:
        if a is None or b is None:
            return None
        return mx.concatenate([a[:, :, :k_axis_blks, ...], b[:, :, :k_axis_blks, ...]], axis=0)

    dst.offset = int(max_len)
    dst.sink_len = int(c_a.sink_len)
    dst.n_blocks = nb
    dst.tail_block_len = int(c_a.tail_block_len)
    dst.cap_blocks = nb
    dst.res_len = int(c_a.res_len)
    dst._batch = b_dst + b_src
    dst._n_kv_heads = h_kv
    dst._head_dim = head_dim
    dst._top_c = int(c_a._top_c)
    dst._dtype = dtype
    dst._idx_dtype = c_a._idx_dtype

    if nb > 0:
        dst.k_q = _cat_blk(c_a.k_q, c_b.k_q, n_k_blks)
        dst.k_scales = _cat_blk(c_a.k_scales, c_b.k_scales, n_k_blks)
        dst.k_biases = _cat_blk(c_a.k_biases, c_b.k_biases, n_k_blks)
        dst.k_hi_q = _cat_blk(c_a.k_hi_q, c_b.k_hi_q, n_k_blks)
        dst.k_hi_idx = _cat_blk(c_a.k_hi_idx, c_b.k_hi_idx, nb)
        dst.v_q = _cat_blk(c_a.v_q, c_b.v_q, nb)
        dst.v_scales = _cat_blk(c_a.v_scales, c_b.v_scales, nb)
        dst.v_biases = _cat_blk(c_a.v_biases, c_b.v_biases, nb)
    else:
        dst.k_q = dst.k_scales = dst.k_biases = dst.k_hi_q = dst.k_hi_idx = None
        dst.v_q = dst.v_scales = dst.v_biases = None

    dst.k_sink = mx.concatenate([c_a.k_sink, c_b.k_sink], axis=0) if (c_a.k_sink is not None and c_b.k_sink is not None) else None
    dst.v_sink = mx.concatenate([c_a.v_sink, c_b.v_sink], axis=0) if (c_a.v_sink is not None and c_b.v_sink is not None) else None
    dst.k_res = mx.concatenate([c_a.k_res, c_b.k_res], axis=0) if (c_a.k_res is not None and c_b.k_res is not None) else None
    dst.v_res = mx.concatenate([c_a.v_res, c_b.v_res], axis=0) if (c_a.v_res is not None and c_b.v_res is not None) else None
    _invalidate_kivi_caches(dst)


class SharedPrefixKVCache:
    """Multi-request (``B >= 1``) KV cache sharing one immutable read-only compressed prefix.

    Holds a single read-only ``prefix`` (batch size ``1``: ``FermatKIVICache`` or
    ``QuantizedKVCache``) paired with a mutable divergent ``suffix`` KV cache of shape
    ``(B, H_kv, L_suffix, D)``. Supports homogeneous and ragged variable-length suffixes
    via ``left_padding``, ``prepare``/``finalize``, ``filter``, ``extend``, and ``extract``,
    attending over the shared prefix without ``B×`` replication via :func:`merge_flash_lse`.
    """

    def __init__(
        self,
        prefix: FermatKIVICache | QuantizedKVCache,
        suffix: Optional[FermatKIVICache | QuantizedKVCache] = None,
        *,
        batch_size: Optional[int] = None,
        left_padding: Optional[Sequence[int] | mx.array] = None,
        backend: str = "auto",
    ) -> None:
        if batch_size is not None and int(batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        pre_obj, pre_core = _resolve_kivi_pair(prefix)
        if pre_core._batch > 1:
            raise ValueError(
                f"SharedPrefixKVCache requires an immutable batch_size=1 prefix cache, got B={pre_core._batch}"
            )
        if suffix is None:
            suf_obj = _build_matching_kivi_suffix(pre_obj, pre_core)
            _, suf_core = _resolve_kivi_pair(suf_obj)
        else:
            suf_obj, suf_core = _resolve_kivi_pair(suffix)
            if (
                pre_core._dtype is not None
                and suf_core._dtype is not None
                and (pre_core._n_kv_heads != suf_core._n_kv_heads or pre_core._head_dim != suf_core._head_dim)
            ):
                raise ValueError("SharedPrefixKVCache suffix head/dim shape does not match prefix")

        lp_list: Optional[list[int]] = None
        if left_padding is not None:
            lp_list = [int(v) for v in (left_padding.tolist() if isinstance(left_padding, mx.array) else left_padding)]
            if len(lp_list) == 0:
                raise ValueError("left_padding cannot be empty")
            if batch_size is None:
                batch_size = len(lp_list)
            elif len(lp_list) != int(batch_size):
                raise ValueError(f"left_padding length ({len(lp_list)}) must match batch_size ({batch_size})")

        if batch_size is not None and suf_core._dtype is not None and suf_core._batch != int(batch_size):
            raise ValueError(
                f"batch_size ({batch_size}) mismatches initialized suffix batch ({suf_core._batch})"
            )

        self.prefix = pre_obj
        self._prefix_core = pre_core
        self.suffix = suf_obj
        self._suffix_core = suf_core
        self._batch_size: Optional[int] = (
            int(batch_size) if batch_size is not None else (int(suf_core._batch) if suf_core._dtype is not None else None)
        )
        self._left_padding_list: Optional[list[int]] = None
        self._left_padding: Optional[mx.array] = None
        self._right_padding_list: Optional[list[int]] = None
        self._right_padding: Optional[mx.array] = None
        self._suf_merge_info_cache: dict[tuple[int, ...], mx.array] = {}
        self._scale_log2_cache: dict[float, mx.array] = {}
        self._backend: str = str(backend)
        self._set_left_padding(lp_list)

        # Mirror metadata attributes inspected by mlx-lm / mlx_plugin callers.
        self.kivi_bits = int(pre_core.bits)
        self.bits = int(pre_core.bits)
        self.v_bits = int(pre_core.v_bits)
        self.v_quant_mode = str(pre_core.v_quant_mode)
        self.k_group_size = int(pre_core.k_group_size)
        self.k_outlier_ratio = float(pre_core.k_outlier_ratio)
        self.sink_tokens = int(pre_core.sink_tokens)
        self.k_salient_metric = str(pre_core.k_salient_metric)
        self.k_hi_crest_limit = pre_core.k_hi_crest_limit
        self.group_size = int(pre_core.group_size)

    def _set_left_padding(self, lp_list: Optional[list[int]]) -> None:
        if lp_list is not None and any(v != 0 for v in lp_list):
            self._left_padding_list = [int(v) for v in lp_list]
            self._left_padding = mx.array(self._left_padding_list, dtype=mx.int32)
        else:
            self._left_padding_list = None
            self._left_padding = None

    @property
    def prefix_cores(self) -> tuple[QuantizedKVCache, ...]:
        return (self._prefix_core,)

    @property
    def _first_prefix_ref(self) -> QuantizedKVCache:
        for core in self.prefix_cores:
            if core._dtype is not None:
                return core
        return self._suffix_core

    @property
    def v_group_size(self) -> int:
        return self._first_prefix_ref.v_group_size

    @property
    def batch_size(self) -> int:
        if self._suffix_core._dtype is not None:
            return int(self._suffix_core._batch)
        return int(self._batch_size or 1)

    @property
    def prefix_offset(self) -> int:
        return sum(int(c.offset) for c in self.prefix_cores)

    @property
    def suffix_offset(self) -> int:
        return int(self._suffix_core.offset)

    @property
    def total_idx(self) -> int:
        return self.prefix_offset + int(self._suffix_core.offset)

    @property
    def has_ragged_padding(self) -> bool:
        return self._left_padding is not None or self._right_padding is not None

    @property
    def left_padding(self) -> Optional[mx.array]:
        return self._left_padding

    @property
    def suffix_lengths(self) -> list[int]:
        s_off = self.suffix_offset
        if self._left_padding_list is None:
            return [s_off] * self.batch_size
        rp = self._right_padding_list or [0] * len(self._left_padding_list)
        return [max(0, s_off - lp - r_i) for lp, r_i in zip(self._left_padding_list, rp)]

    @property
    def offset(self) -> int | mx.array:
        base = self.total_idx
        if self._left_padding is None:
            return base
        return mx.array(base, dtype=mx.int32) - self._left_padding

    def size(self) -> int:
        return self.total_idx

    def empty(self) -> bool:
        return self.total_idx == 0

    @property
    def prefix_nbytes(self) -> int:
        return sum(int(c.nbytes_used) for c in self.prefix_cores)

    @property
    def suffix_nbytes(self) -> int:
        return int(self._suffix_core.nbytes_used)

    @property
    def nbytes(self) -> int:
        return self.prefix_nbytes + self.suffix_nbytes

    @property
    def nbytes_used(self) -> int:
        return self.nbytes

    @property
    def prefix_nbytes_allocated(self) -> int:
        return sum(int(c.nbytes_allocated) for c in self.prefix_cores)

    @property
    def nbytes_allocated(self) -> int:
        return self.prefix_nbytes_allocated + int(self._suffix_core.nbytes_allocated)

    @property
    def effective_bpw(self) -> float:
        ref = self._first_prefix_ref
        if ref._dtype is None:
            return 0.0
        h_kv = int(ref._n_kv_heads)
        d = int(ref._head_dim)
        b_suf = int(self._suffix_core._batch) if self._suffix_core._dtype is not None else self.batch_size
        tot_elems = 2 * (self.prefix_offset + b_suf * int(self._suffix_core.offset)) * h_kv * d
        if tot_elems <= 0:
            return 0.0
        return float(self.nbytes * 8) / float(tot_elems)

    def compression_stats(self, batch_size: Optional[int] = None) -> dict[str, Any]:
        """Compare shared ``1× prefix + B× suffix`` footprint against unshared FP16/BF16 & KIVI ``B×``."""
        B = int(batch_size) if batch_size is not None else self.batch_size
        ref = self._first_prefix_ref
        if ref._dtype is None:
            return {
                "batch_size": B,
                "prefix_offset": self.prefix_offset,
                "suffix_offset": self.suffix_offset,
                "prefix_bytes": 0,
                "suffix_bytes": 0,
                "total_bytes": 0,
                "unshared_kivi_bytes": 0,
                "unshared_fp16_bytes": 0,
                "savings_vs_unshared_fp16_x": 1.0,
                "savings_vs_unshared_kivi_x": 1.0,
            }
        elem_bytes = 4 if ref._dtype == mx.float32 else 2
        fp_per_tok = 2 * int(ref._n_kv_heads) * int(ref._head_dim) * elem_bytes
        if self._left_padding_list is not None and B == len(self._left_padding_list):
            tot_client_toks = sum(self.prefix_offset + sl for sl in self.suffix_lengths)
        else:
            tot_client_toks = B * self.total_idx
        unshared_fp16 = tot_client_toks * fp_per_tok
        unshared_kivi = B * self.prefix_nbytes + self.suffix_nbytes
        tot = self.nbytes
        return {
            "batch_size": B,
            "prefix_offset": self.prefix_offset,
            "suffix_offset": self.suffix_offset,
            "suffix_lengths": self.suffix_lengths,
            "prefix_bytes": self.prefix_nbytes,
            "suffix_bytes": self.suffix_nbytes,
            "total_bytes": tot,
            "unshared_kivi_bytes": unshared_kivi,
            "unshared_fp16_bytes": unshared_fp16,
            "savings_vs_unshared_fp16_x": (float(unshared_fp16) / float(tot)) if tot > 0 else 1.0,
            "savings_vs_unshared_kivi_x": (float(unshared_kivi) / float(tot)) if tot > 0 else 1.0,
        }

    @property
    def state(self) -> tuple[mx.array, ...]:
        return tuple(self._suffix_core.arrays())

    def prepare(
        self,
        *,
        left_padding: Optional[Sequence[int] | mx.array] = None,
        lengths: Optional[Sequence[int]] = None,
        right_padding: Optional[Sequence[int] | mx.array] = None,
    ) -> None:
        if left_padding is not None:
            if self._suffix_core.offset > 0:
                raise ValueError("Left padding can only be added when suffix SharedPrefixKVCache is empty")
            lp_in = [int(v) for v in (left_padding.tolist() if isinstance(left_padding, mx.array) else left_padding)]
            if self._batch_size is not None and len(lp_in) != self._batch_size:
                raise ValueError(f"left_padding len ({len(lp_in)}) != batch_size ({self._batch_size})")
            self._batch_size = len(lp_in)
            cur = self._left_padding_list or [0] * len(lp_in)
            self._set_left_padding([a + b for a, b in zip(cur, lp_in)])
        if right_padding is not None:
            rp_in = [int(v) for v in (right_padding.tolist() if isinstance(right_padding, mx.array) else right_padding)]
            if any(v > 0 for v in rp_in):
                self._right_padding_list = rp_in
                self._right_padding = mx.array(rp_in, dtype=mx.int32)
            else:
                self._right_padding_list = None
                self._right_padding = None

    def finalize(self) -> None:
        if self._right_padding is None:
            return
        assert self._right_padding_list is not None
        _roll_kivi_right(self._suffix_core, self._right_padding)
        cur = self._left_padding_list or [0] * len(self._right_padding_list)
        self._set_left_padding([a + b for a, b in zip(cur, self._right_padding_list)])
        self._right_padding_list = None
        self._right_padding = None

    def filter(self, batch_indices: Sequence[int] | mx.array) -> None:
        idx_list = [int(i) for i in (batch_indices.tolist() if isinstance(batch_indices, mx.array) else batch_indices)]
        if not idx_list:
            _copy_kivi_state(self._suffix_core, _clone_kivi_empty_like(self._suffix_core))
            self._batch_size = None
            self._set_left_padding(None)
            self._right_padding_list = None
            self._right_padding = None
            return
        idx_mx = mx.array(idx_list, dtype=mx.int32)
        _filter_kivi_batch(self._suffix_core, idx_mx)
        self._batch_size = len(idx_list)
        if self._right_padding_list is not None:
            self._right_padding_list = [self._right_padding_list[i] for i in idx_list]
            self._right_padding = mx.array(self._right_padding_list, dtype=mx.int32)
        if self._left_padding_list is not None:
            new_lp = [self._left_padding_list[i] for i in idx_list]
            min_lp = min(new_lp)
            if min_lp > 0 and (
                (self._suffix_core.n_blocks == 0 and self._suffix_core.sink_len == 0)
                or min_lp >= self._suffix_core.block_step
            ):
                _shift_kivi_left(self._suffix_core, min_lp)
                new_lp = [v - min_lp for v in new_lp]
            self._set_left_padding(new_lp)

    def extend(self, other: "SharedPrefixKVCache") -> None:
        if not isinstance(other, SharedPrefixKVCache):
            raise TypeError(f"Expected SharedPrefixKVCache in extend(), got {type(other).__name__}")
        seg_lens_self = [int(c.offset) for c in self.prefix_cores]
        seg_lens_other = [int(c.offset) for c in other.prefix_cores]
        if seg_lens_self != seg_lens_other:
            raise ValueError(
                f"Cannot extend SharedPrefixKVCache with mismatched prefix lengths ({seg_lens_self} vs {seg_lens_other})"
            )
        b_self = self.batch_size
        b_other = other.batch_size
        s_self = self.suffix_offset
        s_other = other.suffix_offset
        max_suf = max(s_self, s_other)
        pad_self = max_suf - s_self
        pad_other = max_suf - s_other
        _extend_kivi_caches(self._suffix_core, other._suffix_core, b_dst=b_self, b_src=b_other)
        self._batch_size = b_self + b_other
        lp_a = self._left_padding_list or [0] * b_self
        lp_b = other._left_padding_list or [0] * b_other
        self._set_left_padding([v + pad_self for v in lp_a] + [v + pad_other for v in lp_b])
        self._right_padding_list = None
        self._right_padding = None

    def extract(self, idx: int) -> "SharedPrefixKVCache":
        b_cur = self.batch_size
        slot = int(idx)
        if slot < 0 or slot >= b_cur:
            raise IndexError(f"Slot index {idx} out of range for batch_size={b_cur}")
        suf_core = _clone_kivi_slice(self._suffix_core, slot)
        lp = self._left_padding_list[slot] if self._left_padding_list is not None else 0
        if lp > 0:
            _shift_kivi_left(suf_core, lp)
        if isinstance(self.suffix, FermatKIVICache):
            suf_wrap: FermatKIVICache | QuantizedKVCache = _build_matching_kivi_suffix(self.prefix, suf_core)
            _copy_kivi_state(suf_wrap._kivi, suf_core)  # type: ignore[union-attr]
        else:
            suf_wrap = suf_core
        if isinstance(self, ChainedPrefixKVCache):
            return ChainedPrefixKVCache(self.prefixes, suffix=suf_wrap, batch_size=1)
        return SharedPrefixKVCache(self.prefix, suffix=suf_wrap, batch_size=1)

    def clear_slot(self, slot: int) -> None:
        """Mask out batch row ``slot`` in-place without shrinking or reallocating the suffix batch."""
        b_cur = self.batch_size
        idx = int(slot)
        if idx < 0 or idx >= b_cur:
            raise IndexError(f"Slot index {slot} out of range for batch_size={b_cur}")
        lp = list(self._left_padding_list) if self._left_padding_list is not None else [0] * b_cur
        lp[idx] = self.suffix_offset
        self._set_left_padding(lp)
        if self._right_padding_list is not None:
            rp = list(self._right_padding_list)
            rp[idx] = 0
            if any(v > 0 for v in rp):
                self._right_padding_list = rp
                self._right_padding = mx.array(rp, dtype=mx.int32)
            else:
                self._right_padding_list = None
                self._right_padding = None

    def write_slot(self, slot: int, src: "SharedPrefixKVCache") -> None:
        """Overwrite batch row ``slot`` in-place from a ``batch_size=1`` client suffix cache."""
        if not isinstance(src, SharedPrefixKVCache):
            raise TypeError(f"Expected SharedPrefixKVCache in write_slot(), got {type(src).__name__}")
        b_cur = self.batch_size
        idx = int(slot)
        if idx < 0 or idx >= b_cur:
            raise IndexError(f"Slot index {slot} out of range for batch_size={b_cur}")
        if src.batch_size != 1:
            raise ValueError(f"write_slot() requires batch_size=1 src, got B={src.batch_size}")
        if [int(c.offset) for c in self.prefix_cores] != [int(c.offset) for c in src.prefix_cores]:
            raise ValueError("Cannot write_slot() with mismatched shared prefix lengths")

        lp_src = int(src._left_padding_list[0]) if src._left_padding_list is not None else 0
        s_src = int(src.suffix_offset)
        l_valid = max(0, s_src - lp_src)
        if l_valid == 0:
            self.clear_slot(idx)
            return

        dst_core = self._suffix_core
        src_core = src._suffix_core
        assert src_core._dtype is not None
        h_kv = int(src_core._n_kv_heads)
        head_dim = int(src_core._head_dim)
        dtype = src_core._dtype

        s_cur = int(dst_core.offset)
        lp_cur = list(self._left_padding_list) if self._left_padding_list is not None else [0] * b_cur
        if l_valid > s_cur:
            shift_all = l_valid - s_cur
            padded_dst = _pad_kivi_left_to(dst_core, b_cur, h_kv, head_dim, dtype, shift_all)
            _copy_kivi_state(dst_core, padded_dst)
            lp_cur = [v + shift_all for v in lp_cur]
            s_cur = int(dst_core.offset)

        target_lp = s_cur - l_valid
        if src_core.n_blocks == 0 and src_core.sink_len == 0:
            assert src_core.k_res is not None and src_core.v_res is not None
            k_v = src_core.k_res[:, :, lp_src:s_src, :]
            v_v = src_core.v_res[:, :, lp_src:s_src, :]
        else:
            k_all, v_all = src_core.fetch_dequantized()
            k_v = k_all[:, :, lp_src:s_src, :]
            v_v = v_all[:, :, lp_src:s_src, :]

        dst_core._ensure_residual(b_cur, h_kv, head_dim, dtype)
        _invalidate_kivi_caches(dst_core)
        if dst_core.n_blocks == 0 and dst_core.sink_len == 0:
            assert dst_core.k_res is not None and dst_core.v_res is not None
            dst_core.k_res[idx : idx + 1, :, target_lp:s_cur, :] = k_v
            dst_core.v_res[idx : idx + 1, :, target_lp:s_cur, :] = v_v
        else:
            if dst_core.n_blocks > 0 and dst_core.tail_block_len < dst_core.group_size:
                dst_core._pop_partial_tail_block()
            tmp = _clone_kivi_empty_like(dst_core)
            if target_lp > 0:
                z = mx.zeros((1, h_kv, target_lp, head_dim), dtype=dtype)
                tmp.update(mx.concatenate([z, k_v], axis=2), mx.concatenate([z, v_v], axis=2))
            else:
                tmp.update(k_v, v_v)
            _copy_kivi_row_from(dst_core, idx, tmp, 0)

        _invalidate_kivi_caches(dst_core)
        lp_cur[idx] = target_lp
        self._set_left_padding(lp_cur)
        if self._right_padding_list is not None:
            rp = list(self._right_padding_list)
            rp[idx] = 0
            if any(v > 0 for v in rp):
                self._right_padding_list = rp
                self._right_padding = mx.array(rp, dtype=mx.int32)
            else:
                self._right_padding_list = None
                self._right_padding = None

    def copy_slot(self, dst: int, src: int) -> None:
        """Copy batch row ``src`` into row ``dst`` in-place without reallocating suffix batch."""
        b_cur = self.batch_size
        d_idx = int(dst)
        s_idx = int(src)
        if d_idx < 0 or d_idx >= b_cur:
            raise IndexError(f"Destination slot index {dst} out of range for batch_size={b_cur}")
        if s_idx < 0 or s_idx >= b_cur:
            raise IndexError(f"Source slot index {src} out of range for batch_size={b_cur}")
        if d_idx == s_idx:
            return
        core = self._suffix_core
        if core._dtype is not None and core.offset > 0:
            _copy_kivi_row_from(core, d_idx, core, s_idx)
        lp_cur = list(self._left_padding_list) if self._left_padding_list is not None else [0] * b_cur
        lp_cur[d_idx] = lp_cur[s_idx]
        self._set_left_padding(lp_cur)
        if self._right_padding_list is not None:
            rp = list(self._right_padding_list)
            rp[d_idx] = rp[s_idx]
            if any(v > 0 for v in rp):
                self._right_padding_list = rp
                self._right_padding = mx.array(rp, dtype=mx.int32)
            else:
                self._right_padding_list = None
                self._right_padding = None

    def trim_batch(self, new_batch: int) -> None:
        """Trim trailing empty batch rows ``[new_batch:]`` via leading slice without index gather."""
        nb = int(new_batch)
        b_cur = self.batch_size
        if nb < 0 or nb > b_cur:
            raise ValueError(f"trim_batch({new_batch}) out of range for batch_size={b_cur}")
        if nb == b_cur:
            return
        if nb == 0:
            _copy_kivi_state(self._suffix_core, _clone_kivi_empty_like(self._suffix_core))
            self._batch_size = None
            self._set_left_padding(None)
            self._right_padding_list = None
            self._right_padding = None
            return
        _slice_kivi_batch_head(self._suffix_core, nb)
        self._batch_size = nb
        if self._right_padding_list is not None:
            self._right_padding_list = self._right_padding_list[:nb]
            if any(v > 0 for v in self._right_padding_list):
                self._right_padding = mx.array(self._right_padding_list, dtype=mx.int32)
            else:
                self._right_padding_list = None
                self._right_padding = None
        if self._left_padding_list is not None:
            new_lp = self._left_padding_list[:nb]
            min_lp = min(new_lp)
            if min_lp > 0 and (
                (self._suffix_core.n_blocks == 0 and self._suffix_core.sink_len == 0)
                or min_lp >= self._suffix_core.block_step
            ):
                _shift_kivi_left(self._suffix_core, min_lp)
                new_lp = [v - min_lp for v in new_lp]
            self._set_left_padding(new_lp)

    def shift_left_in_place(self, n_shift: int, dormant_slots: Sequence[int] = ()) -> bool:
        """Trim ``n_shift`` shared dead prefix tokens from FP residual without batch reallocation."""
        n_s = int(n_shift)
        core = self._suffix_core
        if n_s <= 0 or core._dtype is None or core.n_blocks != 0 or core.sink_len != 0 or n_s >= core.res_len:
            return False
        assert core.k_res is not None and core.v_res is not None
        _invalidate_kivi_caches(core)
        keep = int(core.res_len - n_s)
        core.k_res[:, :, :keep, :] = core.k_res[:, :, n_s : core.res_len, :]
        core.v_res[:, :, :keep, :] = core.v_res[:, :, n_s : core.res_len, :]
        core.res_len = keep
        core.offset = keep
        _invalidate_kivi_caches(core)
        dormant_set = set(dormant_slots)
        b_cur = self.batch_size
        lp_old = list(self._left_padding_list) if self._left_padding_list is not None else [0] * b_cur
        lp_new = [keep if i in dormant_set else max(0, lp_old[i] - n_s) for i in range(b_cur)]
        self._set_left_padding(lp_new)
        return True

    def is_trimmable(self) -> bool:
        return True

    def flush_residual(self) -> int:
        return self._suffix_core.flush_residual()

    def trim(self, n: int) -> int:
        """Roll back at most ``suffix.offset`` trailing tokens without mutating shared ``prefix``."""
        n_req = int(n)
        if n_req < 0:
            raise ValueError(f"trim count must be non-negative, got {n}")
        n_suf = min(self.suffix_offset, n_req)
        return self._suffix_core.trim(n_suf) if n_suf > 0 else 0

    def rewind(self, n: int) -> int:
        return self.trim(n)

    def truncate(self, n: int) -> int:
        return self.trim(n)

    def make_mask(self, N: int, return_array: bool = False, window_size: Optional[int] = None) -> Any:
        offset = self.total_idx
        has_pad = self.has_ragged_padding
        if N == 1 and not return_array and not has_pad and (window_size is None or offset < window_size):
            return None
        if not return_array and not has_pad and (window_size is None or offset + N <= window_size):
            return "causal"
        l_pre = self.prefix_offset
        rinds = mx.arange(offset + N)
        linds = mx.arange(offset, offset + N) if offset else rinds
        mask = linds[:, None] >= rinds[None, :]
        if window_size is not None:
            mask = mask & (linds[:, None] < rinds[None, :] + window_size)
        if self._right_padding is not None:
            mask = mask & (rinds < mx.expand_dims((offset + N) - self._right_padding, (1, 2, 3)))
        if self._left_padding is not None:
            # Shared prefix keys [0 .. L_pre - 1] remain unconditionally valid; left padding applies to suffix only.
            mask = mask & ((rinds < l_pre) | (rinds >= mx.expand_dims(l_pre + self._left_padding, (1, 2, 3))))
        _register_prefix_batch_mask(mask)
        return mask

    def reserve_blocks(self, needed_blocks: int) -> None:
        self._suffix_core.reserve_blocks(int(needed_blocks))

    def _validate_batch(self, B: int) -> None:
        if self._suffix_core._dtype is not None and B != self._suffix_core._batch:
            raise ValueError(
                f"Batch size {B} does not match SharedPrefixKVCache suffix batch {self._suffix_core._batch}"
            )
        if self._batch_size is not None and B != self._batch_size:
            raise ValueError(
                f"Batch size {B} does not match SharedPrefixKVCache batch_size={self._batch_size}"
            )
        self._batch_size = int(B)

    def _attend_suffix_masked_with_lse(
        self,
        queries: mx.array,
        *,
        scale: Optional[float] = None,
        causal: bool = False,
    ) -> tuple[mx.array, mx.array]:
        B, H_q, L_q, D = queries.shape
        l_suf = int(self._suffix_core.offset)
        if l_suf == 0 or L_q == 0:
            return mx.zeros_like(queries), mx.full((B, H_q, L_q), -float("inf"), dtype=mx.float32)
        sc = float(1.0 / math.sqrt(D)) if scale is None else float(scale)
        k_suf, v_suf = self._suffix_core.fetch_dequantized()
        h_kv = int(k_suf.shape[1])
        gqa_r = H_q // h_kv
        k_gqa = mx.repeat(k_suf, gqa_r, axis=1) if gqa_r > 1 else k_suf
        v_gqa = mx.repeat(v_suf, gqa_r, axis=1) if gqa_r > 1 else v_suf

        rinds = mx.arange(l_suf, dtype=mx.int32)[None, None, None, :]
        valid = mx.ones((B, 1, L_q, l_suf), dtype=mx.bool_)
        if self._left_padding is not None:
            valid = valid & (rinds >= self._left_padding[:, None, None, None])
        if self._right_padding is not None:
            valid = valid & (rinds < (l_suf - self._right_padding)[:, None, None, None])
        if causal and L_q > 1:
            linds = mx.arange(l_suf - L_q, l_suf, dtype=mx.int32)[None, None, :, None]
            valid = valid & (linds >= rinds)

        sc32 = mx.matmul(queries.astype(mx.float32), k_gqa.astype(mx.float32).swapaxes(-1, -2)) * sc
        has_valid = mx.any(valid, axis=-1)
        sc32_masked = mx.where(valid, sc32, mx.array(-1e9, dtype=mx.float32))
        m32 = mx.max(sc32_masked, axis=-1)
        m_safe = mx.where(has_valid, m32, mx.zeros_like(m32))
        p32 = mx.where(valid, mx.exp(sc32_masked - m_safe[..., None]), mx.zeros_like(sc32))
        l32 = mx.sum(p32, axis=-1)
        safe_l = mx.where(has_valid & (l32 > 0.0), l32, mx.ones_like(l32))
        out32 = mx.matmul(p32, v_gqa.astype(mx.float32)) / safe_l[..., None]
        out32 = mx.where(has_valid[..., None], out32, mx.zeros_like(out32))
        lse32 = mx.where(has_valid & (l32 > 0.0), m_safe + mx.log(safe_l), mx.full(m32.shape, -float("inf"), dtype=mx.float32))
        return out32.astype(queries.dtype), lse32

    def _can_fused_suffix_res_merge(self, queries: mx.array, backend: str) -> bool:
        _, _, L_q, D = queries.shape
        return (
            backend in ("metal", "auto")
            and _has_metal()
            and L_q == 1
            and D in (64, 128)
            and self.prefix_offset > 0
            and self._suffix_core.n_blocks == 0
            and self._suffix_core.sink_len == 0
            and self._suffix_core.res_len > 0
            and self._suffix_core._dtype in (mx.float16, mx.bfloat16, mx.float32)
            and self._right_padding is None
        )

    def _run_fused_suffix_res_merge(
        self,
        out_pre: mx.array,
        lse_pre: mx.array,
        queries: mx.array,
        *,
        scale: Optional[float],
        output_lse: bool,
    ) -> tuple[mx.array, Optional[mx.array]]:
        B, H_q, _, D = queries.shape
        work_dtype = self._suffix_core._dtype
        assert work_dtype is not None
        out_dtype = queries.dtype
        BH_q = B * H_q
        h_kv = int(self._suffix_core._n_kv_heads)
        gqa_ratio = H_q // h_kv
        sc = float(1.0 / math.sqrt(D)) if scale is None else float(scale)

        q_w = queries if queries.dtype == work_dtype else queries.astype(work_dtype)
        op_w = out_pre if out_pre.dtype == work_dtype else out_pre.astype(work_dtype)
        lse_w = lse_pre if lse_pre.dtype == mx.float32 else lse_pre.astype(mx.float32)

        assert self._suffix_core.k_res is not None and self._suffix_core.v_res is not None
        res_flat = self._suffix_core._res_flat_cache
        if res_flat is None:
            res_flat = (self._suffix_core.k_res.reshape(-1), self._suffix_core.v_res.reshape(-1))
            self._suffix_core._res_flat_cache = res_flat
        kres_flat, vres_flat = res_flat

        has_mask = self._left_padding is not None
        if has_mask:
            lp_buf = self._left_padding
            assert lp_buf is not None
        else:
            lp_buf = _get_kivi_dummy_i32()

        info_key = (int(self._suffix_core.res_len), int(self._suffix_core.residual_len), gqa_ratio, H_q, 0)
        info_arr = self._suf_merge_info_cache.get(info_key)
        if info_arr is None:
            if len(self._suf_merge_info_cache) > 64:
                self._suf_merge_info_cache.clear()
            info_arr = mx.array(list(info_key), dtype=mx.uint32)
            self._suf_merge_info_cache[info_key] = info_arr

        scale_arr = self._scale_log2_cache.get(sc)
        if scale_arr is None:
            scale_arr = mx.array([sc * 1.4426950408889634], dtype=mx.float32)
            self._scale_log2_cache[sc] = scale_arr

        dt_tag = "fp16" if work_dtype == mx.float16 else ("bf16" if work_dtype == mx.bfloat16 else "fp32")
        k_suf_m = _get_suffix_res_merge_kernel(D, dtype_tag=dt_tag, has_mask=has_mask, output_lse=output_lse)
        inputs = [
            op_w.reshape(BH_q * D),
            lse_w.reshape(BH_q),
            q_w.reshape(BH_q * D),
            kres_flat,
            vres_flat,
            lp_buf,
            info_arr,
            scale_arr,
        ]
        if output_lse:
            out_flat, lse_flat = k_suf_m(
                inputs=inputs,
                template=[("T", work_dtype)],
                output_shapes=[(BH_q * D,), (BH_q,)],
                output_dtypes=[work_dtype, mx.float32],
                grid=(32, BH_q, 1),
                threadgroup=(32, 1, 1),
            )
            out = out_flat.reshape(B, H_q, 1, D)
            return (out.astype(out_dtype) if out.dtype != out_dtype else out), lse_flat.reshape(B, H_q, 1)
        (out_flat,) = k_suf_m(
            inputs=inputs,
            template=[("T", work_dtype)],
            output_shapes=[(BH_q * D,)],
            output_dtypes=[work_dtype],
            grid=(32, BH_q, 1),
            threadgroup=(32, 1, 1),
        )
        out = out_flat.reshape(B, H_q, 1, D)
        return (out.astype(out_dtype) if out.dtype != out_dtype else out), None

    def _attend_single_core(
        self,
        core: QuantizedKVCache,
        queries: mx.array,
        *,
        scale: Optional[float] = None,
        backend: str = "metal",
        gqa_packed: bool = True,
        n_splits: Optional[int] = None,
        autotune_splits: bool = True,
    ) -> tuple[mx.array, mx.array]:
        """Attend read-only over one immutable ``(1, H_kv, L_seg, D)`` prefix segment."""
        B, H_q, L_q, D = queries.shape
        if core.offset == 0 or core._dtype is None or L_q == 0:
            return mx.zeros_like(queries), mx.full((B, H_q, L_q), -float("inf"), dtype=mx.float32)
        if B == 1:
            return core.attend_with_lse(
                queries,
                scale=scale,
                gqa_packed=gqa_packed,
                n_splits=n_splits,
                autotune_splits=autotune_splits,
                backend=backend,
                causal=False,
            )
        if L_q == 1 and backend in ("metal", "auto") and _has_metal() and D in (64, 128):
            return core.attend_with_lse(
                queries,
                scale=scale,
                gqa_packed=gqa_packed,
                n_splits=n_splits,
                autotune_splits=autotune_splits,
                backend=backend,
                causal=False,
                shared_prefix_batch=True,
            )
        # Fallback / multi-token suffix prefill: fold batch queries into sequence axis over B=1 prefix.
        q_packed = queries.transpose(1, 0, 2, 3).reshape(1, H_q, B * L_q, D)
        out_p, lse_p = core.attend_with_lse(
            q_packed,
            scale=scale,
            gqa_packed=gqa_packed,
            n_splits=n_splits,
            autotune_splits=autotune_splits,
            backend=backend,
            causal=False,
        )
        out = out_p.reshape(H_q, B, L_q, D).transpose(1, 0, 2, 3)
        lse = lse_p.reshape(H_q, B, L_q).transpose(1, 0, 2)
        return out, lse

    def attend_prefix(
        self,
        queries: mx.array,
        *,
        scale: Optional[float] = None,
        backend: Optional[str] = None,
        gqa_packed: bool = True,
        n_splits: Optional[int] = None,
        autotune_splits: bool = True,
    ) -> tuple[mx.array, mx.array]:
        """Attend read-only over ``(1, H_kv, L_prefix, D)`` without replicating prefix ``B×``."""
        eff_backend = self._backend if backend is None else backend
        return self._attend_single_core(
            self._prefix_core,
            queries,
            scale=scale,
            backend=eff_backend,
            gqa_packed=gqa_packed,
            n_splits=n_splits,
            autotune_splits=autotune_splits,
        )

    def attend_with_lse(
        self,
        queries: mx.array,
        scale: Optional[float] = None,
        gqa_packed: bool = True,
        n_splits: Optional[int] = None,
        autotune_splits: bool = True,
        *,
        backend: Optional[str] = None,
        causal: bool = False,
    ) -> tuple[mx.array, mx.array]:
        eff_backend = self._backend if backend is None else backend
        B = int(queries.shape[0])
        self._validate_batch(B)
        has_mask = self.has_ragged_padding
        if self.prefix_offset == 0:
            if has_mask:
                return self._attend_suffix_masked_with_lse(queries, scale=scale, causal=causal)
            return self._suffix_core.attend_with_lse(
                queries,
                scale=scale,
                gqa_packed=gqa_packed,
                n_splits=n_splits,
                autotune_splits=autotune_splits,
                backend=eff_backend,
                causal=causal,
            )
        if self._suffix_core.offset == 0:
            return self.attend_prefix(
                queries,
                scale=scale,
                backend=eff_backend,
                gqa_packed=gqa_packed,
                n_splits=n_splits,
                autotune_splits=autotune_splits,
            )
        out_pre, lse_pre = self.attend_prefix(
            queries,
            scale=scale,
            backend=eff_backend,
            gqa_packed=gqa_packed,
            n_splits=n_splits,
            autotune_splits=autotune_splits,
        )
        if self._can_fused_suffix_res_merge(queries, eff_backend):
            out_m, lse_m = self._run_fused_suffix_res_merge(out_pre, lse_pre, queries, scale=scale, output_lse=True)
            assert lse_m is not None
            return out_m, lse_m
        if has_mask:
            out_suf, lse_suf = self._attend_suffix_masked_with_lse(queries, scale=scale, causal=causal)
        else:
            out_suf, lse_suf = self._suffix_core.attend_with_lse(
                queries,
                scale=scale,
                gqa_packed=gqa_packed,
                n_splits=n_splits,
                autotune_splits=autotune_splits,
                backend=eff_backend,
                causal=causal,
            )
        return merge_flash_lse(out_pre, lse_pre, out_suf, lse_suf, out_dtype=queries.dtype, backend=eff_backend)

    def decode_attention(
        self,
        queries: mx.array,
        keys_new: Optional[mx.array] = None,
        values_new: Optional[mx.array] = None,
        scale: Optional[float] = None,
        backend: Optional[str] = None,
        gqa_packed: bool = True,
        n_splits: Optional[int] = None,
        autotune_splits: bool = True,
    ) -> mx.array:
        eff_backend = self._backend if backend is None else backend
        B, _, L_q, _ = queries.shape
        self._validate_batch(int(B))
        if keys_new is not None and values_new is not None and int(keys_new.shape[2]) > 0:
            if int(keys_new.shape[0]) != int(B) or int(values_new.shape[0]) != int(B):
                raise ValueError(
                    f"keys_new/values_new batch ({keys_new.shape[0]}) must match queries batch ({B})"
                )
            self._suffix_core.update(keys_new, values_new)
        if self.total_idx == 0:
            raise RuntimeError("SharedPrefixKVCache has zero tokens; cannot decode attention")
        has_mask = self.has_ragged_padding
        causal_suf = int(L_q) > 1
        if self.prefix_offset == 0:
            if has_mask:
                out_m, _ = self._attend_suffix_masked_with_lse(queries, scale=scale, causal=causal_suf)
                return out_m
            return self._suffix_core.decode_attention(
                queries,
                None,
                None,
                scale=scale,
                backend=eff_backend,
                gqa_packed=gqa_packed,
                n_splits=n_splits,
                autotune_splits=autotune_splits,
            )
        if self._suffix_core.offset == 0:
            out_pre, _ = self.attend_prefix(
                queries,
                scale=scale,
                backend=eff_backend,
                gqa_packed=gqa_packed,
                n_splits=n_splits,
                autotune_splits=autotune_splits,
            )
            return out_pre
        out_pre, lse_pre = self.attend_prefix(
            queries,
            scale=scale,
            backend=eff_backend,
            gqa_packed=gqa_packed,
            n_splits=n_splits,
            autotune_splits=autotune_splits,
        )
        if self._can_fused_suffix_res_merge(queries, eff_backend):
            out_m, _ = self._run_fused_suffix_res_merge(out_pre, lse_pre, queries, scale=scale, output_lse=False)
            return out_m
        if has_mask:
            out_suf, lse_suf = self._attend_suffix_masked_with_lse(queries, scale=scale, causal=causal_suf)
        else:
            out_suf, lse_suf = self._suffix_core.attend_with_lse(
                queries,
                scale=scale,
                gqa_packed=gqa_packed,
                n_splits=n_splits,
                autotune_splits=autotune_splits,
                backend=eff_backend,
                causal=causal_suf,
            )
        out, _ = merge_flash_lse(out_pre, lse_pre, out_suf, lse_suf, out_dtype=queries.dtype, backend=eff_backend)
        return out

    def _fetch_prefix_dequantized(self) -> tuple[mx.array, mx.array]:
        return self._prefix_core.fetch_dequantized()

    def fetch_dequantized(self) -> tuple[mx.array, mx.array]:
        if self.total_idx == 0:
            raise RuntimeError("Cannot fetch from an empty SharedPrefixKVCache")
        if self.prefix_offset == 0:
            return self._suffix_core.fetch_dequantized()
        k_pre, v_pre = self._fetch_prefix_dequantized()
        target_b = self.batch_size
        if target_b > 1:
            h_kv, l_pre, d = int(k_pre.shape[1]), int(k_pre.shape[2]), int(k_pre.shape[3])
            k_pre = mx.broadcast_to(k_pre, (target_b, h_kv, l_pre, d))
            v_pre = mx.broadcast_to(v_pre, (target_b, h_kv, l_pre, d))
        if self._suffix_core.offset == 0:
            return k_pre, v_pre
        k_suf, v_suf = self._suffix_core.fetch_dequantized()
        if k_pre.dtype != k_suf.dtype:
            k_pre = k_pre.astype(k_suf.dtype)
            v_pre = v_pre.astype(v_suf.dtype)
        return mx.concatenate([k_pre, k_suf], axis=2), mx.concatenate([v_pre, v_suf], axis=2)

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        B = int(keys.shape[0])
        self._validate_batch(B)
        L_new = int(keys.shape[2])
        if self.prefix_offset == 0:
            return self._suffix_core.update_and_fetch(keys, values)
        k_pre, v_pre = self._fetch_prefix_dequantized()
        if B > 1:
            h_kv, l_pre, d = int(k_pre.shape[1]), int(k_pre.shape[2]), int(k_pre.shape[3])
            k_pre = mx.broadcast_to(k_pre, (B, h_kv, l_pre, d))
            v_pre = mx.broadcast_to(v_pre, (B, h_kv, l_pre, d))
        if L_new > 1:
            if self._suffix_core.offset == 0:
                self._suffix_core.update(keys, values)
                k_tail, v_tail = keys, values
            else:
                k_suf_p, v_suf_p = self._suffix_core.fetch_dequantized()
                self._suffix_core.update(keys, values)
                k_tail = mx.concatenate([k_suf_p, keys.astype(k_suf_p.dtype)], axis=2)
                v_tail = mx.concatenate([v_suf_p, values.astype(v_suf_p.dtype)], axis=2)
            if k_pre.dtype != k_tail.dtype:
                k_pre = k_pre.astype(k_tail.dtype)
                v_pre = v_pre.astype(v_tail.dtype)
            return mx.concatenate([k_pre, k_tail], axis=2), mx.concatenate([v_pre, v_tail], axis=2)
        self._suffix_core.update(keys, values)
        k_suf, v_suf = self._suffix_core.fetch_dequantized()
        if k_pre.dtype != k_suf.dtype:
            k_pre = k_pre.astype(k_suf.dtype)
            v_pre = v_pre.astype(v_suf.dtype)
        return mx.concatenate([k_pre, k_suf], axis=2), mx.concatenate([v_pre, v_suf], axis=2)


class ChainedPrefixKVCache(SharedPrefixKVCache):
    """Two- or multi-level radix-prefix cache (e.g. ``[system_prefix, doc_prefix]`` + ``suffix``).

    Shares multiple immutable ``batch_size=1`` KIVI segments strictly ``1×`` in RAM and merges
    their read-only attentions sequentially via :func:`merge_flash_lse` before merging the
    private ``(B, H_kv, L_suffix, D)`` suffix tail (using the single-warp fused Metal kernel for
    ``L_q == 1`` decode or pure-MLX online softmax otherwise).
    """

    def __init__(
        self,
        prefixes: Sequence[FermatKIVICache | QuantizedKVCache],
        suffix: Optional[FermatKIVICache | QuantizedKVCache] = None,
        *,
        batch_size: Optional[int] = None,
        left_padding: Optional[Sequence[int] | mx.array] = None,
        backend: str = "auto",
    ) -> None:
        if not prefixes:
            raise ValueError("ChainedPrefixKVCache requires at least one prefix cache segment")
        wraps: list[FermatKIVICache | QuantizedKVCache] = []
        cores: list[QuantizedKVCache] = []
        for seg in prefixes:
            obj, core = _resolve_kivi_pair(seg)
            if core._batch > 1:
                raise ValueError(
                    f"ChainedPrefixKVCache requires batch_size=1 prefix segments, got B={core._batch}"
                )
            wraps.append(obj)
            cores.append(core)
        inited = [c for c in cores if c._dtype is not None]
        if len(inited) > 1:
            h0, d0 = int(inited[0]._n_kv_heads), int(inited[0]._head_dim)
            for c in inited[1:]:
                if int(c._n_kv_heads) != h0 or int(c._head_dim) != d0:
                    raise ValueError(
                        "ChainedPrefixKVCache prefix segments must share identical (n_kv_heads, head_dim)"
                    )
        self.prefixes: tuple[FermatKIVICache | QuantizedKVCache, ...] = tuple(wraps)
        self._prefix_cores: tuple[QuantizedKVCache, ...] = tuple(cores)
        ref_idx = next((i for i, c in enumerate(cores) if c._dtype is not None), 0)
        super().__init__(
            wraps[ref_idx],
            suffix=suffix,
            batch_size=batch_size,
            left_padding=left_padding,
            backend=backend,
        )
        self.prefix = wraps[0]
        self._prefix_core = cores[0]

    @property
    def prefix_cores(self) -> tuple[QuantizedKVCache, ...]:
        return self._prefix_cores

    def attend_prefix(
        self,
        queries: mx.array,
        *,
        scale: Optional[float] = None,
        backend: Optional[str] = None,
        gqa_packed: bool = True,
        n_splits: Optional[int] = None,
        autotune_splits: bool = True,
    ) -> tuple[mx.array, mx.array]:
        eff_backend = self._backend if backend is None else backend
        B, H_q, L_q, _ = queries.shape
        if self.prefix_offset == 0 or L_q == 0:
            return mx.zeros_like(queries), mx.full((B, H_q, L_q), -float("inf"), dtype=mx.float32)
        acc_out: Optional[mx.array] = None
        acc_lse: Optional[mx.array] = None
        for seg in self._prefix_cores:
            if seg.offset == 0 or seg._dtype is None:
                continue
            out_s, lse_s = self._attend_single_core(
                seg,
                queries,
                scale=scale,
                backend=eff_backend,
                gqa_packed=gqa_packed,
                n_splits=n_splits,
                autotune_splits=autotune_splits,
            )
            if acc_out is None:
                acc_out, acc_lse = out_s, lse_s
            else:
                assert acc_lse is not None
                acc_out, acc_lse = merge_flash_lse(
                    acc_out,
                    acc_lse,
                    out_s,
                    lse_s,
                    out_dtype=queries.dtype,
                    backend=eff_backend,
                )
        if acc_out is None or acc_lse is None:
            return mx.zeros_like(queries), mx.full((B, H_q, L_q), -float("inf"), dtype=mx.float32)
        return acc_out, acc_lse

    def _fetch_prefix_dequantized(self) -> tuple[mx.array, mx.array]:
        parts_k: list[mx.array] = []
        parts_v: list[mx.array] = []
        for seg in self._prefix_cores:
            if seg.offset > 0 and seg._dtype is not None:
                k_s, v_s = seg.fetch_dequantized()
                parts_k.append(k_s)
                parts_v.append(v_s)
        if not parts_k:
            raise RuntimeError("Cannot fetch prefix from empty ChainedPrefixKVCache segments")
        if len(parts_k) == 1:
            return parts_k[0], parts_v[0]
        tgt_dt = parts_k[0].dtype
        k_norm = [p if p.dtype == tgt_dt else p.astype(tgt_dt) for p in parts_k]
        v_norm = [p if p.dtype == tgt_dt else p.astype(tgt_dt) for p in parts_v]
        return mx.concatenate(k_norm, axis=2), mx.concatenate(v_norm, axis=2)


def split_kivi_cache_segment(
    segment: FermatKIVICache | QuantizedKVCache,
    split_index: int,
    *,
    flush_residual: bool = True,
) -> tuple[FermatKIVICache | QuantizedKVCache, FermatKIVICache | QuantizedKVCache]:
    """Split a ``batch_size=1`` KIVI cache segment cleanly at ``0 < split_index < segment.offset``.

    Returns ``(left, right)`` flush-aligned segments whose concatenated KV content preserves
    ``segment`` (``left.offset == split_index``, ``right.offset == segment.offset - split_index``)
    without mutating ``segment``. ``left`` preserves ``segment.sink_tokens`` while ``right`` sets
    ``sink_tokens=0`` so radix split branches share common prefix nodes cleanly.
    """
    wrap, core = _resolve_kivi_pair(segment)
    if core._batch > 1:
        raise ValueError(f"split_kivi_cache_segment requires a B=1 prefix segment, got B={core._batch}")
    total_len = int(core.offset)
    idx = int(split_index)
    if idx <= 0 or idx >= total_len:
        raise ValueError(f"split_index ({split_index}) must satisfy 0 < split_index < {total_len}")
    k_fp, v_fp = core.fetch_dequantized()

    def _make_side(sink_t: int) -> FermatKIVICache | QuantizedKVCache:
        kw = dict(
            bits=int(core.bits),
            group_size=int(core.group_size),
            residual_len=int(core.residual_len),
            block_step=int(core.block_step),
            k_group_size=int(core.k_group_size),
            k_outlier_ratio=float(core.k_outlier_ratio),
            sink_tokens=int(sink_t),
            k_salient_metric=str(core.k_salient_metric),
            k_hi_crest_limit=core.k_hi_crest_limit,
            v_group_size=(core._v_group_size_explicit if core.v_quant_mode == "rht_lm" else int(core.v_group_size)),
            v_bits=int(core.v_bits),
            v_quant_mode=str(core.v_quant_mode),
        )
        return FermatKIVICache(**kw) if isinstance(wrap, FermatKIVICache) else QuantizedKVCache(**kw)

    left = _make_side(int(core.sink_tokens))
    right = _make_side(0)
    _, left_core = _resolve_kivi_pair(left)
    _, right_core = _resolve_kivi_pair(right)
    left_core.update(k_fp[:, :, :idx, :], v_fp[:, :, :idx, :])
    right_core.update(k_fp[:, :, idx:total_len, :], v_fp[:, :, idx:total_len, :])
    if flush_residual:
        left_core.flush_residual()
        right_core.flush_residual()
    arrs = list(left_core.arrays()) + list(right_core.arrays())
    if arrs:
        mx.eval(*arrs)
    return left, right


def _patch_kivi_fused_decode(attn: nn.Module) -> None:
    """Idempotently enable zero-materialization Metal KIVI L_q=1 decode on Attention classes."""
    if not _is_fused_decode_safe_kv(attn, _attn_head_dim_kv(attn)):
        return
    cls = type(attn)
    if getattr(cls, "_fermat_kivi_patched", False):
        return
    orig_call = cls.__call__

    def _kivi_call(
        self_attn: Any,
        x: mx.array,
        mask: Optional[Any] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        win_sz = getattr(self_attn, "window_size", getattr(self_attn, "sliding_window", None))
        is_shared = isinstance(cache, SharedPrefixKVCache)
        is_causal_or_none = (
            mask is None
            or (isinstance(mask, str) and mask == "causal")
            or (is_shared and _is_registered_prefix_mask(mask))
        )
        cache_idx = cache.size() if is_shared else getattr(cache, "offset", 0)
        if (
            isinstance(cache, (FermatKIVICache, SharedPrefixKVCache))
            and x.ndim == 3
            and (x.shape[1] == 1 or (x.shape[1] > 1 and cache_idx > 0))
            and is_causal_or_none
            and (win_sz is None or cache_idx + int(x.shape[1]) <= int(win_sz))
            and getattr(self_attn, "sinks", None) is None
        ):
            B, L, _ = x.shape
            n_heads = int(self_attn.n_heads)
            n_kv_heads = int(self_attn.n_kv_heads)
            queries = self_attn.q_proj(x)
            keys = self_attn.k_proj(x)
            values = self_attn.v_proj(x).reshape(B, L, n_kv_heads, -1).transpose(0, 2, 1, 3)
            q_norm = getattr(self_attn, "q_norm", None) or getattr(self_attn, "q_layernorm", None)
            k_norm = getattr(self_attn, "k_norm", None) or getattr(self_attn, "k_layernorm", None)
            if q_norm is not None:
                qw = getattr(q_norm, "weight", None)
                if qw is not None and int(qw.shape[0]) == int(queries.shape[-1]) and n_heads > 1:
                    queries = q_norm(queries)
                    q_norm = None
            if k_norm is not None:
                kw = getattr(k_norm, "weight", None)
                if kw is not None and int(kw.shape[0]) == int(keys.shape[-1]) and n_kv_heads > 1:
                    keys = k_norm(keys)
                    k_norm = None
            queries = queries.reshape(B, L, n_heads, -1).transpose(0, 2, 1, 3)
            keys = keys.reshape(B, L, n_kv_heads, -1).transpose(0, 2, 1, 3)
            if q_norm is not None:
                queries = q_norm(queries)
            if k_norm is not None:
                keys = k_norm(keys)
            D = int(queries.shape[-1])
            if D in (64, 128):
                rope = getattr(self_attn, "rope", None)
                if rope is not None:
                    queries = rope(queries, offset=cache.offset)
                    keys = rope(keys, offset=cache.offset)
                output = cache.decode_attention(
                    queries,
                    keys,
                    values,
                    scale=self_attn.scale,
                    backend=getattr(cache, "_backend", "auto"),
                )
                output = output.reshape(1, 1, -1) if (B == 1 and L == 1) else output.transpose(0, 2, 1, 3).reshape(B, L, -1)
                out_proj = getattr(self_attn, "o_proj", None) or getattr(self_attn, "out_proj", None)
                return out_proj(output)
        return orig_call(self_attn, x, mask=mask, cache=cache)

    cls._fermat_orig_call = orig_call  # type: ignore[attr-defined]
    cls.__call__ = _kivi_call  # type: ignore[method-assign]
    cls._fermat_kivi_patched = True  # type: ignore[attr-defined]


_NON_FULL_LAYER_TYPES = frozenset(
    {
        "sliding_attention",
        "sliding_window",
        "local",
        "local_attention",
        "chunked_attention",
        "linear_attention",
        "linear",
        "attention_linear",
        "mamba",
        "mamba2",
        "ssm",
        "conv",
        "short_conv",
        "recurrent",
        "deltanet",
        "gated_deltanet",
        "kda",
        "kimi_delta",
        "gla",
    }
)
_NON_FULL_CACHE_CLASSES = frozenset(
    {
        "RotatingKVCache",
        "ArraysCache",
        "MambaCache",
        "ChunkedKVCache",
        "CacheList",
        "BatchRotatingKVCache",
    }
)
_RECURRENT_ATTN_TOKENS = (
    "linearattention",
    "gatedlinear",
    "deltanet",
    "mamba",
    "shortconv",
    "ssm",
    "gla",
)


def _resolve_decoder_backbone(model: Any) -> tuple[Any, Any, Optional[Any], Any]:
    """Locate ``(backbone, layers, embed_tokens, args)`` across dense, MoE, hybrid, and VLM wrappers."""
    lm = getattr(model, "language_model", None)
    inner = getattr(model, "model", None)
    lm_inner = getattr(lm, "model", None) if lm is not None else None
    candidates = [c for c in (inner, lm_inner, lm, getattr(model, "backbone", None), model) if c is not None]
    for holder in candidates:
        layers = getattr(holder, "layers", None)
        if layers is not None and len(layers) > 0:
            emb = getattr(holder, "embed_tokens", getattr(holder, "word_embeddings", None))
            args = getattr(holder, "args", getattr(lm, "args", getattr(model, "args", None)))
            return holder, layers, emb, args
    return model, None, None, getattr(model, "args", None)


def _find_layer_attn(layer: Any) -> Optional[Any]:
    for attr in ("self_attn", "attention", "attn"):
        mod = getattr(layer, attr, None)
        if mod is not None:
            return mod
    return None


def _attn_head_dim_kv(attn: Any) -> Optional[int]:
    if attn is None:
        return None
    hd = getattr(attn, "head_dim", getattr(attn, "kv_head_dim", None))
    if isinstance(hd, int) and not isinstance(hd, bool) and hd > 0:
        return int(hd)
    n_kv = getattr(attn, "n_kv_heads", getattr(attn, "num_key_value_heads", None))
    k_proj = getattr(attn, "k_proj", None)
    if isinstance(n_kv, int) and n_kv > 0 and k_proj is not None and hasattr(k_proj, "weight"):
        out = int(k_proj.weight.shape[0])
        if out > 0 and out % n_kv == 0:
            return out // n_kv
    return None


def _is_fused_decode_safe_kv(attn: Any, head_dim: Optional[int]) -> bool:
    required = ("q_proj", "k_proj", "v_proj", "n_heads", "n_kv_heads", "scale")
    if attn is None or not all(getattr(attn, a, None) is not None for a in required):
        return False
    if getattr(attn, "o_proj", None) is None and getattr(attn, "out_proj", None) is None:
        return False
    if head_dim not in (64, 128):
        return False
    if getattr(attn, "use_rope", None) is False and getattr(attn, "rope", None) is not None:
        return False
    for a in (
        "sinks",
        "attn_logit_softcapping",
        "logit_softcap",
        "softcap",
        "q_gate",
        "g_proj",
        "gate_proj",
        "output_gate",
        "use_qk_norm",
        "qk_layernorm",
    ):
        if getattr(attn, a, None) is not None:
            return False
    n_heads = getattr(attn, "n_heads", None)
    n_kv_heads = getattr(attn, "n_kv_heads", None)
    for norm_name in ("q_norm", "k_norm", "q_layernorm", "k_layernorm"):
        norm = getattr(attn, norm_name, None)
        if norm is not None:
            w = getattr(norm, "weight", None)
            w_shape = getattr(w, "shape", None) if w is not None else None
            if not (isinstance(w_shape, tuple) and len(w_shape) == 1):
                return False
            width = int(w_shape[0])
            exp_heads = n_heads if norm_name.startswith("q_") else n_kv_heads
            if width != int(head_dim) and not (isinstance(exp_heads, int) and width == int(exp_heads) * int(head_dim)):
                return False
    q_proj = getattr(attn, "q_proj", None)
    if isinstance(n_heads, int) and q_proj is not None and hasattr(q_proj, "weight"):
        if int(q_proj.weight.shape[0]) != int(n_heads) * int(head_dim):
            return False
    return True


def _resolve_model_ref_cache(model: Any) -> Optional[list[Any]]:
    for cand in (model, getattr(model, "language_model", None), getattr(model, "model", None)):
        mc = getattr(cand, "make_cache", None) if cand is not None else None
        if callable(mc):
            try:
                return list(mc())
            except Exception:
                pass
    try:
        from mlx_lm.models.cache import make_prompt_cache

        if hasattr(model, "layers") or hasattr(getattr(model, "model", None), "layers") or hasattr(
            getattr(model, "language_model", None), "layers"
        ):
            return list(make_prompt_cache(model))
    except Exception:
        pass
    return None


def _is_full_attention_layer_kv(layer: Any, ref_entry: Any = None, head_dim: Optional[int] = None) -> bool:
    if ref_entry is not None:
        if type(ref_entry).__name__ in _NON_FULL_CACHE_CLASSES:
            return False
    if getattr(layer, "is_linear", False) is True:
        return False
    if getattr(layer, "is_attention_layer", True) is False:
        return False
    lt = getattr(layer, "layer_type", None)
    if isinstance(lt, str) and lt.lower() in _NON_FULL_LAYER_TYPES:
        return False
    attn = _find_layer_attn(layer)
    if attn is None:
        return False
    if any(tok in type(attn).__name__.lower() for tok in _RECURRENT_ATTN_TOKENS):
        return False
    if any(getattr(attn, a, None) is not None for a in ("kv_a_proj_with_mqa", "kv_lora_rank", "kv_b_proj")) and (
        getattr(attn, "v_proj", None) is None
    ):
        return False
    for holder in (layer, attn):
        if getattr(holder, "use_sliding", False) is True or getattr(holder, "is_sliding", False) is True:
            return False
        if getattr(holder, "is_global", None) is False:
            return False
    if head_dim is not None and head_dim % 64 != 0:
        return False
    return True


def _adapt_kvtuner_cfg_for_head_dim(cfg: dict[str, Any], head_dim: Optional[int]) -> dict[str, Any]:
    out = dict(cfg)
    if (
        out.get("v_quant_mode", "affine") == "rht_lm"
        and head_dim is not None
        and head_dim not in (64, 128)
        and head_dim % 64 == 0
    ):
        out["v_quant_mode"] = "affine"
        out["v_bits"] = max(2, int(out.get("v_bits", 2)))
        out["v_group_size"] = 64
    return out


def make_kivi_prompt_cache(
    model: nn.Module,
    bits: int = 4,
    k_group_size: int = 64,
    k_outlier_ratio: Optional[float] = None,
    attach_fused_decode: bool = True,
    sink_tokens: int = 4,
    k_salient_metric: str = "var",
    k_hi_crest_limit: Optional[float] = 6.5,
    v_group_size: Optional[int] = None,
    v_bits: Optional[int] = None,
    v_quant_mode: str = "affine",
) -> list[FermatKIVICache]:
    """Construct a per-layer ``FermatKIVICache`` list compatible with ``mlx_lm.stream_generate``.

    Args:
        model: Target LLM exposing ``.layers`` or ``.model.layers``.
        bits: Key quantization bit-width (``2`` or ``4``).
        k_group_size: Per-channel Key block length along sequence (``16``, ``32``, or ``64``).
        k_outlier_ratio: Fraction of salient Key channels promoted to 4-bit at ``bits=2``
            (``None`` defaults to ``0.625`` -> ~3.16 bpw; ``0.0`` enables pure 2-bit KV).
        attach_fused_decode: Patch attention layers for zero-materialization ``L_q == 1`` decode.
        sink_tokens: Number of leading attention-sink tokens retained in full KV precision.
        k_salient_metric: Key channel promotion metric (``"var"``, ``"var_range"``, or ``"rms"``).
        k_hi_crest_limit: Optional crest-ratio guard preventing 4-bit outlier clipping on sparse spikes.
        v_group_size: Value quantization group width along head_dim (``64`` default, ``32``, or ``128``).
        v_bits: Optional independent Value bit-width (``2``, ``3``, or ``4`` for ``"affine"``;
            ``1``, ``2``, ``3``, or ``4`` for ``"rht_lm"``; defaults to ``bits``).
        v_quant_mode: Value quantizer backend (``"affine"`` for KIVI group-affine, or
            ``"rht_lm"`` for orthogonal Hadamard + Beta(D/2) Lloyd-Max).
    """
    _, layers, _, _ = _resolve_decoder_backbone(model)
    if layers is None:
        raise ValueError("Model must expose `.layers` or `.model.layers` to construct KIVI prompt cache")
    n_layers = len(layers)
    resolved_ref = _resolve_model_ref_cache(model)
    if resolved_ref is not None and len(resolved_ref) != n_layers:
        resolved_ref = None
    layer_attns = [_find_layer_attn(layers[i]) for i in range(n_layers)]
    layer_hds = [_attn_head_dim_kv(layer_attns[i]) for i in range(n_layers)]
    comp_mask = [
        _is_full_attention_layer_kv(
            layers[i],
            resolved_ref[i] if resolved_ref is not None else None,
            layer_hds[i],
        )
        for i in range(n_layers)
    ]
    comp_indices = [i for i, ok in enumerate(comp_mask) if ok]

    caches: list[Any] = []
    for i in range(n_layers):
        if comp_indices and not comp_mask[i] and resolved_ref is not None:
            caches.append(resolved_ref[i])
        else:
            caches.append(
                FermatKIVICache(
                    bits=bits,
                    k_group_size=k_group_size,
                    k_outlier_ratio=k_outlier_ratio,
                    sink_tokens=sink_tokens,
                    k_salient_metric=k_salient_metric,
                    k_hi_crest_limit=k_hi_crest_limit,
                    v_group_size=v_group_size,
                    v_bits=v_bits,
                    v_quant_mode=v_quant_mode,
                )
            )
    if attach_fused_decode:
        for i, blk in enumerate(layers):
            if comp_indices and not comp_mask[i]:
                continue
            attn = layer_attns[i]
            if attn is not None and _is_fused_decode_safe_kv(attn, layer_hds[i]):
                _patch_kivi_fused_decode(attn)
    return caches


def _kvtuner_u_prior_sensitivities(n_layers: int) -> list[float]:
    """Retrieval-band + sink/readout layer sensitivity prior (protects ~0.55N–0.82N retrieval heads and edges)."""
    if n_layers <= 0:
        return []
    denom = float(max(1, n_layers - 1))
    scores: list[float] = []
    for i in range(n_layers):
        pos = float(i) / denom
        sigma = 0.16 if pos < 0.612 else 0.145
        retrieval = 2.0 * math.exp(-(((pos - 0.612) / sigma) ** 2))
        induction = 0.15 * math.exp(-(((pos - 0.45) / 0.16) ** 2))
        edge = 0.70 if (i == 0 or i == n_layers - 1) else (0.35 if i == 1 else 0.0)
        scores.append(retrieval + induction + edge)
    return scores


def score_kvtuner_layer_sensitivities(
    model: nn.Module,
    calibration_tokens: mx.array,
    *,
    bits: int = 2,
    k_group_size: int = 64,
    k_outlier_ratio: float = 0.0,
    v_bits: int = 1,
    v_quant_mode: str = "rht_lm",
    max_calib_tokens: int = 256,
) -> list[float]:
    """Single-pass training-free KVTuner sensitivity estimator (Li et al., ICML 2025).

    Measures each compressible full-attention layer's relative attention-output L2 perturbation
    ``||O_fp - O_q|| / ||O_fp||`` over one short calibration sequence (`<= 256` tokens, block-aligned
    to 64) strictly under a single-layer activation budget (`< 5 MB` overhead). Supports dense,
    Sparse MoE, hybrid (GatedDeltaNet / ShortConv / Mamba / SWA), and VLM-wrapped models.
    """
    inner, layers, emb, args = _resolve_decoder_backbone(model)
    if layers is None or emb is None:
        raise ValueError("Model must expose `.embed_tokens` and `.layers` for KVTuner sensitivity scoring")
    n_layers = len(layers)
    if n_layers == 0:
        return []

    ref_cache = _resolve_model_ref_cache(model)
    comp_flags = [
        _is_full_attention_layer_kv(
            layers[i],
            ref_cache[i] if (ref_cache is not None and i < len(ref_cache)) else None,
            _attn_head_dim_kv(_find_layer_attn(layers[i])),
        )
        for i in range(n_layers)
    ]
    comp_indices = [i for i, ok in enumerate(comp_flags) if ok]

    toks = calibration_tokens[None, :] if calibration_tokens.ndim == 1 else calibration_tokens
    n_tok = min(int(toks.shape[1]), int(max_calib_tokens))
    n_tok = (n_tok // 64) * 64
    if n_tok < 64:
        if not comp_indices:
            return [0.0] * n_layers
        prior_comp = _kvtuner_u_prior_sensitivities(len(comp_indices))
        out_s = [0.0] * n_layers
        for rank_i, lyr_idx in enumerate(comp_indices):
            out_s[lyr_idx] = prior_comp[rank_i]
        return out_s
    toks = toks[:, :n_tok]

    create_mask_fn = None
    try:
        from mlx_lm.models.base import create_attention_mask

        create_mask_fn = create_attention_mask
    except Exception:
        create_mask_fn = None

    h = emb(toks)
    emb_mult = getattr(inner, "embedding_multiplier", getattr(inner, "embed_scale", None))
    if isinstance(emb_mult, (int, float)) and emb_mult != 1.0:
        h = h * emb_mult
    else:
        mtype = str(getattr(args, "model_type", getattr(model, "model_type", "")) or "").lower()
        if "gemma" in mtype and getattr(args, "hidden_size", None):
            h = h * mx.array(float(args.hidden_size) ** 0.5, dtype=h.dtype)
    mx.eval(h)

    sensitivities: list[float] = []
    required = ("q_proj", "k_proj", "v_proj", "rope", "scale")
    window_size = getattr(inner, "window_size", getattr(args, "sliding_window", None))

    for l_idx, lyr in enumerate(layers):
        attn = _find_layer_attn(lyr)
        is_comp = comp_flags[l_idx]
        n_heads = getattr(attn, "n_heads", getattr(attn, "num_attention_heads", None)) if attn is not None else None
        n_kv_heads = (
            getattr(attn, "n_kv_heads", getattr(attn, "num_key_value_heads", None)) if attn is not None else None
        )
        head_dim = _attn_head_dim_kv(attn)
        can_score = bool(
            is_comp
            and attn is not None
            and n_heads is not None
            and n_kv_heads is not None
            and head_dim is not None
            and all(hasattr(attn, attr) for attr in required)
        )
        if not can_score:
            sensitivities.append(0.0)
        else:
            norm_layer = getattr(lyr, "input_layernorm", getattr(lyr, "operator_norm", None))
            x_norm = norm_layer(h) if norm_layer is not None else h
            B, L, _ = x_norm.shape
            q_raw = attn.q_proj(x_norm)
            k_raw = attn.k_proj(x_norm)
            v_raw = attn.v_proj(x_norm)

            q_norm = getattr(attn, "q_norm", getattr(attn, "q_layernorm", None))
            k_norm = getattr(attn, "k_norm", getattr(attn, "k_layernorm", None))

            # Handle gated query projections (e.g. Qwen3.5 outputs 2 * n_heads * head_dim)
            if int(q_raw.shape[-1]) == 2 * int(n_heads) * int(head_dim):
                q_4d, _gate = mx.split(q_raw.reshape(B, L, int(n_heads), -1), 2, axis=-1)
                queries = q_4d.transpose(0, 2, 1, 3)
            else:
                if q_norm is not None and hasattr(q_norm, "weight") and int(q_norm.weight.shape[0]) == int(q_raw.shape[-1]) and int(q_norm.weight.shape[0]) != int(head_dim):
                    q_raw = q_norm(q_raw)
                    q_norm = None
                queries = q_raw.reshape(B, L, int(n_heads), int(head_dim)).transpose(0, 2, 1, 3)

            if k_norm is not None and hasattr(k_norm, "weight") and int(k_norm.weight.shape[0]) == int(k_raw.shape[-1]) and int(k_norm.weight.shape[0]) != int(head_dim):
                k_raw = k_norm(k_raw)
                k_norm = None
            keys = k_raw.reshape(B, L, int(n_kv_heads), int(head_dim)).transpose(0, 2, 1, 3)
            values = v_raw.reshape(B, L, int(n_kv_heads), int(head_dim)).transpose(0, 2, 1, 3)

            if q_norm is not None:
                queries = q_norm(queries)
            if k_norm is not None:
                keys = k_norm(keys)
            queries = attn.rope(queries, offset=0)
            keys = attn.rope(keys, offset=0)

            eff_v_mode = v_quant_mode
            eff_v_bits = int(v_bits)
            eff_v_gs = None
            if eff_v_mode == "rht_lm" and head_dim not in (64, 128):
                eff_v_mode = "affine"
                eff_v_bits = max(2, eff_v_bits)
                eff_v_gs = 64

            sim_cache = QuantizedKVCache(
                bits=bits,
                k_group_size=k_group_size,
                k_outlier_ratio=k_outlier_ratio,
                sink_tokens=0,
                k_salient_metric="var",
                k_hi_crest_limit=6.5,
                v_bits=eff_v_bits,
                v_group_size=eff_v_gs,
                v_quant_mode=eff_v_mode,
            )
            sim_cache.update(keys, values)
            k_q, v_q = sim_cache.fetch_dequantized()
            o_fp = mx.fast.scaled_dot_product_attention(queries, keys, values, scale=attn.scale, mask="causal")
            o_q = mx.fast.scaled_dot_product_attention(queries, k_q, v_q, scale=attn.scale, mask="causal")
            diff_n = mx.sqrt(mx.sum((o_fp.astype(mx.float32) - o_q.astype(mx.float32)) ** 2))
            ref_n = mx.sqrt(mx.sum(o_fp.astype(mx.float32) ** 2)) + mx.array(1e-8, dtype=mx.float32)
            rel_err = diff_n / ref_n
            mx.eval(rel_err)
            sensitivities.append(float(rel_err.item()))
            del sim_cache, k_q, v_q, o_fp, o_q, queries, keys, values, x_norm

        is_recurrent_lyr = (
            getattr(lyr, "is_linear", False) is True
            or getattr(lyr, "is_attention_layer", True) is False
            or str(getattr(lyr, "layer_type", "")).lower() in ("mamba", "mamba2", "ssm", "conv", "linear_attention")
            or (attn is not None and any(tok in type(attn).__name__.lower() for tok in _RECURRENT_ATTN_TOKENS))
            or getattr(lyr, "is_global", None) is False and attn is not None and "linear" in type(attn).__name__.lower()
        )
        if is_recurrent_lyr:
            mask = None
        elif (
            getattr(lyr, "is_sliding", False)
            or (attn is not None and getattr(attn, "is_sliding", False))
            or str(getattr(lyr, "layer_type", "")).lower() in ("sliding_attention", "sliding_window")
        ) and create_mask_fn is not None and window_size:
            mask = create_mask_fn(h, None, window_size=int(window_size))
        else:
            mask = create_mask_fn(h, None) if create_mask_fn is not None else "causal"
        h = lyr(h, mask=mask, cache=None)
        mx.eval(h)
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

    del h
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    if sensitivities and comp_indices:
        prior_comp = _kvtuner_u_prior_sensitivities(len(comp_indices))
        comp_errs = [sensitivities[idx] for idx in comp_indices]
        mean_err = sum(comp_errs) / float(len(comp_errs))
        out_s = [0.0] * n_layers
        if mean_err > 1e-12:
            for rank_i, lyr_idx in enumerate(comp_indices):
                out_s[lyr_idx] = prior_comp[rank_i] * (0.75 + 0.25 * min(2.0, sensitivities[lyr_idx] / mean_err))
        else:
            for rank_i, lyr_idx in enumerate(comp_indices):
                out_s[lyr_idx] = prior_comp[rank_i]
        return out_s
    return sensitivities


def make_kvtuner_prompt_cache(
    model: nn.Module,
    *,
    preset: str = "balanced_3_16b",
    sensitivities: Optional[Sequence[float]] = None,
    calibration_tokens: Optional[mx.array] = None,
    high_fraction: Optional[float] = None,
    layer_configs: Optional[Sequence[Optional[dict[str, Any]]]] = None,
    ref_cache: Optional[Sequence[Any]] = None,
    sink_tokens: int = 4,
    attach_fused_decode: bool = True,
) -> list[Any]:
    """Construct sensitivity-aware layer-heterogeneous ``FermatKIVICache`` list (KVTuner + RHT-LM V).

    Combines KVTuner sensitivity-aware layer bit allocation (Li et al., ICML 2025) with
    TurboQuant-inspired orthogonal RHT + Beta(D/2) Lloyd-Max Value compression (Zandieh et al.,
    ICLR 2026) while keeping Keys at KIVI block-grouped per-channel asymmetric quantization.
    On hybrid models (GatedDeltaNet, ShortConv, Mamba, SWA), non-full-attention layers preserve
    their native ``ref_cache`` entries (``ArraysCache`` / ``RotatingKVCache``) untouched.

    Presets:
        - ``"balanced_3_16b"``: ~3.16 bpw average (sensitive layers ``K=2b(kor=0.50), V=RHT-3b``;
          middle layers ``K=2b(kor=0.25), V=RHT-3b``; matches or undercuts v1.4.0 3.164 bpw).
        - ``"ultra_1_85b"``: ~1.90 bpw average for 16K 4B inference under 2.48 GiB UMA
          (sensitive layers ``K=2b(kor=0.0), V=RHT-2b``; middle layers ``K=2b(kor=0.0), V=RHT-1b``).
        - ``"ultra_1_81b"``: ~1.81 bpw uniform minimum-memory preset (``K=2b(kor=0.0), V=RHT-1b``).
        - ``"high_3_48b"``: ~3.48 bpw preset upgrading v1.4.1 quality at lower KV bitrate
          (sensitive layers ``K=2b(kor=0.75), V=RHT-3b``; middle layers ``K=2b(kor=0.5625), V=RHT-3b``).
    """
    _, layers, _, _ = _resolve_decoder_backbone(model)
    if layers is None:
        raise ValueError("Model must expose `.layers` or `.model.layers` to construct KVTuner prompt cache")
    n_layers = len(layers)

    resolved_ref = list(ref_cache) if ref_cache is not None else _resolve_model_ref_cache(model)
    if resolved_ref is not None and len(resolved_ref) != n_layers:
        resolved_ref = None

    layer_attns = [_find_layer_attn(layers[i]) for i in range(n_layers)]
    layer_hds = [_attn_head_dim_kv(layer_attns[i]) for i in range(n_layers)]
    comp_mask = [
        _is_full_attention_layer_kv(
            layers[i],
            resolved_ref[i] if resolved_ref is not None else None,
            layer_hds[i],
        )
        for i in range(n_layers)
    ]
    comp_indices = [i for i, ok in enumerate(comp_mask) if ok]

    if layer_configs is not None:
        if len(layer_configs) != n_layers:
            raise ValueError(f"layer_configs length ({len(layer_configs)}) must match model layers ({n_layers})")
        caches = [
            (
                FermatKIVICache(sink_tokens=sink_tokens, **_adapt_kvtuner_cfg_for_head_dim(dict(cfg), layer_hds[i]))
                if cfg is not None
                else (resolved_ref[i] if resolved_ref is not None else None)
            )
            for i, cfg in enumerate(layer_configs)
        ]
    else:
        preset_specs: dict[str, tuple[dict[str, Any], dict[str, Any], float]] = {
            "balanced_3_16b": (
                {
                    "bits": 2,
                    "k_group_size": 64,
                    "k_outlier_ratio": 0.375,
                    "k_salient_metric": "var_range",
                    "k_hi_crest_limit": 6.5,
                    "v_bits": 3,
                    "v_quant_mode": "rht_lm",
                },
                {
                    "bits": 2,
                    "k_group_size": 64,
                    "k_outlier_ratio": 0.359375,
                    "k_salient_metric": "var_range",
                    "k_hi_crest_limit": 6.5,
                    "v_bits": 3,
                    "v_quant_mode": "rht_lm",
                },
                0.31,
            ),
            "ultra_1_85b": (
                {
                    "bits": 2,
                    "k_group_size": 64,
                    "k_outlier_ratio": 0.0625,
                    "k_salient_metric": "var_range",
                    "k_hi_crest_limit": 6.5,
                    "v_bits": 2,
                    "v_quant_mode": "rht_lm",
                },
                {
                    "bits": 2,
                    "k_group_size": 64,
                    "k_outlier_ratio": 0.0,
                    "k_salient_metric": "var_range",
                    "k_hi_crest_limit": 6.5,
                    "v_bits": 1,
                    "v_quant_mode": "rht_lm",
                },
                0.22,
            ),
            "ultra_1_81b": (
                {
                    "bits": 2,
                    "k_group_size": 64,
                    "k_outlier_ratio": 0.0,
                    "k_salient_metric": "var_range",
                    "k_hi_crest_limit": 6.5,
                    "v_bits": 1,
                    "v_quant_mode": "rht_lm",
                },
                {
                    "bits": 2,
                    "k_group_size": 64,
                    "k_outlier_ratio": 0.0,
                    "k_salient_metric": "var_range",
                    "k_hi_crest_limit": 6.5,
                    "v_bits": 1,
                    "v_quant_mode": "rht_lm",
                },
                0.0,
            ),
            "high_3_48b": (
                {
                    "bits": 2,
                    "k_group_size": 64,
                    "k_outlier_ratio": 0.75,
                    "k_salient_metric": "var_range",
                    "k_hi_crest_limit": 6.5,
                    "v_bits": 3,
                    "v_quant_mode": "rht_lm",
                },
                {
                    "bits": 2,
                    "k_group_size": 64,
                    "k_outlier_ratio": 0.5625,
                    "k_salient_metric": "var_range",
                    "k_hi_crest_limit": 6.5,
                    "v_bits": 3,
                    "v_quant_mode": "rht_lm",
                },
                0.33,
            ),
        }
        if preset not in preset_specs:
            raise ValueError(f"Unknown KVTuner preset {preset!r}; expected one of {tuple(preset_specs.keys())}")
        hi_cfg, lo_cfg, default_frac = preset_specs[preset]
        frac = default_frac if high_fraction is None else float(high_fraction)
        if not (0.0 <= frac <= 1.0):
            raise ValueError(f"high_fraction must be in [0.0, 1.0], got {frac}")
        rank_pool = comp_indices if comp_indices else list(range(n_layers))
        k_high = min(len(rank_pool), max(0, int(round(len(rank_pool) * frac))))
        if k_high == 0:
            high_set: set[int] = set()
        else:
            if sensitivities is not None:
                if len(sensitivities) != n_layers:
                    raise ValueError(
                        f"sensitivities length ({len(sensitivities)}) must match model layers ({n_layers})"
                    )
                scores = [float(s) for s in sensitivities]
            elif calibration_tokens is not None:
                scores = score_kvtuner_layer_sensitivities(
                    model,
                    calibration_tokens,
                    bits=lo_cfg["bits"],
                    k_group_size=lo_cfg["k_group_size"],
                    k_outlier_ratio=lo_cfg["k_outlier_ratio"],
                    v_bits=lo_cfg["v_bits"],
                    v_quant_mode=lo_cfg["v_quant_mode"],
                )
            else:
                prior_pool = _kvtuner_u_prior_sensitivities(len(rank_pool))
                scores = [0.0] * n_layers
                for rank_i, lyr_idx in enumerate(rank_pool):
                    scores[lyr_idx] = prior_pool[rank_i]
            ranked = sorted(rank_pool, key=lambda idx: (scores[idx], -idx), reverse=True)
            high_set = set(ranked[:k_high])

        caches = []
        for i in range(n_layers):
            if comp_indices and not comp_mask[i] and resolved_ref is not None:
                caches.append(resolved_ref[i])
            else:
                cfg = hi_cfg if i in high_set else lo_cfg
                caches.append(
                    FermatKIVICache(
                        sink_tokens=sink_tokens,
                        **_adapt_kvtuner_cfg_for_head_dim(cfg, layer_hds[i]),
                    )
                )

    if attach_fused_decode:
        for i, blk in enumerate(layers):
            if comp_indices and not comp_mask[i]:
                continue
            attn = layer_attns[i]
            if attn is not None and _is_fused_decode_safe_kv(attn, layer_hds[i]):
                _patch_kivi_fused_decode(attn)
    return caches


def _extract_kv_cache_arrays(caches: list[Any]) -> list[mx.array]:
    """Collect active MLX arrays across KIVI, SSD, Preallocated, and mlx_lm caches for bounded mx.eval."""
    arrs: list[mx.array] = []
    for c in caches:
        if c is None:
            continue
        if isinstance(c, SharedPrefixKVCache):
            arrs.extend(c._suffix_core.arrays())
            for pc in c.prefix_cores:
                arrs.extend(pc.arrays())
            continue
        if isinstance(c, QuantizedKVCache):
            arrs.extend(c.arrays())
            continue
        if isinstance(c, FermatKIVICache):
            arrs.extend(c._kivi.arrays())
            continue
        if isinstance(c, tuple):
            arrs.extend(a for a in c if isinstance(a, mx.array))
            continue
        for attr in ("k_res", "v_res", "keys", "values", "ssm_state", "conv_state"):
            v = getattr(c, attr, None)
            if isinstance(v, mx.array):
                arrs.append(v)
        st = getattr(c, "state", None)
        if isinstance(st, (tuple, list)):
            for item in st:
                if isinstance(item, mx.array):
                    arrs.append(item)
                elif isinstance(item, (tuple, list)):
                    arrs.extend(sub for sub in item if isinstance(sub, mx.array))
                    for sub in item:
                        if isinstance(sub, (tuple, list)):
                            arrs.extend(ss for ss in sub if isinstance(ss, mx.array))
    return arrs


def _first_kivi_cache(cache: list[Any]) -> Optional[QuantizedKVCache]:
    for c in cache:
        if isinstance(c, SharedPrefixKVCache):
            return c._first_prefix_ref
        if isinstance(c, QuantizedKVCache):
            return c
        if isinstance(c, FermatKIVICache):
            return c._kivi
    return None


def chunked_prefill_with_cache(
    model: nn.Module,
    prompt_tokens: mx.array,
    cache: Optional[list[Any]] = None,
    *,
    chunk_size: int = 512,
    clear_cache_every: int = 1,
    layer_step: Optional[int] = None,
) -> tuple[mx.array, list[Any]]:
    """Prefill ``prompt_tokens`` in bounded chunks without materializing intermediate logits or KV copies.

    Evaluates only the final token's logits slice and active cache state between chunks, uses
    exact block pre-allocation after a small warmup chunk (``<= 64`` tokens), bounds intermediate
    layer evaluation on 24+ layer >= 1.85 GiB weights (and long ``v_bits=3`` prefills) to keep
    peak Metal memory < 2.5 GB, and invokes ``mx.clear_cache()`` every ``clear_cache_every`` chunks.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if layer_step is not None and layer_step <= 0:
        raise ValueError(f"layer_step must be positive when set, got {layer_step}")
    if prompt_tokens.ndim == 1:
        prompt_tokens = prompt_tokens[None, :]
    total_len = int(prompt_tokens.shape[1])
    if total_len <= 0:
        raise ValueError("prompt_tokens must contain at least 1 token")

    use_fermat_model = hasattr(model, "forward_with_cache") and callable(getattr(model, "forward_with_cache"))
    if cache is None:
        if use_fermat_model:
            from fermat.ssd_mamba import SSDLayer

            from fermat.model import PreallocatedKVCache

            blocks = getattr(model, "blocks", [])
            cache = [
                None if isinstance(getattr(blk, "mixer", None), SSDLayer) else PreallocatedKVCache()
                for blk in blocks
            ]
        else:
            cache = make_kivi_prompt_cache(model, bits=2)

    first_kivi = _first_kivi_cache(cache)
    inner = getattr(model, "model", None) if not use_fermat_model else None
    args_obj = getattr(model, "args", None)
    use_tie = (
        bool(getattr(args_obj, "tie_word_embeddings", False))
        if args_obj is not None
        else not hasattr(model, "lm_head")
    )
    mtype_lower = str(getattr(args_obj, "model_type", getattr(model, "model_type", "")) or "").lower()
    logits_scale_val = getattr(model, "logits_scaling", getattr(args_obj, "logits_scaling", None))
    can_scale_inner_logits = "granite" in mtype_lower and getattr(args_obj, "final_logit_softcapping", None) is None and getattr(model, "final_logit_softcapping", None) is None
    has_outer_logit_transform = (
        (logits_scale_val not in (None, 1, 1.0) and not can_scale_inner_logits)
        or getattr(args_obj, "final_logit_softcapping", None) is not None
        or getattr(model, "final_logit_softcapping", None) is not None
    )
    use_inner = (
        inner is not None
        and not has_outer_logit_transform
        and callable(inner)
        and "__call__" in type(inner).__dict__
        and hasattr(inner, "layers")
        and hasattr(inner, "embed_tokens")
        and hasattr(inner, "norm")
        and (use_tie or hasattr(model, "lm_head"))
    )
    all_caches_full = all(
        c is not None
        and type(c).__name__
        in ("QuantizedKVCache", "FermatKIVICache", "SharedPrefixKVCache", "ChainedPrefixKVCache", "PreallocatedKVCache", "KVCache", "ConcatenateKVCache")
        for c in cache
    )
    can_layer_step = bool(
        use_inner
        and all_caches_full
        and "gemma" not in mtype_lower
        and len(inner.layers) > 0
        and len(cache) == len(inner.layers)
        and not hasattr(inner, "embed_scale")
        and not hasattr(inner, "embedding_multiplier")
        and not hasattr(inner, "sliding_window_pattern")
        and not hasattr(inner, "window_size")
        and not hasattr(inner, "fa_idx")
        and not hasattr(inner, "swa_idx")
        and not hasattr(inner, "ssm_idx")
        and not hasattr(inner, "conv_idx")
        and not any(
            getattr(lyr, "is_sliding", False)
            or getattr(getattr(lyr, "self_attn", None), "is_sliding", False)
            or getattr(lyr, "use_sliding", False)
            or getattr(lyr, "is_linear", False)
            or getattr(lyr, "is_attention_layer", True) is False
            or getattr(lyr, "is_global", None) is False
            or str(getattr(lyr, "layer_type", "")).lower() in _NON_FULL_LAYER_TYPES
            or getattr(lyr, "linear_attn", None) is not None
            or getattr(lyr, "ssm", None) is not None
            or getattr(lyr, "mamba", None) is not None
            or getattr(lyr, "conv", None) is not None
            for lyr in inner.layers
        )
    )
    can_hybrid_layer_step = bool(
        use_inner
        and not can_layer_step
        and can_scale_inner_logits
        and "granitemoehybrid" in mtype_lower
        and len(inner.layers) > 0
        and len(cache) == len(inner.layers)
        and hasattr(inner, "fa_idx")
        and hasattr(inner, "ssm_idx")
        and not any(
            getattr(lyr, "is_sliding", False) or getattr(lyr, "use_sliding", False)
            for lyr in inner.layers
        )
    )
    any_layer_step = can_layer_step or can_hybrid_layer_step
    has_heavy_mamba = bool(
        inner is not None
        and hasattr(inner, "layers")
        and len(inner.layers) >= 32
        and any(getattr(lyr, "mamba", None) is not None or getattr(lyr, "ssm", None) is not None for lyr in inner.layers)
    )

    eff_chunk = int(chunk_size)
    eff_layer_step = layer_step
    dense_high_mem = False
    if (first_kivi is not None or has_heavy_mamba) and not use_fermat_model:
        active_mem = int(mx.get_active_memory()) if hasattr(mx, "get_active_memory") else 0
        if has_heavy_mamba and active_mem >= int(1.45 * (1024**3)):
            eff_chunk = min(eff_chunk, 128)
            if eff_layer_step is None and can_hybrid_layer_step:
                eff_layer_step = 4
        elif (
            total_len > 2048
            or (first_kivi is not None and int(getattr(first_kivi, "offset", 0)) >= 2048)
        ) and active_mem >= int(1.85 * (1024**3)):
            dense_high_mem = bool(first_kivi is not None)
            eff_chunk = min(eff_chunk, 128)
            if eff_layer_step is None and can_layer_step and len(inner.layers) >= 24:
                eff_layer_step = 4

    create_mask_fn = None
    create_ssm_mask_fn = None
    if any_layer_step:
        try:
            from mlx_lm.models.base import create_attention_mask, create_ssm_mask

            create_mask_fn = create_attention_mask
            create_ssm_mask_fn = create_ssm_mask
        except Exception:
            create_mask_fn = None
            create_ssm_mask_fn = None

    base_kivi_offset = int(getattr(first_kivi, "offset", 0)) if first_kivi is not None else 0
    if (
        layer_step is None
        and dense_high_mem
        and can_layer_step
        and first_kivi is not None
        and len(inner.layers) >= 24
        and (base_kivi_offset + total_len) >= 12288
    ):
        # reserve_blocks() allocates the full target KV up front at step 0, so tighten layer_step
        # for the entire 12K+/16K+ prefill rather than only after eff_pos crosses 12288.
        eff_layer_step = 1 if (base_kivi_offset + total_len) >= 16384 else 2
    last_logits: Optional[mx.array] = None
    step_idx = 0
    start = 0
    while start < total_len:
        cur_len = (
            min(64, eff_chunk)
            if (step_idx == 0 and total_len > eff_chunk and first_kivi is not None and first_kivi.offset == 0)
            else eff_chunk
        )
        end = min(start + cur_len, total_len)
        is_final = end >= total_len
        chunk = prompt_tokens[:, start:end]

        if use_fermat_model:
            logits, cache = model.forward_with_cache(chunk, cache=cache)  # type: ignore[attr-defined]
            if is_final:
                last_logits = logits[:, -1:, :]
                mx.eval(last_logits, *_extract_kv_cache_arrays(cache))
            else:
                mx.eval(*_extract_kv_cache_arrays(cache))
            del logits
        elif use_inner:
            cur_lstep = eff_layer_step
            eff_pos = base_kivi_offset + start
            if (
                layer_step is None
                and dense_high_mem
                and can_layer_step
                and first_kivi is not None
                and eff_pos >= 12288
                and len(inner.layers) >= 24
            ):
                # Keep 16K+ dense 4B prefill well below 2.45 GB UMA without touching <= 12K throughput.
                cur_lstep = 1 if eff_pos >= 16384 else min(cur_lstep or 2, 2)
            elif cur_lstep is None and can_layer_step and first_kivi is not None and eff_pos >= 8192 and len(inner.layers) >= 24:
                if first_kivi._n_kv_heads <= 2 and eff_chunk >= 64:
                    cur_lstep = 1 if eff_pos >= 24576 else 2
                elif first_kivi.v_bits == 3:
                    cur_lstep = 6 if eff_pos >= 24576 else (12 if (eff_chunk >= 512 and eff_pos >= 16384) else 18)
            used_layer_step = bool(cur_lstep is not None and 0 < cur_lstep < len(inner.layers) and any_layer_step)
            if used_layer_step:
                h = inner.embed_tokens(chunk)
                if can_hybrid_layer_step:
                    emb_mult = getattr(inner, "embedding_multiplier", None)
                    if isinstance(emb_mult, (int, float)) and emb_mult != 1.0:
                        h = h * emb_mult
                    fa_idx = getattr(inner, "fa_idx", None)
                    ssm_idx = getattr(inner, "ssm_idx", None)
                    attn_mask = (
                        create_mask_fn(h, cache[fa_idx])
                        if (fa_idx is not None and create_mask_fn is not None)
                        else ("causal" if int(chunk.shape[1]) > 1 else None)
                    )
                    ssm_mask = (
                        create_ssm_mask_fn(h, cache[ssm_idx])
                        if (ssm_idx is not None and create_ssm_mask_fn is not None)
                        else None
                    )
                    n_layers = len(inner.layers)
                    for ls in range(0, n_layers, cur_lstep):
                        le = min(ls + cur_lstep, n_layers)
                        for li in range(ls, le):
                            lyr = inner.layers[li]
                            m = attn_mask if getattr(lyr, "layer_type", None) == "attention" else ssm_mask
                            h = lyr(h, m, cache[li])
                        mx.eval(h, *_extract_kv_cache_arrays(cache[ls:le]))
                else:
                    mask = (
                        create_mask_fn(h, cache[0])
                        if create_mask_fn is not None
                        else ("causal" if int(chunk.shape[1]) > 1 else None)
                    )
                    n_layers = len(inner.layers)
                    for ls in range(0, n_layers, cur_lstep):
                        le = min(ls + cur_lstep, n_layers)
                        for li in range(ls, le):
                            h = inner.layers[li](h, mask, cache[li])
                        mx.eval(h, *_extract_kv_cache_arrays(cache[ls:le]))
            else:
                h = inner(chunk, cache=cache)
            if is_final:
                h_last = inner.norm(h[:, -1:, :]) if used_layer_step else h[:, -1:, :]
                last_logits = inner.embed_tokens.as_linear(h_last) if use_tie else model.lm_head(h_last)
                if isinstance(logits_scale_val, (int, float)) and logits_scale_val not in (0, 1, 1.0) and can_scale_inner_logits:
                    last_logits = last_logits / logits_scale_val
                if used_layer_step:
                    mx.eval(last_logits)
                else:
                    mx.eval(last_logits, *_extract_kv_cache_arrays(cache))
            else:
                if not used_layer_step:
                    mx.eval(h, *_extract_kv_cache_arrays(cache))
                del h
        else:
            logits = model(chunk, cache=cache)
            if is_final:
                last_logits = logits[:, -1:, :]
                mx.eval(last_logits, *_extract_kv_cache_arrays(cache))
            else:
                mx.eval(*_extract_kv_cache_arrays(cache))
            del logits

        if clear_cache_every > 0 and ((step_idx + 1) % clear_cache_every == 0) and hasattr(mx, "clear_cache"):
            mx.clear_cache()

        if step_idx == 0 and end < total_len:
            rem_tokens = total_len - end
            reserved_any = False
            for c in cache:
                kivi = (
                    c._suffix_core
                    if isinstance(c, SharedPrefixKVCache)
                    else (c if isinstance(c, QuantizedKVCache) else (c._kivi if isinstance(c, FermatKIVICache) else None))
                )
                if kivi is not None:
                    needed_toks = max(0, (kivi.offset + rem_tokens) - kivi.sink_tokens)
                    needed_blks = needed_toks // kivi.group_size
                    if not (total_len > 2048 and needed_blks >= 64):
                        needed_blks += 1
                    prev_cap = int(getattr(kivi, "cap_blocks", 0))
                    kivi.reserve_blocks(needed_blks)
                    if int(getattr(kivi, "cap_blocks", 0)) > prev_cap:
                        # Materialize each resized layer immediately so 36x old+new KV copies never coexist.
                        layer_arrs = _extract_kv_cache_arrays([c])
                        if layer_arrs:
                            mx.eval(*layer_arrs)
                        reserved_any = True
            if reserved_any and hasattr(mx, "clear_cache"):
                mx.clear_cache()
            if (
                reserved_any
                and layer_step is None
                and dense_high_mem
                and can_layer_step
                and len(inner.layers) >= 24
                and hasattr(mx, "get_active_memory")
            ):
                post_res_mem = int(mx.get_active_memory())
                if post_res_mem >= int(2.41 * (1024**3)):
                    eff_layer_step = 1
                elif post_res_mem >= int(2.32 * (1024**3)) and (eff_layer_step is None or eff_layer_step > 2):
                    eff_layer_step = 2

        start = end
        step_idx += 1

    assert last_logits is not None
    return last_logits, cache


__all__ = [
    "QuantizedKVCache",
    "FermatKIVICache",
    "SharedPrefixKVCache",
    "ChainedPrefixKVCache",
    "split_kivi_cache_segment",
    "merge_flash_lse",
    "make_kivi_prompt_cache",
    "score_kvtuner_layer_sensitivities",
    "make_kvtuner_prompt_cache",
    "chunked_prefill_with_cache",
]
