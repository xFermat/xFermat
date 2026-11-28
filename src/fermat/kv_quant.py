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
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from fermat.io_algebra import flash_tiled_attention

_KIVI_STAGE1_CACHE: dict[tuple[int, int, int, int], object] = {}
_KIVI_GQA_STAGE1_CACHE: dict[tuple[int, int, int, int, int], object] = {}
_KIVI_REDUCE_CACHE: dict[int, object] = {}
_KIVI_DUMMY_U32: Optional[mx.array] = None
_KIVI_DUMMY_U8: Optional[mx.array] = None
_KIVI_DUMMY_F32: Optional[mx.array] = None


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
    mults = (0.85, 1.0, 1.15, 1.35) if bits == 2 else (0.32, 0.40, 0.50)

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


def _get_kivi_decode_stage1_kernel(head_dim: int, bits: int, k_group_size: int = 64, top_c: int = 0):
    """Compile fused quantized KIVI Metal attention kernel over 64-token blocks (L_q == 1)."""
    key = (head_dim, bits, k_group_size, top_c)
    if key in _KIVI_STAGE1_CACHE:
        return _KIVI_STAGE1_CACHE[key]

    if head_dim not in (64, 128):
        raise ValueError(f"head_dim must be 64 or 128 for Metal KIVI decode, got {head_dim}")
    if bits not in (2, 4):
        raise ValueError(f"bits must be 2 or 4, got {bits}")
    if 64 % k_group_size != 0 or (k_group_size * bits) % 32 != 0:
        raise ValueError(f"Unsupported k_group_size={k_group_size} for bits={bits}")

    d_per_lane = head_dim // 32
    fvec = f"float{d_per_lane}"
    n_warps = 4
    v_words = (64 * bits) // 32  # 4 for 2-bit, 8 for 4-bit
    v_packs = 32 // bits        # 16 for 2-bit, 8 for 4-bit
    v_mask = (1 << bits) - 1    # 3 for 2-bit, 15 for 4-bit
    toks_per_step = 32 // v_words  # 8 for 2-bit, 4 for 4-bit
    n_v_groups = head_dim // 64    # 1 for D=64, 2 for D=128
    c_dim = head_dim // 32         # 2 for D=64, 4 for D=128

    k_sub = 64 // k_group_size
    k_words = (k_group_size * bits) // 32
    k_packs = 32 // bits
    k_mask = (1 << bits) - 1
    hi_iters = max(1, (top_c + 31) // 32)

    shfl_steps = [16, 8, 4] if bits == 2 else [16, 8]
    shfl_code = "\n            ".join(
        f"for (int u = 0; u < V_PACKS; ++u) {{ o_v[g_d][u] += metal::simd_shuffle_down(o_v[g_d][u], {delta}u); }}"
        for delta in shfl_steps
    )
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
        constexpr uint V_MASK = {v_mask}u;
        constexpr uint V_WORDS = {v_words}u;
        constexpr int V_PACKS = {v_packs};
        constexpr uint K_SUB = {k_sub}u;
        constexpr uint K_WORDS = {k_words}u;
        constexpr int K_PACKS = {k_packs};
        constexpr uint K_MASK = {k_mask}u;
        constexpr uint TOP_C = {top_c}u;
        constexpr uint HI_ITERS = {hi_iters}u;
        constexpr uint TOKS_STEP = {toks_per_step}u;
        constexpr uint NV_GRPS = {n_v_groups}u;
        constexpr uint C_DIM = {c_dim}u;
        constexpr uint D_PER_LANE = {d_per_lane}u;

        uint n_blocks = info[0];
        uint cap_blocks = info[1];
        uint gqa_ratio = info[2];
        uint n_splits = info[3];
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
        float o_v[{n_v_groups}][{v_packs}];
        for (uint g_d = 0u; g_d < NV_GRPS; ++g_d) {{
            for (int u = 0; u < V_PACKS; ++u) {{
                o_v[g_d][u] = 0.0f;
            }}
        }}

        uint kv_base = bh_kv * cap_blocks;
        uint tok_sub = lane / V_WORDS;
        uint w_in_grp = lane % V_WORDS;

        threadgroup float sh_scores[N_WARPS * 64u];
        threadgroup float sh_qs_o[N_WARPS * HEAD_DIM];

        for (uint blk = blk_start + warp; blk < blk_end; blk += N_WARPS) {{
            uint kv_blk = kv_base + blk;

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
                        float score = (metal::simd_sum(p_dot[u]) + base_score) * scale_log2;
                        if (lane == 0u) {{
                            sh_scores[warp * 64u + (ks * K_WORDS + w) * (uint)K_PACKS + (uint)u] = score;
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

            float p0 = metal::fast::exp2(s0 - m_new);
            float p1 = metal::fast::exp2(s1 - m_new);
            sh_scores[warp * 64u + lane] = p0;
            sh_scores[warp * 64u + 32u + lane] = p1;
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            float l_blk = metal::simd_sum(p0 + p1);
            m_w = m_new;
            l_w = l_w * alpha + l_blk;

            for (uint g_d = 0u; g_d < NV_GRPS; ++g_d) {{
                for (int u = 0; u < V_PACKS; ++u) {{
                    o_v[g_d][u] *= alpha;
                }}
                uint vs_base = (kv_blk * NV_GRPS + g_d) * 64u;
                for (uint t_base = 0u; t_base < 64u; t_base += TOKS_STEP) {{
                    uint t = t_base + tok_sub;
                    float p = sh_scores[warp * 64u + t];
                    float pv_s = p * float(Vs[vs_base + t]);
                    float pv_b = p * float(Vb[vs_base + t]);
                    uint vp = Vq[(vs_base + t) * V_WORDS + w_in_grp];
                    for (int u = 0; u < V_PACKS; ++u) {{
                        o_v[g_d][u] += pv_s * float(vp & V_MASK) + pv_b;
                        vp >>= BITS;
                    }}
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
            if (lane < V_WORDS) {{
                uint ch_off = warp * HEAD_DIM + g_d * 64u + lane * (uint)V_PACKS;
                for (int u = 0; u < V_PACKS; ++u) {{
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
        name=f"fermat_kivi_stage1_d{head_dim}_b{bits}_kg{k_group_size}_tc{top_c}",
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
):
    """Compile GQA-packed fused quantized KIVI Metal attention kernel (1 <= G <= 8, D in {64, 128}).

    Launches one 4-warp threadgroup per ``(bh_kv, split)``, loading and unpacking each
    quantized K/V block once while scoring and accumulating across all ``G`` query heads
    sharing that KV head, with lane-pair token scoring and factored per-token V bias.
    """
    key = (head_dim, bits, k_group_size, top_c, gqa_ratio)
    if key in _KIVI_GQA_STAGE1_CACHE:
        return _KIVI_GQA_STAGE1_CACHE[key]

    if head_dim not in (64, 128):
        raise ValueError(f"head_dim must be 64 or 128 for Metal KIVI decode, got {head_dim}")
    if bits not in (2, 4):
        raise ValueError(f"bits must be 2 or 4, got {bits}")
    if 64 % k_group_size != 0 or (k_group_size * bits) % 32 != 0:
        raise ValueError(f"Unsupported k_group_size={k_group_size} for bits={bits}")
    if not (1 <= gqa_ratio <= 8):
        raise ValueError(f"GQA-packed KIVI Stage-1 supports 1 <= gqa_ratio <= 8, got {gqa_ratio}")

    n_warps = 4
    d_per_lane = head_dim // 32
    fvec = f"float{d_per_lane}"
    c_dim = head_dim // 32

    k_sub = 64 // k_group_size
    k_words = (k_group_size * bits) // 32
    k_packs = 32 // bits
    k_mask = (1 << bits) - 1
    w_k_count = 16 // k_packs  # 1 for 2-bit, 2 for 4-bit

    v_words = (64 * bits) // 32
    v_packs = 32 // bits
    v_mask = (1 << bits) - 1
    n_v_groups = head_dim // 64

    kq_stride = head_dim + 8
    vq_stride = 16 * v_words + 8
    scratch_per_warp = max(w_k_count * kq_stride, n_v_groups * vq_stride, head_dim)
    # Ensure 16-byte alignment per warp slice
    scratch_per_warp = ((scratch_per_warp + 3) // 4) * 4
    top_c_pad = max(8, ((top_c + 7) // 8) * 8) if top_c > 0 else 8

    hi_decl = (
        """threadgroup uint sh_hi_idx[TOP_C_PAD];
        threadgroup uint4 sh_khi_buf[N_WARPS * (TOP_C_PAD / 4u)];
        threadgroup float4 sh_q_hi_buf[G_HEADS * (TOP_C_PAD / 4u)];
        threadgroup float4 sh_ks_hi_buf[K_SUB * (TOP_C_PAD / 4u)];"""
        if top_c > 0
        else ""
    )
    hi_ptr_decl = (
        """threadgroup uint *sh_khi = (threadgroup uint *)sh_khi_buf;
        threadgroup float *sh_q_hi = (threadgroup float *)sh_q_hi_buf;
        threadgroup float *sh_ks_hi = (threadgroup float *)sh_ks_hi_buf;"""
        if top_c > 0
        else ""
    )
    hi_load_blk = (
        """
            for (uint hc = lid; hc < TOP_C; hc += 128u) {
                sh_hi_idx[hc] = (uint)Khi_idx[kv_blk * TOP_C + hc];
            }
            uint khi_off = (k_blk * K_WORDS + w_start) * TOP_C;
            threadgroup uint *sh_khi_w = sh_khi + warp * TOP_C_PAD;
            for (uint hc = lane; hc < TOP_C_PAD; hc += 32u) {
                sh_khi_w[hc] = (hc < TOP_C) ? Khi_q[khi_off + hc] : 0u;
            }
        """
        if top_c > 0
        else ""
    )
    hi_gather_blk = (
        """
            for (uint idx = lid; idx < G_HEADS * TOP_C_PAD; idx += 128u) {
                uint g_i = idx / TOP_C_PAD;
                uint hc_i = idx % TOP_C_PAD;
                sh_q_hi[idx] = (hc_i < TOP_C) ? sh_q[g_i * HEAD_DIM + sh_hi_idx[hc_i]] : 0.0f;
            }
            for (uint idx = lid; idx < K_SUB * TOP_C_PAD; idx += 128u) {
                uint ks_i = idx / TOP_C_PAD;
                uint hc_i = idx % TOP_C_PAD;
                sh_ks_hi[idx] = (hc_i < TOP_C) ? sh_ks[ks_i * HEAD_DIM + sh_hi_idx[hc_i]] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        """
        if top_c > 0
        else ""
    )
    hi_dot_code = (
        """
            threadgroup const float *ks_hi_ptr = sh_ks_hi + ks * TOP_C_PAD;
            for (uint hc4 = 0u; hc4 < (TOP_C_PAD / 8u); ++hc4) {
                uint hc = hc4 * 8u + lane_half * 4u;
                uint4 phi4 = *(threadgroup const uint4 *)(sh_khi_w + hc);
                float4 kshi4 = *(threadgroup const float4 *)(ks_hi_ptr + hc);
                uint4 h4 = (phi4 >> uint4(k_shift)) & uint4(3u);
                float4 khi_deq = (4.0f * float4(h4)) * kshi4;
                for (uint g = 0u; g < G_HEADS; ++g) {
                    float4 qhi4 = *(threadgroup const float4 *)(sh_q_hi + g * TOP_C_PAD + hc);
                    score[g] += metal::dot(qhi4, khi_deq);
                }
            }
        """
        if top_c > 0
        else ""
    )

    if k_sub == 1:
        k_meta_load = """
            for (uint idx = lid; idx < HEAD_DIM; idx += 128u) {
                uint s_idx = kv_blk * HEAD_DIM + idx;
                sh_ks[idx] = float(Ks[s_idx]);
                sh_kb[idx] = float(Kb[s_idx]);
            }
        """
    elif k_sub == 2:
        k_meta_load = """
            for (uint idx = lid; idx < 2u * HEAD_DIM; idx += 128u) {
                uint ks_i = idx / HEAD_DIM;
                uint ch_i = idx % HEAD_DIM;
                uint s_idx = (kv_blk * 2u + ks_i) * HEAD_DIM + ch_i;
                sh_ks[idx] = float(Ks[s_idx]);
                sh_kb[idx] = float(Kb[s_idx]);
            }
        """
    else:
        k_meta_load = """
            for (uint c = 0u; c < C_DIM; ++c) {
                uint ch = c * 32u + lane;
                uint s_idx = k_blk * HEAD_DIM + ch;
                sh_ks[warp * HEAD_DIM + ch] = float(Ks[s_idx]);
                sh_kb[warp * HEAD_DIM + ch] = float(Kb[s_idx]);
            }
        """

    if n_v_groups == 1:
        v_bias_code = """
            float vb_reg = (lane < 16u) ? float(Vb[kv_blk * 64u + warp * 16u + lane]) : 0.0f;
            if (lane < 16u) {
                sh_vs[warp][0][lane] = float(Vs[kv_blk * 64u + warp * 16u + lane]);
            }
            for (uint g = 0u; g < G_HEADS; ++g) {
                float pb = (lane < 16u) ? (sh_p[warp][g][lane] * vb_reg) : 0.0f;
                float b_blk = metal::simd_sum(pb);
                b_acc[g] = b_acc[g] * alpha[g] + b_blk;
            }
        """
    else:
        v_bias_code = """
            uint t_gd = lane & 15u;
            uint vb_idx = (kv_blk * 2u + my_gd) * 64u + warp * 16u + t_gd;
            sh_vs[warp][my_gd][t_gd] = float(Vs[vb_idx]);
            float vb_reg = float(Vb[vb_idx]);
            for (uint g = 0u; g < G_HEADS; ++g) {
                float pb = sh_p[warp][g][t_gd] * vb_reg;
                pb += metal::simd_shuffle_xor(pb, 1u);
                pb += metal::simd_shuffle_xor(pb, 2u);
                pb += metal::simd_shuffle_xor(pb, 4u);
                pb += metal::simd_shuffle_xor(pb, 8u);
                b_acc[g] = b_acc[g] * alpha[g] + pb;
            }
        """

    need_cross_barrier = (k_sub < 4) or (top_c > 0)
    top_k_barrier = (
        "threadgroup_barrier(mem_flags::mem_threadgroup);"
        if need_cross_barrier
        else "metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);"
    )
    bot_k_barrier = (
        "threadgroup_barrier(mem_flags::mem_threadgroup);"
        if need_cross_barrier
        else ""
    )

    source = f"""
        constexpr uint HEAD_DIM = {head_dim}u;
        constexpr uint N_WARPS = {n_warps}u;
        constexpr uint BITS = {bits}u;
        constexpr uint G_HEADS = {gqa_ratio}u;
        constexpr uint K_GROUP_SIZE = {k_group_size}u;
        constexpr uint K_SUB = {k_sub}u;
        constexpr uint K_WORDS = {k_words}u;
        constexpr uint K_PACKS = {k_packs}u;
        constexpr uint K_MASK = {k_mask}u;
        constexpr uint W_K_COUNT = {w_k_count}u;
        constexpr uint V_WORDS = {v_words}u;
        constexpr uint V_PACKS = {v_packs}u;
        constexpr uint V_MASK = {v_mask}u;
        constexpr uint NV_GRPS = {n_v_groups}u;
        constexpr uint C_DIM = {c_dim}u;
        constexpr uint D_PER_LANE = {d_per_lane}u;
        constexpr uint TOP_C = {top_c}u;
        constexpr uint TOP_C_PAD = {top_c_pad}u;
        constexpr uint KQ_STRIDE = {kq_stride}u;
        constexpr uint VQ_STRIDE = {vq_stride}u;
        constexpr uint SCRATCH_PER_WARP = {scratch_per_warp}u;

        uint n_blocks = info[0];
        uint cap_blocks = info[1];
        uint n_splits = info[3];
        float scale_log2 = scale_buf[0];

        uint split_idx = threadgroup_position_in_grid.x;
        uint bh_kv = threadgroup_position_in_grid.y;

        uint lid = thread_position_in_threadgroup.x;
        uint warp = lid >> 5;
        uint lane = lid & 31u;
        uint tok = lane >> 1;
        uint lane_half = lane & 1u;

        uint my_gd = (NV_GRPS == 1u) ? 0u : (lane >> 4);
        uint lanes_per_grp = 32u / NV_GRPS;
        uint c_in_grp = (lane % lanes_per_grp) * D_PER_LANE;
        uint my_wv = c_in_grp / V_PACKS;
        uint my_vshift = (c_in_grp % V_PACKS) * BITS;

        threadgroup float4 sh_q_buf[G_HEADS * (HEAD_DIM / 4u)];
        threadgroup float4 sh_ks_buf[K_SUB * (HEAD_DIM / 4u)];
        threadgroup float4 sh_kb_buf[K_SUB * (HEAD_DIM / 4u)];
        threadgroup uint4 sh_scratch_buf[(N_WARPS * SCRATCH_PER_WARP + 3u) / 4u];
        threadgroup float sh_p[N_WARPS][G_HEADS][16];
        threadgroup float sh_vs[N_WARPS][NV_GRPS][16];
        threadgroup float sh_m[N_WARPS][G_HEADS];
        threadgroup float sh_l[N_WARPS][G_HEADS];
        {hi_decl}

        threadgroup float *sh_q = (threadgroup float *)sh_q_buf;
        threadgroup float *sh_ks = (threadgroup float *)sh_ks_buf;
        threadgroup float *sh_kb = (threadgroup float *)sh_kb_buf;
        threadgroup uint *sh_scratch = (threadgroup uint *)sh_scratch_buf;
        threadgroup uint *sh_warp_u = sh_scratch + warp * SCRATCH_PER_WARP;
        {hi_ptr_decl}

        uint q_base = bh_kv * G_HEADS * HEAD_DIM;
        for (uint idx = lid; idx < G_HEADS * HEAD_DIM; idx += 128u) {{
            sh_q[idx] = float(Qf[q_base + idx]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint chunk = (n_blocks + n_splits - 1u) / n_splits;
        uint blk_start = split_idx * chunk;
        uint blk_end = min(blk_start + chunk, n_blocks);

        float m_w[G_HEADS];
        float l_w[G_HEADS];
        float b_acc[G_HEADS];
        float o_v[G_HEADS][D_PER_LANE];
        for (uint g = 0u; g < G_HEADS; ++g) {{
            m_w[g] = -INFINITY;
            l_w[g] = 0.0f;
            b_acc[g] = 0.0f;
            for (uint e = 0u; e < D_PER_LANE; ++e) {{
                o_v[g][e] = 0.0f;
            }}
        }}

        uint kv_base = bh_kv * cap_blocks;
        uint ks = (warp * 16u) / K_GROUP_SIZE;
        uint w_start = ((warp * 16u) % K_GROUP_SIZE) / K_PACKS;
        uint w_idx = (W_K_COUNT == 1u) ? 0u : (tok >> 3);
        uint k_shift = (W_K_COUNT == 1u) ? (tok * 2u) : ((tok & 7u) * 4u);

        for (uint blk = blk_start; blk < blk_end; ++blk) {{
            uint kv_blk = kv_base + blk;
            uint k_blk = kv_blk * K_SUB + ks;

            {k_meta_load}
            for (uint wk = 0u; wk < W_K_COUNT; ++wk) {{
                uint kw_off = (k_blk * K_WORDS + w_start + wk) * HEAD_DIM;
                for (uint c = 0u; c < C_DIM; ++c) {{
                    uint ch = c * 32u + lane;
                    sh_warp_u[wk * KQ_STRIDE + ch] = Kq[kw_off + ch];
                }}
            }}
            {hi_load_blk}
            {top_k_barrier}
            {hi_gather_blk}

            float score[G_HEADS];
            for (uint g = 0u; g < G_HEADS; ++g) {{
                score[g] = 0.0f;
            }}
            threadgroup const uint *kq_ptr = sh_warp_u + w_idx * KQ_STRIDE;
            threadgroup const float *ks_ptr = sh_ks + ks * HEAD_DIM;
            threadgroup const float *kb_ptr = sh_kb + ks * HEAD_DIM;

            for (uint c4 = 0u; c4 < (HEAD_DIM / 8u); ++c4) {{
                uint ch = c4 * 8u + lane_half * 4u;
                uint4 pk4 = *(threadgroup const uint4 *)(kq_ptr + ch);
                float4 ks4 = *(threadgroup const float4 *)(ks_ptr + ch);
                float4 kb4 = *(threadgroup const float4 *)(kb_ptr + ch);
                uint4 u4 = (pk4 >> uint4(k_shift)) & uint4(K_MASK);
                float4 k_deq = float4(u4) * ks4 + kb4;
                for (uint g = 0u; g < G_HEADS; ++g) {{
                    float4 q4 = *(threadgroup const float4 *)(sh_q + g * HEAD_DIM + ch);
                    score[g] += metal::dot(q4, k_deq);
                }}
            }}
            {hi_dot_code}

            float alpha[G_HEADS];
            for (uint g = 0u; g < G_HEADS; ++g) {{
                float sc_tok = (score[g] + metal::simd_shuffle_xor(score[g], 1u)) * scale_log2;
                float m_blk = metal::simd_max(sc_tok);
                float m_new = metal::max(m_w[g], m_blk);
                float al = (l_w[g] > 0.0f) ? metal::fast::exp2(m_w[g] - m_new) : 0.0f;
                alpha[g] = al;
                float p = metal::fast::exp2(sc_tok - m_new);
                float l_blk = metal::simd_sum((lane_half == 0u) ? p : 0.0f);
                m_w[g] = m_new;
                l_w[g] = l_w[g] * al + l_blk;
                if (lane_half == 0u) {{
                    sh_p[warp][g][tok] = p;
                }}
            }}
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            {v_bias_code}
            for (uint g_d = 0u; g_d < NV_GRPS; ++g_d) {{
                uint vq_off = ((kv_blk * NV_GRPS + g_d) * 64u + warp * 16u) * V_WORDS;
                for (uint idx = lane; idx < 16u * V_WORDS; idx += 32u) {{
                    sh_warp_u[g_d * VQ_STRIDE + idx] = Vq[vq_off + idx];
                }}
            }}
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint g = 0u; g < G_HEADS; ++g) {{
                float al = alpha[g];
                for (uint e = 0u; e < D_PER_LANE; ++e) {{
                    o_v[g][e] *= al;
                }}
            }}
            for (uint t = 0u; t < 16u; ++t) {{
                float st = sh_vs[warp][my_gd][t];
                uint vp = sh_warp_u[my_gd * VQ_STRIDE + t * V_WORDS + my_wv];
                uint v_raw = vp >> my_vshift;
                float v_deq[D_PER_LANE];
                for (uint e = 0u; e < D_PER_LANE; ++e) {{
                    v_deq[e] = float(v_raw & V_MASK) * st;
                    v_raw >>= BITS;
                }}
                for (uint g = 0u; g < G_HEADS; ++g) {{
                    float pg = sh_p[warp][g][t];
                    for (uint e = 0u; e < D_PER_LANE; ++e) {{
                        o_v[g][e] += pg * v_deq[e];
                    }}
                }}
            }}
            {bot_k_barrier}
        }}

        for (uint g = 0u; g < G_HEADS; ++g) {{
            float ba = b_acc[g];
            for (uint e = 0u; e < D_PER_LANE; ++e) {{
                o_v[g][e] += ba;
            }}
        }}
        if (lane == 0u) {{
            for (uint g = 0u; g < G_HEADS; ++g) {{
                sh_m[warp][g] = m_w[g];
                sh_l[warp][g] = l_w[g];
            }}
        }}

        threadgroup float *sh_o = (threadgroup float *)sh_scratch;
        for (uint g = 0u; g < G_HEADS; ++g) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = 0u; e < D_PER_LANE; ++e) {{
                sh_o[warp * HEAD_DIM + lane * D_PER_LANE + e] = o_v[g][e];
            }}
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
                uint bh_q = bh_kv * G_HEADS + g;
                uint p_idx = bh_q * n_splits + split_idx;
                if (lane == 0u) {{
                    PartM[p_idx] = m_tot;
                    PartL[p_idx] = l_tot;
                }}
                *(device {fvec} *)(PartO + p_idx * HEAD_DIM + lane * D_PER_LANE) = acc;
            }}
        }}
    """
    kernel = mx.fast.metal_kernel(
        name=f"fermat_kivi_gqa_stage1_d{head_dim}_b{bits}_kg{k_group_size}_tc{top_c}_g{gqa_ratio}",
        input_names=["Qf", "Kq", "Ks", "Kb", "Khi_q", "Khi_idx", "Vq", "Vs", "Vb", "info", "scale_buf"],
        output_names=["PartO", "PartM", "PartL"],
        source=source,
        ensure_row_contiguous=True,
    )
    _KIVI_GQA_STAGE1_CACHE[key] = kernel
    return kernel


def _get_kivi_reduce_and_residual_kernel(head_dim: int):
    """Combine split-KV quantized partials and fuse exact FP16/BF16 tail residual tokens."""
    if head_dim in _KIVI_REDUCE_CACHE:
        return _KIVI_REDUCE_CACHE[head_dim]

    d_per_lane = head_dim // 32
    source = f"""
        constexpr uint HEAD_DIM = {head_dim}u;
        constexpr int D_PER_LANE = {d_per_lane};

        uint bh_q = threadgroup_position_in_grid.y;
        uint lane = thread_position_in_threadgroup.x;
        uint lane_base = lane * (uint)D_PER_LANE;

        uint res_len = info[0];
        uint res_cap = info[1];
        uint gqa_ratio = info[2];
        uint n_splits = info[3];
        float scale_log2 = scale_buf[0];

        uint bh_kv = bh_q / gqa_ratio;
        uint base = bh_q * n_splits;

        float m_glob = -INFINITY;
        for (uint s = 0u; s < n_splits; ++s) {{
            if (PartL[base + s] > 0.0f) {{
                m_glob = metal::max(m_glob, PartM[base + s]);
            }}
        }}

        float l_glob = 0.0f;
        float acc[D_PER_LANE];
        for (int e = 0; e < D_PER_LANE; ++e) {{
            acc[e] = 0.0f;
        }}
        for (uint s = 0u; s < n_splits; ++s) {{
            float lv = PartL[base + s];
            if (lv > 0.0f) {{
                float sc = metal::fast::exp2(PartM[base + s] - m_glob);
                l_glob += lv * sc;
                uint po_off = (base + s) * HEAD_DIM + lane_base;
                for (int e = 0; e < D_PER_LANE; ++e) {{
                    acc[e] += PartO[po_off + (uint)e] * sc;
                }}
            }}
        }}

        if (res_len > 0u) {{
            float q_reg[D_PER_LANE];
            uint q_off = bh_q * HEAD_DIM + lane_base;
            for (int e = 0; e < D_PER_LANE; ++e) {{
                q_reg[e] = float(Qf[q_off + (uint)e]);
            }}
            uint res_off = bh_kv * res_cap * HEAD_DIM + lane_base;
            for (uint t = 0u; t < res_len; ++t) {{
                uint kv_off = res_off + t * HEAD_DIM;
                float dot = 0.0f;
                for (int e = 0; e < D_PER_LANE; ++e) {{
                    dot += q_reg[e] * float(Kres[kv_off + (uint)e]);
                }}
                float score = metal::simd_sum(dot) * scale_log2;
                float m_new = metal::max(m_glob, score);
                float alpha = (l_glob > 0.0f) ? metal::fast::exp2(m_glob - m_new) : 0.0f;
                float p = metal::fast::exp2(score - m_new);
                m_glob = m_new;
                l_glob = l_glob * alpha + p;
                for (int e = 0; e < D_PER_LANE; ++e) {{
                    acc[e] = acc[e] * alpha + p * float(Vres[kv_off + (uint)e]);
                }}
            }}
        }}

        float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
        uint out_off = bh_q * HEAD_DIM + lane_base;
        for (int e = 0; e < D_PER_LANE; ++e) {{
            Out[out_off + (uint)e] = T(acc[e] * inv_l);
        }}
    """
    kernel = mx.fast.metal_kernel(
        name=f"fermat_kivi_reduce_res_d{head_dim}",
        input_names=["PartO", "PartM", "PartL", "Qf", "Kres", "Vres", "info", "scale_buf"],
        output_names=["Out"],
        source=source,
        ensure_row_contiguous=True,
    )
    _KIVI_REDUCE_CACHE[head_dim] = kernel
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
    ) -> None:
        if bits not in (2, 4):
            raise ValueError(f"QuantizedKVCache bits must be 2 or 4, got {bits}")
        if group_size != 64 or residual_len != 64:
            raise ValueError("QuantizedKVCache requires group_size == 64 and residual_len == 64")
        if block_step < 1:
            raise ValueError("block_step must be >= 1")
        if k_group_size not in (16, 32, 64) or (k_group_size * bits) % 32 != 0:
            raise ValueError(f"k_group_size must be in (16, 32, 64) and compatible with bits={bits}")

        if k_outlier_ratio is None:
            k_outlier_ratio = 0.625 if bits == 2 else 0.0
        if not (0.0 <= float(k_outlier_ratio) <= 1.0):
            raise ValueError(f"k_outlier_ratio must be in [0.0, 1.0], got {k_outlier_ratio}")

        self.bits = int(bits)
        self.group_size = int(group_size)
        self.residual_len = int(residual_len)
        self.block_step = int(block_step)
        self.k_group_size = int(k_group_size)
        self.k_outlier_ratio = float(k_outlier_ratio) if self.bits == 2 else 0.0
        self._n_k_sub = self.group_size // self.k_group_size

        self.offset: int = 0
        self.n_blocks: int = 0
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

        # Preallocated residual tail buffers: (B, H_kv, 64, D) T
        self.k_res: Optional[mx.array] = None
        self.v_res: Optional[mx.array] = None

        # Cached dispatch metadata buffers to avoid per-token Metal array allocation
        self._scale_log2_cache: dict[float, mx.array] = {}
        self._s1_info_cache: dict[tuple[int, int, int, int], mx.array] = {}
        self._s2_info_cache: dict[tuple[int, int, int, int], mx.array] = {}

    @property
    def words_per_group(self) -> int:
        return (self.group_size * self.bits) // 32

    @property
    def k_words_per_group(self) -> int:
        return (self.k_group_size * self.bits) // 32

    def arrays(self) -> list[mx.array]:
        """Return active non-None underlying MLX arrays for unified graph evaluation."""
        out = [
            arr
            for arr in (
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
        """Exact active compressed KV bytes (quantized blocks + unquantized residual tail)."""
        if self._dtype is None or self.offset == 0:
            return 0
        B, H_kv, D = self._batch, self._n_kv_heads, self._head_dim
        tsize = self._dtype.size
        blk_bytes = 0
        if self.n_blocks > 0:
            n_v_grps = D // self.group_size
            v_words = self.words_per_group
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
            vs_b = 2 * B * H_kv * self.n_blocks * n_v_grps * self.group_size * tsize
            blk_bytes = kq_b + ks_b + khi_b + vq_b + vs_b
        res_bytes = 2 * B * H_kv * self.res_len * D * tsize
        return int(blk_bytes + res_bytes)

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
            if D % self.group_size != 0:
                raise ValueError(f"head_dim ({D}) must be divisible by group_size ({self.group_size})")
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
            self.k_res = mx.zeros((B, H_kv, self.residual_len, D), dtype=dtype)
            self.v_res = mx.zeros((B, H_kv, self.residual_len, D), dtype=dtype)

    def _grow_block_capacity(self, needed_blocks: int) -> None:
        if needed_blocks <= self.cap_blocks:
            return
        B, H_kv, D = self._batch, self._n_kv_heads, self._head_dim
        dtype = self._dtype
        assert dtype is not None
        new_cap = ((needed_blocks + self.block_step - 1) // self.block_step) * self.block_step
        new_cap_k = new_cap * self._n_k_sub
        n_v_grps = D // self.group_size
        v_words = self.words_per_group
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
            self.v_biases = mx.concatenate(
                [self.v_biases, mx.zeros((B, H_kv, pad, n_v_grps, self.group_size), dtype=dtype)], axis=2
            )
        self.cap_blocks = new_cap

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

        if self.res_len + L_new < self.residual_len:
            self.k_res[..., self.res_len : self.res_len + L_new, :] = k
            self.v_res[..., self.res_len : self.res_len + L_new, :] = v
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
        n_k_sub = self._n_k_sub
        k_gs = self.k_group_size
        k_words = self.k_words_per_group
        n_v_grps = D // self.group_size
        v_words = self.words_per_group

        # Keys: block-grouped per-channel quantization along time (k_group_size tokens/block)
        k_blk_t = k_comb[..., :quant_toks, :].reshape(B, H_kv, full_blocks, self.group_size, D)
        k_sub = k_blk_t.reshape(B, H_kv, full_blocks, n_k_sub, k_gs, D).swapaxes(-1, -2)
        khi_q: Optional[mx.array] = None
        hi_idx: Optional[mx.array] = None

        if self.bits == 2:
            top_c = self._top_c
            if top_c > 0:
                k_64 = k_blk_t.swapaxes(-1, -2)
                rms = mx.mean(k_64.astype(mx.float32) ** 2, axis=-1)
                order = mx.argsort(rms, axis=-1)
                hi_idx = order[..., -top_c:].astype(self._idx_dtype)
                hi_idx_sub = mx.broadcast_to(
                    hi_idx.astype(mx.uint32)[..., None, :], (B, H_kv, full_blocks, n_k_sub, top_c)
                )
                k_hi = mx.take_along_axis(k_sub, hi_idx_sub[..., None], axis=-2)
                q_hi, sc_hi, bi_hi = _quant_opt_affine(k_hi, 4, work_dtype)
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

            # Values: per-token quantize along D -> transpose (n_v_grps, 64, v_words)
            v_blk = v_comb[..., :quant_toks, :].reshape(
                B, H_kv, full_blocks, self.group_size, n_v_grps, self.group_size
            )
            vq_int, vs, vb = _quant_opt_affine(v_blk, 2, work_dtype, crest_limit=6.5)
            vq = _pack_bits_u32(vq_int, 2).swapaxes(-2, -3)
            vs = vs.swapaxes(-1, -2)
            vb = vb.swapaxes(-1, -2)
        else:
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

            v_blk = v_comb[..., :quant_toks, :].reshape(B, H_kv, full_blocks, self.group_size, D)
            vq, vs, vb = mx.quantize(v_blk, group_size=self.group_size, bits=4)
            vq = vq.reshape(B, H_kv, full_blocks, self.group_size, n_v_grps, v_words).swapaxes(-2, -3)
            vs = vs.swapaxes(-1, -2)
            vb = vb.swapaxes(-1, -2)

        start_blk = self.n_blocks
        end_blk = start_blk + full_blocks
        start_k = start_blk * n_k_sub
        end_k = end_blk * n_k_sub
        self._grow_block_capacity(end_blk)
        assert self.k_q is not None and self.k_scales is not None and self.k_biases is not None
        assert self.v_q is not None and self.v_scales is not None and self.v_biases is not None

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
        self.v_biases[..., start_blk:end_blk, :, :] = vb

        self.n_blocks = end_blk
        if rem > 0:
            self.k_res[..., :rem, :] = k_comb[..., quant_toks:, :]
            self.v_res[..., :rem, :] = v_comb[..., quant_toks:, :]
        self.res_len = rem
        self.offset += L_new

    def fetch_dequantized(self) -> tuple[mx.array, mx.array]:
        """Materialize full dequantized ``(K, V)`` of shape ``(B, H_kv, offset, D)``."""
        if self._dtype is None or self.offset == 0:
            raise RuntimeError("Cannot fetch from an empty QuantizedKVCache")
        B, H_kv, D = self._batch, self._n_kv_heads, self._head_dim
        parts_k: list[mx.array] = []
        parts_v: list[mx.array] = []

        if self.n_blocks > 0:
            assert self.k_q is not None and self.k_scales is not None and self.k_biases is not None
            assert self.v_q is not None and self.v_scales is not None and self.v_biases is not None
            nb = self.n_blocks
            nb_k = nb * self._n_k_sub
            k_base_u = _unpack_bits_u32(self.k_q[..., :nb_k, :, :].swapaxes(-1, -2), self.bits)
            if self._top_c > 0:
                assert self.k_hi_q is not None and self.k_hi_idx is not None
                k_hi_u = _unpack_bits_u32(self.k_hi_q[..., :nb_k, :, :].swapaxes(-1, -2), 2)
                hi_sub = mx.broadcast_to(
                    self.k_hi_idx[..., :nb, :].astype(mx.uint32)[..., None, :],
                    (B, H_kv, nb, self._n_k_sub, self._top_c),
                ).reshape(B, H_kv, nb_k, self._top_c)
                k_base_u = k_base_u + mx.put_along_axis(
                    mx.zeros_like(k_base_u), hi_sub[..., None], k_hi_u << mx.array(2, dtype=mx.uint32), axis=-2
                )
            k_dec = (
                k_base_u.astype(mx.float32) * self.k_scales[..., :nb_k, :].astype(mx.float32)[..., None]
                + self.k_biases[..., :nb_k, :].astype(mx.float32)[..., None]
            ).astype(self._dtype)
            k_dec = k_dec.swapaxes(-1, -2).reshape(B, H_kv, nb * self.group_size, D)
            parts_k.append(k_dec)

            v_words = self.words_per_group
            n_v_grps = D // self.group_size
            v_q_rec = (
                self.v_q[..., :nb, :, :, :]
                .swapaxes(-2, -3)
                .reshape(B, H_kv, nb, self.group_size, n_v_grps * v_words)
            )
            v_dec = mx.dequantize(
                v_q_rec,
                self.v_scales[..., :nb, :, :].swapaxes(-1, -2),
                self.v_biases[..., :nb, :, :].swapaxes(-1, -2),
                group_size=self.group_size,
                bits=self.bits,
                dtype=self._dtype,
            ).reshape(B, H_kv, nb * self.group_size, D)
            parts_v.append(v_dec)

        if self.res_len > 0:
            assert self.k_res is not None and self.v_res is not None
            parts_k.append(self.k_res[..., : self.res_len, :])
            parts_v.append(self.v_res[..., : self.res_len, :])

        if len(parts_k) == 1:
            return parts_k[0], parts_v[0]
        return mx.concatenate(parts_k, axis=2), mx.concatenate(parts_v, axis=2)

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

    def decode_attention(
        self,
        q: mx.array,
        k_new: Optional[mx.array] = None,
        v_new: Optional[mx.array] = None,
        scale: Optional[float] = None,
        backend: str = "metal",
        gqa_packed: bool = True,
    ) -> mx.array:
        """Append optional ``(k_new, v_new)`` and compute single-token fused KIVI attention."""
        if k_new is not None and v_new is not None:
            self.update(k_new, v_new)
        if self.offset == 0 or self._dtype is None:
            raise RuntimeError("QuantizedKVCache has zero tokens; cannot decode attention")

        B, H_q, L_q, D = q.shape
        if scale is None:
            scale = 1.0 / math.sqrt(D)

        if L_q != 1 or D not in (64, 128):
            k_full, v_full = self.fetch_dequantized()
            fb_backend = "sdpa" if (D > 256 or (D not in (64, 128) and backend == "metal")) else backend
            return flash_tiled_attention(q, k_full, v_full, causal=False, scale=scale, backend=fb_backend)

        global _KIVI_DUMMY_U32, _KIVI_DUMMY_U8, _KIVI_DUMMY_F32

        out_dtype = q.dtype
        work_dtype = self._dtype
        if q.dtype != work_dtype:
            q = q.astype(work_dtype)

        BH_q = B * H_q
        H_kv = self._n_kv_heads
        BH_kv = B * H_kv
        gqa_ratio = H_q // H_kv
        use_gqa_packed = gqa_packed and (1 <= gqa_ratio <= 8)
        q_flat = q.reshape(BH_q * D)
        scale_val = float(scale)
        scale_log2_arr = self._scale_log2_cache.get(scale_val)
        if scale_log2_arr is None:
            scale_log2_arr = mx.array([scale_val * 1.4426950408889634], dtype=mx.float32)
            self._scale_log2_cache[scale_val] = scale_log2_arr

        assert self.k_res is not None and self.v_res is not None
        kres_flat = self.k_res.reshape(BH_kv * self.residual_len * D)
        vres_flat = self.v_res.reshape(BH_kv * self.residual_len * D)

        if self.n_blocks > 0:
            assert self.k_q is not None and self.k_scales is not None and self.k_biases is not None
            assert self.v_q is not None and self.v_scales is not None and self.v_biases is not None
            if use_gqa_packed:
                target_splits = max(8, min(32, (128 + BH_kv - 1) // BH_kv))
                n_splits = min(target_splits, self.n_blocks)
            elif BH_q >= 8 and self.n_blocks >= 96:
                n_splits = min(8, self.n_blocks)
            elif BH_q * 16 >= 64:
                n_splits = min(16, self.n_blocks)
            else:
                n_splits = min(32, self.n_blocks)

            if self.k_hi_q is not None:
                khi_q_flat = self.k_hi_q.reshape(-1)
            else:
                if _KIVI_DUMMY_U32 is None:
                    _KIVI_DUMMY_U32 = mx.zeros((1,), dtype=mx.uint32)
                khi_q_flat = _KIVI_DUMMY_U32

            if self.k_hi_idx is not None:
                khi_idx_flat = self.k_hi_idx.reshape(-1)
            else:
                if _KIVI_DUMMY_U8 is None:
                    _KIVI_DUMMY_U8 = mx.zeros((1,), dtype=mx.uint8)
                khi_idx_flat = _KIVI_DUMMY_U8

            if use_gqa_packed:
                k1 = _get_kivi_gqa_decode_stage1_kernel(
                    D, self.bits, self.k_group_size, self._top_c, gqa_ratio
                )
                grid_y = BH_kv
            else:
                k1 = _get_kivi_decode_stage1_kernel(D, self.bits, self.k_group_size, self._top_c)
                grid_y = BH_q
            s1_key = (self.n_blocks, self.cap_blocks, gqa_ratio, n_splits)
            s1_info = self._s1_info_cache.get(s1_key)
            if s1_info is None:
                s1_info = mx.array(list(s1_key), dtype=mx.uint32)
                if len(self._s1_info_cache) > 16:
                    self._s1_info_cache.clear()
                self._s1_info_cache[s1_key] = s1_info
            part_o, part_m, part_l = k1(
                inputs=[
                    q_flat,
                    self.k_q.reshape(-1),
                    self.k_scales.reshape(-1),
                    self.k_biases.reshape(-1),
                    khi_q_flat,
                    khi_idx_flat,
                    self.v_q.reshape(-1),
                    self.v_scales.reshape(-1),
                    self.v_biases.reshape(-1),
                    s1_info,
                    scale_log2_arr,
                ],
                template=[("T", work_dtype)],
                output_shapes=[(BH_q * n_splits * D,), (BH_q * n_splits,), (BH_q * n_splits,)],
                output_dtypes=[mx.float32, mx.float32, mx.float32],
                grid=(128 * n_splits, grid_y, 1),
                threadgroup=(128, 1, 1),
            )
        else:
            n_splits = 0
            if _KIVI_DUMMY_F32 is None:
                _KIVI_DUMMY_F32 = mx.zeros((1,), dtype=mx.float32)
            part_o = _KIVI_DUMMY_F32
            part_m = _KIVI_DUMMY_F32
            part_l = _KIVI_DUMMY_F32

        k2 = _get_kivi_reduce_and_residual_kernel(D)
        s2_key = (self.res_len, self.residual_len, gqa_ratio, n_splits)
        s2_info = self._s2_info_cache.get(s2_key)
        if s2_info is None:
            s2_info = mx.array(list(s2_key), dtype=mx.uint32)
            if len(self._s2_info_cache) > 64:
                self._s2_info_cache.clear()
            self._s2_info_cache[s2_key] = s2_info
        (out_flat,) = k2(
            inputs=[part_o, part_m, part_l, q_flat, kres_flat, vres_flat, s2_info, scale_log2_arr],
            template=[("T", work_dtype)],
            output_shapes=[(BH_q * D,)],
            output_dtypes=[work_dtype],
            grid=(32, BH_q, 1),
            threadgroup=(32, 1, 1),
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
    ) -> None:
        self._kivi = QuantizedKVCache(
            bits=bits,
            group_size=group_size,
            residual_len=residual_len,
            block_step=block_step,
            k_group_size=k_group_size,
            k_outlier_ratio=k_outlier_ratio,
        )
        self.kivi_bits = int(bits)
        self.k_group_size = int(k_group_size)
        self.k_outlier_ratio = float(self._kivi.k_outlier_ratio)
        self.group_size = int(group_size)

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
        return False

    def make_mask(self, N: int, return_array: bool = False, window_size: Optional[int] = None) -> Any:
        if N == 1 and not return_array:
            return None
        if not return_array and (window_size is None or N <= window_size):
            return "causal"
        offset = self._kivi.offset
        rinds = mx.arange(offset + N)
        linds = mx.arange(offset, offset + N) if offset else rinds
        mask = linds[:, None] >= rinds[None, :]
        if window_size is not None:
            mask = mask & (linds[:, None] < rinds[None, :] + window_size)
        return mask

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        return self._kivi.update_and_fetch(keys, values)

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
    ) -> mx.array:
        return self._kivi.decode_attention(
            queries,
            keys_new,
            values_new,
            scale=scale,
            backend=backend,
            gqa_packed=gqa_packed,
        )


def _patch_kivi_fused_decode(attn: nn.Module) -> None:
    """Idempotently enable zero-materialization Metal KIVI L_q=1 decode on Attention classes."""
    required = ("q_proj", "k_proj", "v_proj", "o_proj", "n_heads", "n_kv_heads", "rope", "scale")
    if not all(hasattr(attn, attr) for attr in required):
        return
    cls = type(attn)
    if getattr(cls, "_fermat_kivi_patched", False):
        return
    orig_call = cls.__call__

    def _kivi_call(
        self_attn: Any,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        if (
            isinstance(cache, FermatKIVICache)
            and x.ndim == 3
            and x.shape[1] == 1
            and mask is None
            and getattr(self_attn, "sinks", None) is None
        ):
            B, L, _ = x.shape
            queries = self_attn.q_proj(x).reshape(B, L, self_attn.n_heads, -1).transpose(0, 2, 1, 3)
            keys = self_attn.k_proj(x).reshape(B, L, self_attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
            values = self_attn.v_proj(x).reshape(B, L, self_attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
            q_norm = getattr(self_attn, "q_norm", None)
            k_norm = getattr(self_attn, "k_norm", None)
            if q_norm is not None:
                queries = q_norm(queries)
            if k_norm is not None:
                keys = k_norm(keys)
            D = int(queries.shape[-1])
            if D in (64, 128):
                queries = self_attn.rope(queries, offset=cache.offset)
                keys = self_attn.rope(keys, offset=cache.offset)
                output = cache.decode_attention(queries, keys, values, scale=self_attn.scale)
                output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
                return self_attn.o_proj(output)
        return orig_call(self_attn, x, mask=mask, cache=cache)

    cls._fermat_orig_call = orig_call  # type: ignore[attr-defined]
    cls.__call__ = _kivi_call  # type: ignore[method-assign]
    cls._fermat_kivi_patched = True  # type: ignore[attr-defined]


def make_kivi_prompt_cache(
    model: nn.Module,
    bits: int = 4,
    k_group_size: int = 64,
    k_outlier_ratio: Optional[float] = None,
    attach_fused_decode: bool = True,
) -> list[FermatKIVICache]:
    """Construct a per-layer ``FermatKIVICache`` list compatible with ``mlx_lm.stream_generate``.

    Args:
        model: Target LLM exposing ``.layers`` or ``.model.layers``.
        bits: Quantization bit-width (``2`` or ``4``).
        k_group_size: Per-channel Key block length along sequence (``16``, ``32``, or ``64``).
        k_outlier_ratio: Fraction of salient Key channels promoted to 4-bit at ``bits=2``
            (``None`` defaults to ``0.625`` -> ~3.16 bpw; ``0.0`` enables pure 2-bit KV).
        attach_fused_decode: Patch attention layers for zero-materialization ``L_q == 1`` decode.
    """
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is None:
        raise ValueError("Model must expose `.layers` or `.model.layers` to construct KIVI prompt cache")

    caches = [
        FermatKIVICache(
            bits=bits,
            k_group_size=k_group_size,
            k_outlier_ratio=k_outlier_ratio,
        )
        for _ in range(len(layers))
    ]
    if attach_fused_decode:
        for blk in layers:
            attn = getattr(blk, "self_attn", None)
            if attn is not None:
                _patch_kivi_fused_decode(attn)
    return caches


__all__ = ["QuantizedKVCache", "FermatKIVICache", "make_kivi_prompt_cache"]
