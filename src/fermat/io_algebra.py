"""Pillar 4: IO-Aware Algebraic Reassociation (Custom Metal FlashAttention) & Winograd CRT Conv2d.

Implements:
- Dao et al. (2022), "FlashAttention: Fast and Memory-Efficient Exact Attention with
  IO-Awareness" (NeurIPS 2022, arXiv:2205.14135) via a custom Metal SRAM tiled online-
  softmax kernel that avoids materializing the O(L^2) attention matrix in HBM.
- Lavin & Gray (2016), "Fast Algorithms for Convolutional Neural Networks" (CVPR 2016,
  arXiv:1509.09308) implementing minimal F(2x2, 3x3) filtering (2.25x fewer multiplies)
  via the Chinese Remainder Theorem over polynomials.
"""

from __future__ import annotations

import math
from typing import Literal, Optional

import mlx.core as mx
import mlx.nn as nn

_FLASH_KERNEL_CACHE: dict[tuple[int, bool], object] = {}
_FLASH_SIMD_KERNEL_CACHE: dict[tuple[int, bool], object] = {}
_FLASH_SIMD_FP16_KERNEL_CACHE: dict[tuple[int, bool], object] = {}
_FLASH_DECODE_LQ1_CACHE: dict[tuple[int, int, bool], object] = {}
_FLASH_DECODE_REDUCE_CACHE: dict[int, object] = {}


def _has_metal() -> bool:
    """Return True when Apple Metal backend is active (False on CUDA/CPU)."""
    return bool(getattr(mx.metal, "is_available", lambda: False)())


def _get_flash_simd_fp16_metal_kernel(head_dim: int, causal: bool):
    """Compile mixed-precision simdgroup_half8x8 -> float32 FlashAttention kernel.

    Uses BQ = 32, BK = 32 across all head_dim <= 128 (D % 8 == 0) while cutting
    threadgroup SRAM to ~10.5 KB at D=64 and ~14.5 KB at D=128 by storing Q/K/V/P
    tiles in half, reusing a single KV_buf with hardware transpose_matrix load for K,
    aliasing S_tile_h onto S_tile_f, accumulating S and O in 32-bit simdgroup_float8x8,
    and streaming O slices back through S_tile_f in 4-tile chunks.
    """
    key = (head_dim, causal)
    if key in _FLASH_SIMD_FP16_KERNEL_CACHE:
        return _FLASH_SIMD_FP16_KERNEL_CACHE[key]

    bk = 32
    kb_tiles = bk // 8
    d_tiles = head_dim // 8
    d_pad = head_dim + 4
    s_pad = bk + 4
    causal_flag = 1 if causal else 0
    cols_per_lane = bk // 4

    header = "#include <metal_simdgroup_matrix>\nusing namespace metal;\n"
    source = f"""
        constexpr uint BQ = 32;
        constexpr uint BK = {bk};
        constexpr uint D = {head_dim};
        constexpr uint DPAD = {d_pad};
        constexpr uint SPAD = {s_pad};
        constexpr uint D_TILES = {d_tiles};
        constexpr uint KB_TILES = {kb_tiles};
        constexpr uint COLS_PER_LANE = {cols_per_lane};
        constexpr bool CAUSAL = ({causal_flag} != 0);

        uint L_q = shape_info[0];
        uint L_k = shape_info[1];
        uint H_q = shape_info[2];
        uint H_kv = shape_info[3];
        uint gqa_ratio = shape_info[4];
        float scale = scale_arr[0];

        uint tid = thread_index_in_threadgroup; // 0..127 (4 simdgroups)
        uint sg = simdgroup_index_in_threadgroup; // 0..3
        uint q_start = threadgroup_position_in_grid.y * BQ;
        uint bh = threadgroup_position_in_grid.z;
        uint bh_kv = (bh / H_q) * H_kv + ((bh % H_q) / gqa_ratio);

        threadgroup half KV_buf[BQ * DPAD];
        threadgroup float S_tile_f[BQ][SPAD];
        threadgroup float row_m[BQ];
        threadgroup float row_l[BQ];
        threadgroup float part_buf[BQ][4];
        threadgroup float diag_alpha[BQ][8];

        for (uint idx = tid; idx < BQ * D; idx += 128) {{
            uint r = idx / D;
            uint d = idx % D;
            uint q_row = q_start + r;
            KV_buf[r * DPAD + d] = (q_row < L_q) ? (half)((float)Q[(bh * L_q + q_row) * D + d]) : (half)0.0f;
        }}
        if (tid < BQ) {{
            row_m[tid] = -INFINITY;
            row_l[tid] = 0.0f;
        }}
        for (uint idx = tid; idx < BQ * 8; idx += 128) {{
            diag_alpha[idx / 8][idx % 8] = 0.0f;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 q_mat[D_TILES];
        simdgroup_float8x8 o_mat[D_TILES];
        for (uint d8 = 0; d8 < D_TILES; ++d8) {{
            simdgroup_load(q_mat[d8], &KV_buf[sg * 8 * DPAD + d8 * 8], DPAD);
            o_mat[d8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_limit = CAUSAL ? metal::min(L_k, q_start + BQ) : L_k;
        for (uint k_start = 0; k_start < k_limit; k_start += BK) {{
            // Load K linearly into KV_buf[BK][DPAD]
            for (uint idx = tid; idx < (BK * D) / 4; idx += 128) {{
                uint elem = idx * 4;
                uint k = elem / D;
                uint d = elem % D;
                uint k_row = k_start + k;
                if (k_row < L_k) {{
                    uint base = (bh_kv * L_k + k_row) * D + d;
                    KV_buf[k * DPAD + d + 0] = (half)(float)K[base + 0];
                    KV_buf[k * DPAD + d + 1] = (half)(float)K[base + 1];
                    KV_buf[k * DPAD + d + 2] = (half)(float)K[base + 2];
                    KV_buf[k * DPAD + d + 3] = (half)(float)K[base + 3];
                }} else {{
                    for (uint u = 0; u < 4; ++u) {{
                        KV_buf[k * DPAD + d + u] = (half)0.0f;
                    }}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 s_mat[KB_TILES];
            for (uint kb = 0; kb < KB_TILES; ++kb) {{
                s_mat[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }}
            for (uint d8 = 0; d8 < D_TILES; ++d8) {{
                for (uint kb = 0; kb < KB_TILES; ++kb) {{
                    simdgroup_half8x8 k_sub;
                    simdgroup_load(k_sub, &KV_buf[kb * 8 * DPAD + d8 * 8], DPAD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_mat[kb], q_mat[d8], k_sub, s_mat[kb]);
                }}
            }}
            for (uint kb = 0; kb < KB_TILES; ++kb) {{
                simdgroup_store(s_mat[kb], &S_tile_f[sg * 8][kb * 8], SPAD);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Load V into KV_buf[BK][DPAD] now that K tile is consumed
            for (uint idx = tid; idx < (BK * D) / 4; idx += 128) {{
                uint elem = idx * 4;
                uint k = elem / D;
                uint d = elem % D;
                uint k_row = k_start + k;
                if (k_row < L_k) {{
                    uint base = (bh_kv * L_k + k_row) * D + d;
                    KV_buf[k * DPAD + d + 0] = (half)(float)V[base + 0];
                    KV_buf[k * DPAD + d + 1] = (half)(float)V[base + 1];
                    KV_buf[k * DPAD + d + 2] = (half)(float)V[base + 2];
                    KV_buf[k * DPAD + d + 3] = (half)(float)V[base + 3];
                }} else {{
                    for (uint u = 0; u < 4; ++u) {{
                        KV_buf[k * DPAD + d + u] = (half)0.0f;
                    }}
                }}
            }}

            // 4-way parallel FP32 online softmax across all 128 threads
            uint r = tid >> 2;
            uint lane4 = tid & 3;
            uint q_row = q_start + r;
            uint j0 = lane4 * COLS_PER_LANE;
            float l_max = -INFINITY;
            for (uint off = 0; off < COLS_PER_LANE; ++off) {{
                uint j = j0 + off;
                uint k_col = k_start + j;
                bool valid = (q_row < L_q) && (k_col < L_k) && (!CAUSAL || k_col <= q_row);
                float sv = valid ? (S_tile_f[r][j] * scale) : -INFINITY;
                S_tile_f[r][j] = sv;
                l_max = metal::max(l_max, sv);
            }}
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
            for (uint off = 0; off < COLS_PER_LANE; ++off) {{
                uint j = j0 + off;
                float sv = S_tile_f[r][j];
                float p = (sv == -INFINITY || m_new == -INFINITY) ? 0.0f : metal::exp(sv - m_new);
                p_reg[off] = p;
                l_sum += p;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            part_buf[r][lane4] = l_sum;
            threadgroup half *S_tile_h = (threadgroup half *)S_tile_f;
            for (uint off = 0; off < COLS_PER_LANE; ++off) {{
                S_tile_h[r * SPAD + j0 + off] = (half)p_reg[off];
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (lane4 == 0) {{
                float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : metal::exp(m_old - m_new);
                float total_sum = part_buf[r][0] + part_buf[r][1] + part_buf[r][2] + part_buf[r][3];
                row_m[r] = m_new;
                row_l[r] = alpha * row_l[r] + total_sum;
                diag_alpha[r][r & 7] = alpha;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 a_diag;
            simdgroup_load(a_diag, &diag_alpha[sg * 8][0], 8);
            simdgroup_half8x8 p_mat[KB_TILES];
            for (uint kb = 0; kb < KB_TILES; ++kb) {{
                simdgroup_load(p_mat[kb], &S_tile_h[sg * 8 * SPAD + kb * 8], SPAD);
            }}
            for (uint d8 = 0; d8 < D_TILES; ++d8) {{
                simdgroup_multiply(o_mat[d8], a_diag, o_mat[d8]);
                for (uint kb = 0; kb < KB_TILES; ++kb) {{
                    simdgroup_half8x8 v_sub;
                    simdgroup_load(v_sub, &KV_buf[kb * 8 * DPAD + d8 * 8], DPAD);
                    simdgroup_multiply_accumulate(o_mat[d8], p_mat[kb], v_sub, o_mat[d8]);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        // Stream 32-bit O accumulators out via S_tile_f in batches of 4 tile-columns (zero extra SRAM)
        for (uint d_chunk = 0; d_chunk < D_TILES; d_chunk += 4) {{
            uint n_cols = metal::min(4u, D_TILES - d_chunk);
            for (uint dc = 0; dc < n_cols; ++dc) {{
                simdgroup_store(o_mat[d_chunk + dc], &S_tile_f[sg * 8][dc * 8], SPAD);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint chunk_d = n_cols * 8;
            for (uint idx = tid; idx < BQ * chunk_d; idx += 128) {{
                uint r = idx / chunk_d;
                uint d_local = idx % chunk_d;
                uint q_row = q_start + r;
                if (q_row < L_q) {{
                    float inv_l = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f;
                    O[(bh * L_q + q_row) * D + d_chunk * 8 + d_local] = (T)(S_tile_f[r][d_local] * inv_l);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    """
    kernel = mx.fast.metal_kernel(
        name=f"fermat_flash_simd_fp16_d{head_dim}_c{causal_flag}",
        input_names=["Q", "K", "V", "shape_info", "scale_arr"],
        output_names=["O"],
        header=header,
        source=source,
    )
    _FLASH_SIMD_FP16_KERNEL_CACHE[key] = kernel
    return kernel


def _get_flash_simd_metal_kernel(head_dim: int, causal: bool):
    """Compile hardware simdgroup_float8x8 register-resident FlashAttention kernel."""
    key = (head_dim, causal)
    if key in _FLASH_SIMD_KERNEL_CACHE:
        return _FLASH_SIMD_KERNEL_CACHE[key]

    bk = 32 if head_dim <= 64 else 16
    kb_tiles = bk // 8
    d_tiles = head_dim // 8
    d_pad = head_dim + 4
    s_pad = bk + 4
    causal_flag = 1 if causal else 0
    cols_per_lane = bk // 4

    header = "#include <metal_simdgroup_matrix>\nusing namespace metal;\n"
    source = f"""
        constexpr uint BQ = 32;
        constexpr uint BK = {bk};
        constexpr uint D = {head_dim};
        constexpr uint DPAD = {d_pad};
        constexpr uint SPAD = {s_pad};
        constexpr uint D_TILES = {d_tiles};
        constexpr uint KB_TILES = {kb_tiles};
        constexpr uint COLS_PER_LANE = {cols_per_lane};
        constexpr bool CAUSAL = ({causal_flag} != 0);

        uint L_q = shape_info[0];
        uint L_k = shape_info[1];
        uint H_q = shape_info[2];
        uint H_kv = shape_info[3];
        uint gqa_ratio = shape_info[4];
        float scale = scale_arr[0];

        uint tid = thread_index_in_threadgroup; // 0..127 (4 simdgroups)
        uint sg = simdgroup_index_in_threadgroup; // 0..3
        uint q_start = threadgroup_position_in_grid.y * BQ;
        uint bh = threadgroup_position_in_grid.z;
        uint bh_kv = (bh / H_q) * H_kv + ((bh % H_q) / gqa_ratio);

        threadgroup float KV_tile[BQ][DPAD];
        threadgroup float KT_tile[D][SPAD];
        threadgroup float S_tile[BQ][SPAD];
        threadgroup float row_m[BQ];
        threadgroup float row_l[BQ];
        threadgroup float part_max[BQ][4];
        threadgroup float part_sum[BQ][4];
        threadgroup float diag_alpha[BQ][8];

        for (uint idx = tid; idx < BQ * D; idx += 128) {{
            uint r = idx / D;
            uint d = idx % D;
            uint q_row = q_start + r;
            KV_tile[r][d] = (q_row < L_q) ? ((float)Q[(bh * L_q + q_row) * D + d] * scale) : 0.0f;
        }}
        if (tid < BQ) {{
            row_m[tid] = -INFINITY;
            row_l[tid] = 0.0f;
        }}
        for (uint idx = tid; idx < BQ * 8; idx += 128) {{
            diag_alpha[idx / 8][idx % 8] = 0.0f;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 q_mat[D_TILES];
        simdgroup_float8x8 o_mat[D_TILES];
        for (uint d8 = 0; d8 < D_TILES; ++d8) {{
            simdgroup_load(q_mat[d8], &KV_tile[sg * 8][d8 * 8], DPAD);
            o_mat[d8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_limit = CAUSAL ? metal::min(L_k, q_start + BQ) : L_k;
        for (uint k_start = 0; k_start < k_limit; k_start += BK) {{
            for (uint idx = tid; idx < (BK * D) / 4; idx += 128) {{
                uint elem = idx * 4;
                uint k = elem / D;
                uint d = elem % D;
                uint k_row = k_start + k;
                if (k_row < L_k) {{
                    uint base = (bh_kv * L_k + k_row) * D + d;
                    KT_tile[d + 0][k] = (float)K[base + 0];
                    KT_tile[d + 1][k] = (float)K[base + 1];
                    KT_tile[d + 2][k] = (float)K[base + 2];
                    KT_tile[d + 3][k] = (float)K[base + 3];
                    KV_tile[k][d + 0] = (float)V[base + 0];
                    KV_tile[k][d + 1] = (float)V[base + 1];
                    KV_tile[k][d + 2] = (float)V[base + 2];
                    KV_tile[k][d + 3] = (float)V[base + 3];
                }} else {{
                    for (uint u = 0; u < 4; ++u) {{
                        KT_tile[d + u][k] = 0.0f;
                        KV_tile[k][d + u] = 0.0f;
                    }}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 s_mat[KB_TILES];
            for (uint kb = 0; kb < KB_TILES; ++kb) {{
                s_mat[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }}
            for (uint d8 = 0; d8 < D_TILES; ++d8) {{
                for (uint kb = 0; kb < KB_TILES; ++kb) {{
                    simdgroup_float8x8 k_sub;
                    simdgroup_load(k_sub, &KT_tile[d8 * 8][kb * 8], SPAD);
                    simdgroup_multiply_accumulate(s_mat[kb], q_mat[d8], k_sub, s_mat[kb]);
                }}
            }}
            for (uint kb = 0; kb < KB_TILES; ++kb) {{
                simdgroup_store(s_mat[kb], &S_tile[sg * 8][kb * 8], SPAD);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 4-way parallel online softmax per row across all 128 threads
            uint r = tid >> 2;
            uint lane4 = tid & 3;
            uint q_row = q_start + r;
            uint j0 = lane4 * COLS_PER_LANE;
            float l_max = -INFINITY;
            for (uint off = 0; off < COLS_PER_LANE; ++off) {{
                uint j = j0 + off;
                uint k_col = k_start + j;
                bool valid = (q_row < L_q) && (k_col < L_k) && (!CAUSAL || k_col <= q_row);
                float sv = valid ? S_tile[r][j] : -INFINITY;
                S_tile[r][j] = sv;
                l_max = metal::max(l_max, sv);
            }}
            part_max[r][lane4] = l_max;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float m_tilde = metal::max(
                metal::max(part_max[r][0], part_max[r][1]),
                metal::max(part_max[r][2], part_max[r][3])
            );
            float m_old = row_m[r];
            float m_new = metal::max(m_old, m_tilde);
            float l_sum = 0.0f;
            for (uint off = 0; off < COLS_PER_LANE; ++off) {{
                uint j = j0 + off;
                float sv = S_tile[r][j];
                float p = (sv == -INFINITY || m_new == -INFINITY) ? 0.0f : metal::exp(sv - m_new);
                S_tile[r][j] = p;
                l_sum += p;
            }}
            part_sum[r][lane4] = l_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (lane4 == 0) {{
                float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : metal::exp(m_old - m_new);
                float total_sum = part_sum[r][0] + part_sum[r][1] + part_sum[r][2] + part_sum[r][3];
                row_m[r] = m_new;
                row_l[r] = alpha * row_l[r] + total_sum;
                diag_alpha[r][r & 7] = alpha;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Rescale o_mat in-register via diagonal 8x8 multiply + accumulate P * V
            simdgroup_float8x8 a_diag;
            simdgroup_load(a_diag, &diag_alpha[sg * 8][0], 8);
            simdgroup_float8x8 p_mat[KB_TILES];
            for (uint kb = 0; kb < KB_TILES; ++kb) {{
                simdgroup_load(p_mat[kb], &S_tile[sg * 8][kb * 8], SPAD);
            }}
            for (uint d8 = 0; d8 < D_TILES; ++d8) {{
                simdgroup_multiply(o_mat[d8], a_diag, o_mat[d8]);
                for (uint kb = 0; kb < KB_TILES; ++kb) {{
                    simdgroup_float8x8 v_sub;
                    simdgroup_load(v_sub, &KV_tile[kb * 8][d8 * 8], DPAD);
                    simdgroup_multiply_accumulate(o_mat[d8], p_mat[kb], v_sub, o_mat[d8]);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        for (uint d8 = 0; d8 < D_TILES; ++d8) {{
            simdgroup_store(o_mat[d8], &KV_tile[sg * 8][d8 * 8], DPAD);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < BQ * D; idx += 128) {{
            uint r = idx / D;
            uint d = idx % D;
            uint q_row = q_start + r;
            if (q_row < L_q) {{
                float inv_l = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f;
                O[(bh * L_q + q_row) * D + d] = (T)(KV_tile[r][d] * inv_l);
            }}
        }}
    """
    kernel = mx.fast.metal_kernel(
        name=f"fermat_flash_simd_d{head_dim}_c{causal_flag}",
        input_names=["Q", "K", "V", "shape_info", "scale_arr"],
        output_names=["O"],
        header=header,
        source=source,
    )
    _FLASH_SIMD_KERNEL_CACHE[key] = kernel
    return kernel


def _get_flash_metal_kernel(head_dim: int, causal: bool):
    """Compile a head-dim and causal-specialized Metal online-softmax FlashAttention kernel."""
    key = (head_dim, causal)
    if key in _FLASH_KERNEL_CACHE:
        return _FLASH_KERNEL_CACHE[key]

    slices = (head_dim + 15) // 16
    causal_flag = 1 if causal else 0
    source = f"""
        constexpr uint BQ = 16;
        constexpr uint BK = 16;
        constexpr uint D = {head_dim};
        constexpr uint SLICES = {slices};
        constexpr bool CAUSAL = ({causal_flag} != 0);

        uint L_q = shape_info[0];
        uint L_k = shape_info[1];
        uint H_q = shape_info[2];
        uint H_kv = shape_info[3];
        uint gqa_ratio = shape_info[4];
        float scale = scale_arr[0];

        uint tx = thread_position_in_threadgroup.x;
        uint ty = thread_position_in_threadgroup.y;
        uint q_start = threadgroup_position_in_grid.y * BQ;
        uint q_row = q_start + ty;
        uint bh = threadgroup_position_in_grid.z;
        uint bh_kv = (bh / H_q) * H_kv + ((bh % H_q) / gqa_ratio);

        threadgroup float Q_tile[BQ][D];
        threadgroup float KV_tile[BK][D];
        threadgroup float S_tile[BQ][BK];

        // Load Q tile cooperatively into threadgroup SRAM once
        for (uint s = 0; s < SLICES; ++s) {{
            uint d = tx + 16 * s;
            if (d < D) {{
                Q_tile[ty][d] = (q_row < L_q) ? (float)Q[(bh * L_q + q_row) * D + d] : 0.0f;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float o_reg[SLICES];
        for (uint s = 0; s < SLICES; ++s) {{
            o_reg[s] = 0.0f;
        }}
        float m_i = -INFINITY;
        float l_i = 0.0f;

        uint k_limit = CAUSAL ? metal::min(L_k, q_start + BQ) : L_k;
        for (uint k_start = 0; k_start < k_limit; k_start += BK) {{
            uint k_load_row = k_start + ty;
            // Load K tile into KV_tile
            for (uint s = 0; s < SLICES; ++s) {{
                uint d = tx + 16 * s;
                if (d < D) {{
                    KV_tile[ty][d] = (k_load_row < L_k) ? (float)K[(bh_kv * L_k + k_load_row) * D + d] : 0.0f;
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint k_col = k_start + tx;
            if (q_row < L_q && k_col < L_k && (!CAUSAL || k_col <= q_row)) {{
                float acc = 0.0f;
                for (uint d = 0; d < D; ++d) {{
                    acc += Q_tile[ty][d] * KV_tile[tx][d];
                }}
                S_tile[ty][tx] = acc * scale;
            }} else {{
                S_tile[ty][tx] = -INFINITY;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Reuse KV_tile for V tile now that S_tile is computed
            for (uint s = 0; s < SLICES; ++s) {{
                uint d = tx + 16 * s;
                if (d < D) {{
                    KV_tile[ty][d] = (k_load_row < L_k) ? (float)V[(bh_kv * L_k + k_load_row) * D + d] : 0.0f;
                }}
            }}

            // Online softmax algebraic reassociation across row ty of S_tile
            float m_tilde = -INFINITY;
            for (uint j = 0; j < BK; ++j) {{
                m_tilde = metal::max(m_tilde, S_tile[ty][j]);
            }}
            float m_new = metal::max(m_i, m_tilde);
            float alpha = (m_i == -INFINITY || m_new == -INFINITY) ? 0.0f : metal::exp(m_i - m_new);
            float p_vals[BK];
            float row_sum = 0.0f;
            for (uint j = 0; j < BK; ++j) {{
                float s_val = S_tile[ty][j];
                float p = (s_val == -INFINITY || m_new == -INFINITY) ? 0.0f : metal::exp(s_val - m_new);
                p_vals[j] = p;
                row_sum += p;
            }}
            float l_new = alpha * l_i + row_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint s = 0; s < SLICES; ++s) {{
                uint d = tx + 16 * s;
                if (d < D) {{
                    float pv = 0.0f;
                    for (uint j = 0; j < BK; ++j) {{
                        pv += p_vals[j] * KV_tile[j][d];
                    }}
                    o_reg[s] = o_reg[s] * alpha + pv;
                }}
            }}
            m_i = m_new;
            l_i = l_new;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        if (q_row < L_q) {{
            float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            for (uint s = 0; s < SLICES; ++s) {{
                uint d = tx + 16 * s;
                if (d < D) {{
                    O[(bh * L_q + q_row) * D + d] = (T)(o_reg[s] * inv_l);
                }}
            }}
        }}
    """
    kernel = mx.fast.metal_kernel(
        name=f"fermat_flash_attn_d{head_dim}_c{causal_flag}",
        input_names=["Q", "K", "V", "shape_info", "scale_arr"],
        output_names=["O"],
        source=source,
    )
    _FLASH_KERNEL_CACHE[key] = kernel
    return kernel


def _validate_attention_inputs(
    Q: mx.array, K: mx.array, V: mx.array
) -> tuple[mx.array, mx.array, mx.array, bool, int, int, int, int, int]:
    """Validate and normalize (B, H, L, D) or (B, L, D) inputs, supporting GQA."""
    if Q.ndim not in (3, 4) or K.ndim != Q.ndim or V.ndim != Q.ndim:
        raise ValueError(
            f"Expected matching 3D or 4D tensors for Q, K, V; got {Q.shape}, {K.shape}, {V.shape}"
        )
    squeezed = Q.ndim == 3
    if squeezed:
        Q = Q[:, None, :, :]
        K = K[:, None, :, :]
        V = V[:, None, :, :]

    B, H_q, L_q, D = Q.shape
    Bk, H_kv, L_k, Dk = K.shape
    Bv, H_v, Lv, Dv = V.shape
    if (Bk, Dk) != (B, D) or (Bv, H_v, Lv, Dv) != (B, H_kv, L_k, D):
        raise ValueError(
            f"Incompatible Q/K/V shapes: Q={Q.shape}, K={K.shape}, V={V.shape}"
        )
    if H_kv <= 0 or H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv})")
    return Q, K, V, squeezed, B, H_q, H_kv, L_q, D


def _get_flash_decode_lq1_metal_kernel(head_dim: int, single_split: bool):
    """Split-KV GQA Metal FlashDecode kernel for single-token decode (L_q == 1).

    Vectorizes Q/K/V loads via ``vec<T, D/32>``, accumulates dot-products via ``metal::dot``,
    uses native 1-cycle ``metal::fast::exp2`` in base-2 softmax, and distributes splits
    across ``BH_q * n_splits`` concurrent threadgroups.
    """
    key = (head_dim, single_split)
    if key in _FLASH_DECODE_LQ1_CACHE:
        return _FLASH_DECODE_LQ1_CACHE[key]

    d_per_lane = head_dim // 32
    fvec = f"float{d_per_lane}"
    tvec = f"vec<T, {d_per_lane}>"
    n_warps = 4
    if single_split:
        output_names = ["Out"]
        write_block = f"""
        float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        *(device {tvec}*)(Out + bh_q * {head_dim}u + lane * {d_per_lane}u) = {tvec}(acc * inv_l);"""
    else:
        output_names = ["PartO", "PartM", "PartL"]
        write_block = f"""
        uint p_idx = bh_q * n_splits + split_idx;
        if (lane == 0u) {{
            PartM[p_idx] = m_tot;
            PartL[p_idx] = l_tot;
        }}
        *(device {fvec}*)(PartO + p_idx * {head_dim}u + lane * {d_per_lane}u) = acc;"""

    source = f"""
        constexpr uint HEAD_DIM = {head_dim}u;
        constexpr uint N_WARPS = {n_warps}u;
        constexpr uint D_PER_LANE = {d_per_lane}u;

        uint L_k = info[0];
        uint gqa_ratio = info[1];
        uint n_splits = info[2];
        float scale_log2 = scale_buf[0];

        uint split_idx = threadgroup_position_in_grid.x;
        uint bh_q = threadgroup_position_in_grid.y;
        uint bh_kv = bh_q / gqa_ratio;

        uint lid = thread_position_in_threadgroup.x;
        uint warp = lid >> 5;
        uint lane = lid & 31u;
        uint lane_off = lane * D_PER_LANE;

        {fvec} q_vec = {fvec}(*(const device {tvec}*)(Qf + bh_q * HEAD_DIM + lane_off));

        uint chunk = (L_k + n_splits - 1u) / n_splits;
        uint t_start = split_idx * chunk;
        uint t_end = min(t_start + chunk, L_k);
        uint kv_head_off = bh_kv * L_k * HEAD_DIM + lane_off;

        float m_w = -INFINITY;
        float l_w = 0.0f;
        {fvec} o_w = {fvec}(0.0f);

        for (uint t = t_start + warp; t < t_end; t += N_WARPS) {{
            uint kv_off = kv_head_off + t * HEAD_DIM;
            {fvec} k_vec = {fvec}(*(const device {tvec}*)(Kf + kv_off));
            float dot = metal::dot(q_vec, k_vec);
            float score = metal::simd_sum(dot) * scale_log2;
            float m_new = metal::max(m_w, score);
            float alpha = (l_w > 0.0f) ? metal::fast::exp2(m_w - m_new) : 0.0f;
            float p = metal::fast::exp2(score - m_new);
            m_w = m_new;
            l_w = l_w * alpha + p;
            {fvec} v_vec = {fvec}(*(const device {tvec}*)(Vf + kv_off));
            o_w = o_w * alpha + p * v_vec;
        }}

        threadgroup float sh_m[N_WARPS];
        threadgroup float sh_l[N_WARPS];
        threadgroup {fvec} sh_o[N_WARPS * 32u];

        if (lane == 0u) {{
            sh_m[warp] = m_w;
            sh_l[warp] = l_w;
        }}
        sh_o[warp * 32u + lane] = o_w;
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
                    acc += sh_o[w * 32u + lane] * sc;
                }}
            }}
            {write_block}
        }}
    """
    kernel = mx.fast.metal_kernel(
        name=f"fermat_flash_decode_lq1_d{head_dim}_{'s' if single_split else 'm'}",
        input_names=["Qf", "Kf", "Vf", "info", "scale_buf"],
        output_names=output_names,
        source=source,
        ensure_row_contiguous=True,
    )
    _FLASH_DECODE_LQ1_CACHE[key] = kernel
    return kernel


def _get_flash_decode_reduce_metal_kernel(head_dim: int):
    """Reduce split-KV partial base-2 softmax states into final attention output."""
    if head_dim in _FLASH_DECODE_REDUCE_CACHE:
        return _FLASH_DECODE_REDUCE_CACHE[head_dim]

    d_per_lane = head_dim // 32
    fvec = f"float{d_per_lane}"
    tvec = f"vec<T, {d_per_lane}>"
    source = f"""
        constexpr uint HEAD_DIM = {head_dim}u;
        constexpr uint D_PER_LANE = {d_per_lane}u;

        uint bh_q = threadgroup_position_in_grid.y;
        uint lane = thread_position_in_threadgroup.x;
        uint n_splits = info[0];

        uint base = bh_q * n_splits;
        float m_glob = -INFINITY;
        for (uint s = 0u; s < n_splits; ++s) {{
            if (PartL[base + s] > 0.0f) {{
                m_glob = metal::max(m_glob, PartM[base + s]);
            }}
        }}

        float l_glob = 0.0f;
        {fvec} acc = {fvec}(0.0f);
        for (uint s = 0u; s < n_splits; ++s) {{
            float lv = PartL[base + s];
            if (lv > 0.0f) {{
                float sc = metal::fast::exp2(PartM[base + s] - m_glob);
                l_glob += lv * sc;
                acc += *(const device {fvec}*)(PartO + (base + s) * HEAD_DIM + lane * D_PER_LANE) * sc;
            }}
        }}

        float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
        *(device {tvec}*)(Out + bh_q * HEAD_DIM + lane * D_PER_LANE) = {tvec}(acc * inv_l);
    """
    kernel = mx.fast.metal_kernel(
        name=f"fermat_flash_decode_reduce_d{head_dim}",
        input_names=["PartO", "PartM", "PartL", "info"],
        output_names=["Out"],
        source=source,
        ensure_row_contiguous=True,
    )
    _FLASH_DECODE_REDUCE_CACHE[head_dim] = kernel
    return kernel


def _flash_decode_lq1_fwd(
    Qf: mx.array,
    Kf: mx.array,
    Vf: mx.array,
    B: int,
    H_q: int,
    H_kv: int,
    L_k: int,
    gqa_ratio: int,
    D: int,
    scale: float,
    work_dtype: mx.Dtype,
) -> mx.array:
    """Execute split-KV Metal FlashDecode for L_q == 1 across arbitrary GQA ratios."""
    BH_q = B * H_q
    BH_kv = B * H_kv
    if L_k <= 256:
        n_splits = 1
    else:
        n_splits = min(16, max(1, (L_k + 255) // 256))
        if BH_q * n_splits < 128 and L_k >= 1024:
            n_splits = min(32, max(n_splits, (L_k + 127) // 128))

    info = mx.array([L_k, gqa_ratio, n_splits], dtype=mx.uint32)
    scale_log2_arr = mx.array([scale * 1.4426950408889634], dtype=mx.float32)

    q_flat = Qf.reshape(BH_q * D)
    k_flat = Kf.reshape(BH_kv * L_k * D)
    v_flat = Vf.reshape(BH_kv * L_k * D)

    if n_splits == 1:
        k1 = _get_flash_decode_lq1_metal_kernel(D, single_split=True)
        (out_flat,) = k1(
            inputs=[q_flat, k_flat, v_flat, info, scale_log2_arr],
            template=[("T", work_dtype)],
            output_shapes=[(BH_q * D,)],
            output_dtypes=[work_dtype],
            grid=(128, BH_q, 1),
            threadgroup=(128, 1, 1),
        )
    else:
        k1 = _get_flash_decode_lq1_metal_kernel(D, single_split=False)
        part_o, part_m, part_l = k1(
            inputs=[q_flat, k_flat, v_flat, info, scale_log2_arr],
            template=[("T", work_dtype)],
            output_shapes=[(BH_q * n_splits * D,), (BH_q * n_splits,), (BH_q * n_splits,)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
            grid=(128 * n_splits, BH_q, 1),
            threadgroup=(128, 1, 1),
        )
        k2 = _get_flash_decode_reduce_metal_kernel(D)
        reduce_info = mx.array([n_splits], dtype=mx.uint32)
        (out_flat,) = k2(
            inputs=[part_o, part_m, part_l, reduce_info],
            template=[("T", work_dtype)],
            output_shapes=[(BH_q * D,)],
            output_dtypes=[work_dtype],
            grid=(32, BH_q, 1),
            threadgroup=(32, 1, 1),
        )
    return out_flat.reshape(B, H_q, 1, D)


def _flash_metal_fwd(Q: mx.array, K: mx.array, V: mx.array, causal: bool, scale: float) -> mx.array:
    """Launch custom Metal FlashAttention kernel on (B, H_q, L_q, D) / (B, H_kv, L_k, D) tensors."""
    Q, K, V, squeezed, B, H_q, H_kv, L_q, D = _validate_attention_inputs(Q, K, V)
    L_k = K.shape[2]
    gqa_ratio = H_q // H_kv
    out_dtype = Q.dtype
    work_dtype = mx.result_type(Q, K, V)
    if Q.dtype != work_dtype:
        Q = Q.astype(work_dtype)
    if K.dtype != work_dtype:
        K = K.astype(work_dtype)
    if V.dtype != work_dtype:
        V = V.astype(work_dtype)

    BH_q = B * H_q
    BH_kv = B * H_kv
    Qf = Q.reshape(BH_q, L_q, D)
    Kf = K.reshape(BH_kv, L_k, D)
    Vf = V.reshape(BH_kv, L_k, D)
    shape_info = mx.array([L_q, L_k, H_q, H_kv, gqa_ratio], dtype=mx.uint32)
    scale_arr = mx.array([scale], dtype=mx.float32)

    if L_q == 1 and (not causal or L_k == 1) and D in (64, 128):
        out = _flash_decode_lq1_fwd(Qf, Kf, Vf, B, H_q, H_kv, L_k, gqa_ratio, D, scale, work_dtype)
        if out.dtype != out_dtype:
            out = out.astype(out_dtype)
        return out.squeeze(1) if squeezed else out

    if D % 8 == 0 and 8 <= D <= 128:
        # Only float16 uses simdgroup_half8x8 tiles; bfloat16 and float32 use FP32-tile SRAM to avoid FP16 overflow.
        if work_dtype == mx.float16:
            kernel = _get_flash_simd_fp16_metal_kernel(D, causal)
        else:
            kernel = _get_flash_simd_metal_kernel(D, causal)
        num_q_tiles = (L_q + 31) // 32
        out = kernel(
            inputs=[Qf, Kf, Vf, shape_info, scale_arr],
            template=[("T", work_dtype)],
            grid=(128, num_q_tiles, BH_q),
            threadgroup=(128, 1, 1),
            output_shapes=[(BH_q, L_q, D)],
            output_dtypes=[work_dtype],
        )[0]
    else:
        kernel = _get_flash_metal_kernel(D, causal)
        grid_y = ((L_q + 15) // 16) * 16
        out = kernel(
            inputs=[Qf, Kf, Vf, shape_info, scale_arr],
            template=[("T", work_dtype)],
            grid=(16, grid_y, BH_q),
            threadgroup=(16, 16, 1),
            output_shapes=[(BH_q, L_q, D)],
            output_dtypes=[work_dtype],
        )[0]
    out = out.reshape(B, H_q, L_q, D)
    if out.dtype != out_dtype:
        out = out.astype(out_dtype)
    return out[:, 0, :, :] if squeezed else out


def _flash_tiled_backward(
    Q: mx.array,
    K: mx.array,
    V: mx.array,
    O: mx.array,
    dO: mx.array,
    causal: bool,
    scale: float,
    block_q: int = 128,
) -> tuple[mx.array, mx.array, mx.array]:
    """Memory-efficient chunked exact VJP for FlashAttention (including GQA reduction)."""
    squeezed = False
    if Q.ndim == 3:
        Q, K, V, O, dO = Q[:, None], K[:, None], V[:, None], O[:, None], dO[:, None]
        squeezed = True

    B, H_q, L_q, D = Q.shape
    H_kv = K.shape[1]
    L_k = K.shape[2]
    gqa_ratio = H_q // H_kv
    q_dtype, k_dtype, v_dtype = Q.dtype, K.dtype, V.dtype
    dQ_chunks = []
    dK = mx.zeros(K.shape, dtype=mx.float32)
    dV = mx.zeros(V.shape, dtype=mx.float32)

    for q0 in range(0, L_q, block_q):
        q1 = min(q0 + block_q, L_q)
        q_blk = q1 - q0
        Qb = Q[:, :, q0:q1, :].astype(mx.float32)
        Ob = O[:, :, q0:q1, :].astype(mx.float32)
        dOb = dO[:, :, q0:q1, :].astype(mx.float32)
        k_lim = min(L_k, q1) if causal else L_k
        Kb = K[:, :, :k_lim, :].astype(mx.float32)
        Vb = V[:, :, :k_lim, :].astype(mx.float32)

        if gqa_ratio > 1:
            Qb = Qb.reshape(B, H_kv, gqa_ratio, q_blk, D)
            Ob = Ob.reshape(B, H_kv, gqa_ratio, q_blk, D)
            dOb = dOb.reshape(B, H_kv, gqa_ratio, q_blk, D)
            Kb = Kb[:, :, None, :, :]
            Vb = Vb[:, :, None, :, :]

        S = mx.matmul(Qb, Kb.swapaxes(-1, -2)) * scale
        if causal:
            q_idx = mx.arange(q0, q1)[:, None]
            k_idx = mx.arange(0, k_lim)[None, :]
            S = mx.where(k_idx <= q_idx, S, mx.array(-1e9, dtype=mx.float32))

        P = mx.softmax(S, axis=-1)
        dVb = mx.matmul(P.swapaxes(-1, -2), dOb)
        dP = mx.matmul(dOb, Vb.swapaxes(-1, -2))
        row_dot = mx.sum(Ob * dOb, axis=-1, keepdims=True)
        dS = P * (dP - row_dot) * scale
        dQb = mx.matmul(dS, Kb)
        dKb = mx.matmul(dS.swapaxes(-1, -2), Qb)

        if gqa_ratio > 1:
            dQb = dQb.reshape(B, H_q, q_blk, D)
            dKb = mx.sum(dKb, axis=2)
            dVb = mx.sum(dVb, axis=2)

        dQ_chunks.append(dQb)
        if k_lim == L_k:
            dK = dK + dKb
            dV = dV + dVb
        else:
            pad_k = L_k - k_lim
            dK = dK + mx.pad(dKb, [(0, 0), (0, 0), (0, pad_k), (0, 0)])
            dV = dV + mx.pad(dVb, [(0, 0), (0, 0), (0, pad_k), (0, 0)])

    dQ = mx.concatenate(dQ_chunks, axis=2).astype(q_dtype)
    dK = dK.astype(k_dtype)
    dV = dV.astype(v_dtype)
    if squeezed:
        return dQ[:, 0], dK[:, 0], dV[:, 0]
    return dQ, dK, dV


def _flash_sdpa_fwd(Q: mx.array, K: mx.array, V: mx.array, causal: bool, scale: float) -> mx.array:
    """Dispatch FlashAttention to MLX's native SDPA kernel with GQA and exact mask alignment."""
    Q, K, V, squeezed, _, _, _, L_q, _ = _validate_attention_inputs(Q, K, V)
    L_k = K.shape[2]
    out_dtype = Q.dtype
    work_dtype = mx.result_type(Q, K, V)
    if Q.dtype != work_dtype:
        Q = Q.astype(work_dtype)
    if K.dtype != work_dtype:
        K = K.astype(work_dtype)
    if V.dtype != work_dtype:
        V = V.astype(work_dtype)

    if not causal:
        mask = None
    elif L_q == L_k:
        mask = "causal"
    else:
        # Match top-left causal semantics (k <= q) across arbitrary L_q != L_k shapes.
        mask = mx.arange(L_q)[:, None] >= mx.arange(L_k)[None, :]

    out = mx.fast.scaled_dot_product_attention(Q, K, V, scale=scale, mask=mask)
    if out.dtype != out_dtype:
        out = out.astype(out_dtype)
    return out[:, 0, :, :] if squeezed else out


def flash_tiled_attention(
    Q: mx.array,
    K: mx.array,
    V: mx.array,
    causal: bool = False,
    scale: Optional[float] = None,
    backend: Literal["metal", "sdpa", "auto"] = "auto",
) -> mx.array:
    """Exact IO-aware FlashAttention supporting GQA, bfloat16-safe tiles, and SDPA dispatch.

    Args:
        Q: Query tensor of shape ``(B, H_q, L_q, D)`` or ``(B, L_q, D)``.
        K: Key tensor of shape ``(B, H_kv, L_k, D)`` or ``(B, L_k, D)`` with ``H_q % H_kv == 0``.
        V: Value tensor of shape ``(B, H_kv, L_k, D)`` or ``(B, L_k, D)``.
        causal: Whether to apply top-left causal masking (``k_col <= q_row``).
            When decoding/appending into a KV cache where ``L_q < L_k`` queries occupy
            trailing positions ``[L_k - L_q, L_k)``, callers should pass ``causal=False``
            for ``L_q == 1`` or apply a bottom-right mask (as ``FermatAttention`` does).
        scale: Optional softmax scale (defaults to ``1 / sqrt(D)``).
        backend: ``"auto"`` (default: routes ``D in (64, 128)`` or ``L_q == 1`` to native
            ``mx.fast.scaled_dot_product_attention`` and other shapes to Metal),
            ``"sdpa"``, or ``"metal"`` (custom SRAM kernel + chunked VJP).
    """
    _, _, _, _, _, _, _, L_q, D = _validate_attention_inputs(Q, K, V)
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)

    if not _has_metal():
        use_sdpa = hasattr(mx.fast, "scaled_dot_product_attention")
    elif backend == "metal":
        use_sdpa = False
    elif backend == "sdpa":
        use_sdpa = hasattr(mx.fast, "scaled_dot_product_attention")
    elif backend == "auto":
        use_sdpa = hasattr(mx.fast, "scaled_dot_product_attention") and (D in (64, 128) or L_q == 1)
    else:
        raise ValueError(f"Unsupported backend: {backend!r}; expected 'metal', 'sdpa', or 'auto'")

    if use_sdpa:
        return _flash_sdpa_fwd(Q, K, V, causal=causal, scale=sc)

    @mx.custom_function
    def _fn(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        return _flash_metal_fwd(q, k, v, causal=causal, scale=sc)

    @_fn.vjp
    def _vjp(primals, cotangent, output):
        q, k, v = primals
        return _flash_tiled_backward(q, k, v, output, cotangent, causal=causal, scale=sc)

    return _fn(Q, K, V)


# Exact Lavin & Gray (2016) Winograd F(2x2, 3x3) polynomial-CRT transform matrices
_G_WINO = mx.array(
    [
        [1.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.0, 0.0, 1.0],
    ],
    dtype=mx.float32,
)
_BT_WINO = mx.array(
    [
        [1.0, 0.0, -1.0, 0.0],
        [0.0, 1.0, 1.0, 0.0],
        [0.0, -1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, -1.0],
    ],
    dtype=mx.float32,
)
_AT_WINO = mx.array(
    [
        [1.0, 1.0, 1.0, 0.0],
        [0.0, 1.0, -1.0, -1.0],
    ],
    dtype=mx.float32,
)


@mx.compile
def _winograd_transform_filters(weight: mx.array) -> mx.array:
    """Transform (C_out, 3, 3, C_in) filters -> (16, C_out, C_in) via U = G g G^T."""
    # weight_perm: (C_out, C_in, 3, 3)
    g = weight.transpose(0, 3, 1, 2)
    u = mx.matmul(mx.matmul(_G_WINO, g), _G_WINO.T)  # (C_out, C_in, 4, 4)
    return u.reshape(weight.shape[0], weight.shape[3], 16).transpose(2, 0, 1)


def _winograd_bt_1d(x: list[mx.array]) -> list[mx.array]:
    """Exact Lavin & Gray 1D input transform B^T d using 4 additions (no matmul)."""
    return [x[0] - x[2], x[1] + x[2], x[2] - x[1], x[1] - x[3]]


def _winograd_at_1d(m: list[mx.array]) -> list[mx.array]:
    """Exact Lavin & Gray 1D output transform A^T m using 4 additions (no matmul)."""
    return [m[0] + m[1] + m[2], m[1] - m[2] - m[3]]


@mx.compile
def _winograd_2x2_forward(x_pad: mx.array, U: mx.array, H_out: int, W_out: int) -> mx.array:
    """Execute minimal F(2x2, 3x3) Winograd 2D convolution using fused addition transforms."""
    B, Hp, Wp, C_in = x_pad.shape
    th = (H_out + 1) // 2
    tw = (W_out + 1) // 2

    req_h = th * 2 + 2
    req_w = tw * 2 + 2
    if Hp < req_h or Wp < req_w:
        x_pad = mx.pad(x_pad, [(0, 0), (0, req_h - Hp), (0, req_w - Wp), (0, 0)])

    # 1D horizontal input transform along each of 4 vertical tile rows (no matmul!)
    # Each d[dy][dx] has shape (B, th, tw, C_in)
    horiz: list[list[mx.array]] = []
    for dy in range(4):
        cols = [x_pad[:, dy : dy + 2 * th : 2, dx : dx + 2 * tw : 2, :] for dx in range(4)]
        horiz.append(_winograd_bt_1d(cols))

    # 1D vertical input transform along columns -> 16 transformed planes of shape (B*th*tw, C_in)
    V_planes: list[mx.array] = []
    for col_idx in range(4):
        v_col = _winograd_bt_1d([horiz[row_idx][col_idx] for row_idx in range(4)])
        for row_idx in range(4):
            V_planes.append(v_col[row_idx].reshape(B * th * tw, C_in))

    # Reorder so V_batch[r*4 + c] matches U[r*4 + c]: row r, col c
    V_ordered = [V_planes[c * 4 + r] for r in range(4) for c in range(4)]
    V_batch = mx.stack(V_ordered, axis=0)  # (16, B*th*tw, C_in)

    # 16 batched GEMMs across transformed domain points (2.25x fewer multiplies!)
    M_batch = mx.matmul(V_batch, U.swapaxes(-1, -2))  # (16, B*th*tw, C_out)
    C_out = M_batch.shape[-1]

    # Output transform Y = A^T M A using pure fused additions
    m_rows = []
    for r in range(4):
        m_rows.append(_winograd_at_1d([M_batch[r * 4 + c] for c in range(4)]))
    y00, y10 = _winograd_at_1d([m_rows[0][0], m_rows[1][0], m_rows[2][0], m_rows[3][0]])
    y01, y11 = _winograd_at_1d([m_rows[0][1], m_rows[1][1], m_rows[2][1], m_rows[3][1]])

    # Interleave 2x2 tiles -> (B, th, 2, tw, 2, C_out) -> (B, 2*th, 2*tw, C_out)
    top_row = mx.stack([y00, y01], axis=1)   # (N_tiles, 2, C_out)
    bot_row = mx.stack([y10, y11], axis=1)   # (N_tiles, 2, C_out)
    grid = mx.stack([top_row, bot_row], axis=1).reshape(B, th, tw, 2, 2, C_out)
    out = grid.transpose(0, 1, 3, 2, 4, 5).reshape(B, th * 2, tw * 2, C_out)
    return out[:, :H_out, :W_out, :]


class WinogradConv2d(nn.Module):
    """3x3 2D convolution using Lavin & Gray (2016) Winograd F(2x2, 3x3) polynomial CRT.

    Expects NHWC input ``(B, H, W, C_in)`` matching MLX ``nn.Conv2d`` conventions,
    reducing scalar multiplications by 2.25x (4 multiplies per output vs 9 naive).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        padding: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.padding = padding

        scale = math.sqrt(1.0 / (9 * in_channels))
        # Shape matches mx.conv2d weight layout: (C_out, kH, kW, C_in)
        self.weight = mx.random.normal((out_channels, 3, 3, in_channels)) * scale
        self.bias = mx.zeros((out_channels,)) if bias else None
        self._cached_U: Optional[mx.array] = None

    def freeze_filters(self) -> None:
        """Pre-transform filters U = G g G^T once for zero-overhead inference."""
        self._cached_U = _winograd_transform_filters(self.weight)
        mx.eval(self._cached_U)

    def __call__(self, x: mx.array) -> mx.array:
        B, H, W, C = x.shape
        if C != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {C}")
        p = self.padding
        H_out = H + 2 * p - 2
        W_out = W + 2 * p - 2
        x_pad = mx.pad(x, [(0, 0), (p, p), (p, p), (0, 0)]) if p > 0 else x
        U = self._cached_U if self._cached_U is not None else _winograd_transform_filters(self.weight)
        out = _winograd_2x2_forward(x_pad, U, H_out, W_out)
        if self.bias is not None:
            out = out + self.bias
        return out
