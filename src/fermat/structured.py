"""Pillar 3: Structured Monarch Matrices & Custom-Metal Walsh-Hadamard Incoherence Quantization.

Implements:
- Dao et al. (2022), "Monarch: Expressive Structured Matrices for Efficient and
  Accurate Training" (ICML 2022, arXiv:2204.00595) -> O(D * sqrt(D)) compute & params.
- Tseng et al. (2024), "QuIP#: Even Better LLM Quantization with Hadamard Incoherence
  and Lattice Codebooks" (ICML 2024, arXiv:2402.04396) -> Custom Metal SRAM FWHT kernel
  + 4-bit incoherent GPU quantized matmul via mx.quantized_matmul.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import scipy.linalg

_FWHT_KERNEL_CACHE: dict[tuple[int, bool], object] = {}
_SIGNED_FWHT_KERNEL_CACHE: dict[tuple[int, int, bool, bool], object] = {}
_SWIGLU_RHT_KERNEL_CACHE: dict[tuple[int, int], object] = {}
_RHT_SIGN_CACHE: dict[tuple[int, int], mx.array] = {}
_GPTQ_GROUP_FN_CACHE: dict[tuple[int, int], object] = {}
_GPTQ_ACT_ORDER_BLOCK_CACHE: dict[tuple[int, int], object] = {}
_KRONECKER_Q_NP_CACHE: dict[int, np.ndarray] = {}
_KRONECKER_Q_MX_CACHE: dict[tuple[int, mx.Dtype], mx.array] = {}
_ROWS_SHAPE_CACHE: dict[int, mx.array] = {}

_SHUFFLE_FWHT_DIMS = (32, 64, 128, 256, 512)
_SHUFFLE_FWHT_N_SG = 4


def _get_rows_shape(rows: int) -> mx.array:
    arr = _ROWS_SHAPE_CACHE.get(rows)
    if arr is None:
        arr = mx.array([int(rows)], dtype=mx.uint32)
        mx.eval(arr)
        if len(_ROWS_SHAPE_CACHE) >= 512:
            _ROWS_SHAPE_CACHE.clear()
        _ROWS_SHAPE_CACHE[rows] = arr
    return arr


def _build_paley2_hadamard(m: int) -> np.ndarray:
    """Construct exact symmetric orthogonal Paley Type II Hadamard matrix H_m in {-1, +1}^{m x m}."""
    if m == 12:
        p = 5
        sq = {(a * a) % p for a in range(1, p)}
        C = np.zeros((p + 1, p + 1), dtype=np.int32)
        C[0, 1:] = 1
        C[1:, 0] = 1
        for i in range(p):
            for j in range(p):
                if i != j:
                    C[i + 1, j + 1] = 1 if ((i - j) % p) in sq else -1
    elif m == 20:
        # GF(3^2) with irreducible polynomial x^2 + 1 over GF(3)
        gf9 = [(a, b) for a in range(3) for b in range(3)]
        sq9 = {((u[0] * u[0] - u[1] * u[1]) % 3, (2 * u[0] * u[1]) % 3) for u in gf9 if u != (0, 0)}
        C = np.zeros((10, 10), dtype=np.int32)
        C[0, 1:] = 1
        C[1:, 0] = 1
        for i, ui in enumerate(gf9):
            for j, uj in enumerate(gf9):
                if i != j:
                    diff = ((ui[0] - uj[0]) % 3, (ui[1] - uj[1]) % 3)
                    C[i + 1, j + 1] = 1 if diff in sq9 else -1
    elif m == 28:
        p = 13
        sq = {(a * a) % p for a in range(1, p)}
        C = np.zeros((p + 1, p + 1), dtype=np.int32)
        C[0, 1:] = 1
        C[1:, 0] = 1
        for i in range(p):
            for j in range(p):
                if i != j:
                    C[i + 1, j + 1] = 1 if ((i - j) % p) in sq else -1
    else:
        raise ValueError(f"Unsupported Paley Type II Hadamard order {m}; expected 12, 20, or 28")

    n = C.shape[0]
    H = np.zeros((2 * n, 2 * n), dtype=np.float64)
    blk_z = np.array([[1.0, -1.0], [-1.0, -1.0]], dtype=np.float64)
    blk_p = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float64)
    blk_n = np.array([[-1.0, -1.0], [-1.0, 1.0]], dtype=np.float64)
    for i in range(n):
        for j in range(n):
            v = int(C[i, j])
            H[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = blk_z if v == 0 else (blk_p if v == 1 else blk_n)
    return H


HADAMARD_12: np.ndarray = _build_paley2_hadamard(12)
HADAMARD_20: np.ndarray = _build_paley2_hadamard(20)
HADAMARD_28: np.ndarray = _build_paley2_hadamard(28)


def get_kronecker_hadamard_base(m: int, normalize: bool = True) -> np.ndarray:
    """Return exact symmetric Hadamard matrix H_m (or orthonormal H_m / sqrt(m)) for m in {1, 12, 20, 28}."""
    if m == 1:
        return np.array([[1.0]], dtype=np.float64)
    base = {12: HADAMARD_12, 20: HADAMARD_20, 28: HADAMARD_28}.get(m)
    if base is None:
        raise ValueError(f"Unsupported base Hadamard order {m}; expected 1, 12, 20, or 28")
    if not normalize:
        return base
    q = _KRONECKER_Q_NP_CACHE.get(m)
    if q is None:
        q = np.ascontiguousarray(base / math.sqrt(float(m)), dtype=np.float32)
        _KRONECKER_Q_NP_CACHE[m] = q
    return q


def _get_kronecker_q_mx(m: int, dtype: mx.Dtype) -> mx.array:
    key = (m, dtype)
    arr = _KRONECKER_Q_MX_CACHE.get(key)
    if arr is None:
        arr = mx.array(get_kronecker_hadamard_base(m, normalize=True), dtype=dtype)
        mx.eval(arr)
        _KRONECKER_Q_MX_CACHE[key] = arr
    return arr


def kronecker_hadamard_factor(dim: int) -> Optional[tuple[int, int]]:
    """Factor ``dim = m * 2^k`` with ``m in {1, 12, 20, 28}`` for full-dimension Kronecker Hadamard."""
    if dim <= 0:
        return None
    if (dim & (dim - 1)) == 0:
        return 1, dim
    pow2_max = dim & -dim
    odd = dim // pow2_max
    m = 4 * odd
    if m in (12, 20, 28) and pow2_max >= 4:
        return m, pow2_max // 4
    return None


def _build_shuffle_butterfly_code(D: int) -> str:
    """Generate zero-barrier, zero-SRAM register + simd_shuffle_xor FWHT stages for D in {32..512}."""
    E = D // 32
    lines: list[str] = []
    h = 1
    while h < E:
        if h == 1:
            lines.append(
                f"for (uint i = 0u; i < {E}u; i += 2u) {{ "
                f"float a = v[i]; float b = v[i + 1u]; v[i] = a + b; v[i + 1u] = a - b; }}"
            )
        else:
            lines.append(
                f"for (uint i = 0u; i < {E}u; i += {2 * h}u) {{ "
                f"for (uint o = 0u; o < {h}u; ++o) {{ "
                f"float a = v[i + o]; float b = v[i + o + {h}u]; "
                f"v[i + o] = a + b; v[i + o + {h}u] = a - b; }} }}"
            )
        h <<= 1
    lines.append(
        f"for (ushort m = 1; m <= 16; m <<= 1) {{\n"
        f"            bool hi = (lane & m) != 0;\n"
        f"#pragma unroll\n"
        f"            for (uint i = 0u; i < {E}u; ++i) {{\n"
        f"                float p = simd_shuffle_xor(v[i], m);\n"
        f"                v[i] = hi ? (p - v[i]) : (v[i] + p);\n"
        f"            }}\n"
        f"        }}"
    )
    return "\n        ".join(lines)


def _build_shuffle_io_code(
    D: int, *, with_sign: bool, inverse: bool, fused_swiglu: bool
) -> tuple[str, str]:
    """Generate vectorized register loads and stores for zero-barrier shuffle FWHT / fused SwiGLU-RHT."""
    E = D // 32
    if E == 1:
        if fused_swiglu:
            load = (
                "float g = (float)gate[base];\n"
                "        float eg = metal::exp(-metal::abs(g));\n"
                "        float sig = (g >= 0.0f) ? (1.0f / (1.0f + eg)) : (eg / (1.0f + eg));\n"
                "        v[0] = (g * sig * (float)up[base]) * (float)sign[sbase];"
            )
        elif with_sign and not inverse:
            load = "v[0] = (float)x[base] * (float)sign[sbase];"
        else:
            load = "v[0] = (float)x[base];"
        if with_sign and inverse:
            store = "out[base] = (T)(v[0] * scale * (float)sign[sbase]);"
        else:
            store = "out[base] = (T)(v[0] * scale);"
        return load, store

    if E == 2:
        if fused_swiglu:
            load = (
                "vec<T, 2> gv = ((const device vec<T, 2> *)(gate + base))[0];\n"
                "        vec<T, 2> uv = ((const device vec<T, 2> *)(up + base))[0];\n"
                "        vec<S, 2> sv = ((const device vec<S, 2> *)(sign + sbase))[0];\n"
                "        for (uint i = 0u; i < 2u; ++i) {\n"
                "            float g = (float)gv[i];\n"
                "            float eg = metal::exp(-metal::abs(g));\n"
                "            float sig = (g >= 0.0f) ? (1.0f / (1.0f + eg)) : (eg / (1.0f + eg));\n"
                "            v[i] = (g * sig * (float)uv[i]) * (float)sv[i];\n"
                "        }"
            )
        elif with_sign and not inverse:
            load = (
                "vec<T, 2> xv = ((const device vec<T, 2> *)(x + base))[0];\n"
                "        vec<S, 2> sv = ((const device vec<S, 2> *)(sign + sbase))[0];\n"
                "        v[0] = (float)xv[0] * (float)sv[0]; v[1] = (float)xv[1] * (float)sv[1];"
            )
        else:
            load = (
                "vec<T, 2> xv = ((const device vec<T, 2> *)(x + base))[0];\n"
                "        v[0] = (float)xv[0]; v[1] = (float)xv[1];"
            )
        if with_sign and inverse:
            store = (
                "vec<S, 2> sv = ((const device vec<S, 2> *)(sign + sbase))[0];\n"
                "        ((device vec<T, 2> *)(out + base))[0] = vec<T, 2>("
                "(T)(v[0] * scale * (float)sv[0]), (T)(v[1] * scale * (float)sv[1]));"
            )
        else:
            store = (
                "((device vec<T, 2> *)(out + base))[0] = vec<T, 2>("
                "(T)(v[0] * scale), (T)(v[1] * scale));"
            )
        return load, store

    n_v4 = E // 4
    load_lines: list[str] = []
    if fused_swiglu:
        load_lines.append("const device vec<T, 4> *gp = (const device vec<T, 4> *)(gate + base);")
        load_lines.append("const device vec<T, 4> *up_p = (const device vec<T, 4> *)(up + base);")
        load_lines.append("const device vec<S, 4> *sp = (const device vec<S, 4> *)(sign + sbase);")
        for k in range(n_v4):
            load_lines.append(
                f"vec<T, 4> gv{k} = gp[{k}], uv{k} = up_p[{k}]; vec<S, 4> sv{k} = sp[{k}];\n"
                f"#pragma unroll\n"
                f"        for (uint j = 0u; j < 4u; ++j) {{\n"
                f"            float g = (float)gv{k}[j];\n"
                f"            float eg = metal::exp(-metal::abs(g));\n"
                f"            float sig = (g >= 0.0f) ? (1.0f / (1.0f + eg)) : (eg / (1.0f + eg));\n"
                f"            v[{4 * k}u + j] = (g * sig * (float)uv{k}[j]) * (float)sv{k}[j];\n"
                f"        }}"
            )
    else:
        load_lines.append("const device vec<T, 4> *xp = (const device vec<T, 4> *)(x + base);")
        if with_sign and not inverse:
            load_lines.append("const device vec<S, 4> *sp = (const device vec<S, 4> *)(sign + sbase);")
        for k in range(n_v4):
            if with_sign and not inverse:
                load_lines.append(
                    f"vec<T, 4> xv{k} = xp[{k}]; vec<S, 4> sv{k} = sp[{k}];\n"
                    f"        v[{4 * k}] = (float)xv{k}[0] * (float)sv{k}[0]; "
                    f"v[{4 * k + 1}] = (float)xv{k}[1] * (float)sv{k}[1];\n"
                    f"        v[{4 * k + 2}] = (float)xv{k}[2] * (float)sv{k}[2]; "
                    f"v[{4 * k + 3}] = (float)xv{k}[3] * (float)sv{k}[3];"
                )
            else:
                load_lines.append(
                    f"vec<T, 4> xv{k} = xp[{k}];\n"
                    f"        v[{4 * k}] = (float)xv{k}[0]; v[{4 * k + 1}] = (float)xv{k}[1]; "
                    f"v[{4 * k + 2}] = (float)xv{k}[2]; v[{4 * k + 3}] = (float)xv{k}[3];"
                )

    store_lines = ["device vec<T, 4> *op = (device vec<T, 4> *)(out + base);"]
    if with_sign and inverse:
        store_lines.append("const device vec<S, 4> *sp_out = (const device vec<S, 4> *)(sign + sbase);")
        for k in range(n_v4):
            store_lines.append(
                f"vec<S, 4> svo{k} = sp_out[{k}];\n"
                f"        op[{k}] = vec<T, 4>("
                f"(T)(v[{4 * k}] * scale * (float)svo{k}[0]), (T)(v[{4 * k + 1}] * scale * (float)svo{k}[1]), "
                f"(T)(v[{4 * k + 2}] * scale * (float)svo{k}[2]), (T)(v[{4 * k + 3}] * scale * (float)svo{k}[3]));"
            )
    else:
        for k in range(n_v4):
            store_lines.append(
                f"op[{k}] = vec<T, 4>("
                f"(T)(v[{4 * k}] * scale), (T)(v[{4 * k + 1}] * scale), "
                f"(T)(v[{4 * k + 2}] * scale), (T)(v[{4 * k + 3}] * scale));"
            )
    return "\n        ".join(load_lines), "\n        ".join(store_lines)


def _get_signed_fwht_metal_kernel(D: int, n_blk: int, normalize: bool, inverse: bool = False):
    """Compile a fused Metal kernel for sign-flip + block-diagonal FWHT (zero-barrier shuffle for 32..512)."""
    key = (D, n_blk, normalize, inverse)
    if key in _SIGNED_FWHT_KERNEL_CACHE:
        return _SIGNED_FWHT_KERNEL_CACHE[key]

    norm_expr = f"1.0f / metal::sqrt((float){D})" if normalize else "1.0f"
    if D in _SHUFFLE_FWHT_DIMS:
        E = D // 32
        n_sg = _SHUFFLE_FWHT_N_SG
        load_code, store_code = _build_shuffle_io_code(D, with_sign=True, inverse=inverse, fused_swiglu=False)
        butterfly = _build_shuffle_butterfly_code(D)
        source = f"""
            constexpr uint DIM = {D}u;
            constexpr uint N_BLK = {n_blk}u;
            constexpr uint E = {E}u;
            constexpr uint N_SG = {n_sg}u;
            uint tid = thread_position_in_threadgroup.x;
            uint sg_id = tid >> 5;
            uint lane = tid & 31u;
            uint row_blk = threadgroup_position_in_grid.x * N_SG + sg_id;
            if (row_blk >= Shape[0]) return;
            uint blk = row_blk % N_BLK;
            uint base = row_blk * DIM + lane * E;
            uint sbase = blk * DIM + lane * E;

            float v[{E}];
            {load_code}
            {butterfly}
            float scale = {norm_expr};
            {store_code}
        """
        kernel = mx.fast.metal_kernel(
            name=f"fermat_signed_fwht_shuf_{D}_{n_blk}_{int(normalize)}_{int(inverse)}",
            input_names=["x", "sign", "Shape"],
            output_names=["out"],
            ensure_row_contiguous=True,
            source=source,
        )
        _SIGNED_FWHT_KERNEL_CACHE[key] = kernel
        return kernel

    if inverse:
        load_i0 = "smem[i0] = (float)x[base + i0];"
        load_i1 = "smem[i1] = (float)x[base + i1];"
        store_i0 = "out[base + i0] = (T)(smem[i0] * scale * (float)sign[sign_base + i0]);"
        store_i1 = "out[base + i1] = (T)(smem[i1] * scale * (float)sign[sign_base + i1]);"
    else:
        load_i0 = "smem[i0] = (float)x[base + i0] * (float)sign[sign_base + i0];"
        load_i1 = "smem[i1] = (float)x[base + i1] * (float)sign[sign_base + i1];"
        store_i0 = "out[base + i0] = (T)(smem[i0] * scale);"
        store_i1 = "out[base + i1] = (T)(smem[i1] * scale);"

    source = f"""
        constexpr uint DIM = {D};
        constexpr uint N_BLK = {n_blk};
        uint row_blk = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint blk = row_blk % N_BLK;
        uint base = row_blk * DIM;
        uint sign_base = blk * DIM;

        threadgroup float smem[2048];
        uint i0 = 2 * tid;
        uint i1 = i0 + 1;
        {load_i0}
        {load_i1}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint half_step = 1; half_step < DIM; half_step <<= 1) {{
            uint block = tid / half_step;
            uint offset = tid % half_step;
            uint idx0 = block * (2 * half_step) + offset;
            uint idx1 = idx0 + half_step;
            float a = smem[idx0];
            float b = smem[idx1];
            smem[idx0] = a + b;
            smem[idx1] = a - b;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        float scale = {norm_expr};
        {store_i0}
        {store_i1}
    """
    kernel = mx.fast.metal_kernel(
        name=f"fermat_signed_fwht_{D}_{n_blk}_{int(normalize)}_{int(inverse)}",
        input_names=["x", "sign"],
        output_names=["out"],
        ensure_row_contiguous=True,
        source=source,
    )
    _SIGNED_FWHT_KERNEL_CACHE[key] = kernel
    return kernel


def _signed_fwht_metal_raw(
    x: mx.array, sign: mx.array, block_dim: int, normalize: bool, inverse: bool = False
) -> mx.array:
    """Execute fused sign-flip + block-diagonal FWHT along last dim in ONE Metal dispatch."""
    total_in = x.shape[-1]
    n_blk = total_in // block_dim
    orig_shape = x.shape
    flat = x.reshape(-1, block_dim)
    rows_blk = flat.shape[0]
    kernel = _get_signed_fwht_metal_kernel(block_dim, n_blk, normalize, inverse=inverse)
    if block_dim in _SHUFFLE_FWHT_DIMS:
        n_sg = _SHUFFLE_FWHT_N_SG
        tpg = 32 * n_sg
        n_tg = (rows_blk + n_sg - 1) // n_sg
        sh = _get_rows_shape(rows_blk)
        out = kernel(
            inputs=[flat, sign, sh],
            template=[("T", x.dtype), ("S", sign.dtype)],
            grid=(n_tg * tpg, 1, 1),
            threadgroup=(tpg, 1, 1),
            output_shapes=[flat.shape],
            output_dtypes=[x.dtype],
        )[0]
    else:
        tpg = block_dim // 2
        out = kernel(
            inputs=[flat, sign],
            template=[("T", x.dtype), ("S", sign.dtype)],
            grid=(rows_blk * tpg, 1, 1),
            threadgroup=(tpg, 1, 1),
            output_shapes=[flat.shape],
            output_dtypes=[x.dtype],
        )[0]
    return out.reshape(orig_shape)


def _signed_fwht(x: mx.array, sign: mx.array, block_dim: int, inverse: bool = False) -> mx.array:
    @mx.custom_function
    def _fn(x_in: mx.array) -> mx.array:
        return _signed_fwht_metal_raw(x_in, sign, block_dim, normalize=True, inverse=inverse)

    @_fn.vjp
    def _fn_vjp(primals, cotangent, output):
        # R(x) = H_blk(diag(sign) x) has transpose/VJP diag(sign) H_blk(cotangent), and vice versa.
        return (_signed_fwht_metal_raw(cotangent, sign, block_dim, normalize=True, inverse=not inverse),)

    return _fn(x)


class _RotationSlot:
    """Non-Module slot holding transient QuaRot/SpinQuant-style shared input rotation without leaking into parameters()."""

    __slots__ = ("x", "rot", "uses", "total")

    def __init__(self, total: int = 1) -> None:
        self.x: Optional[mx.array] = None
        self.rot: Optional[mx.array] = None
        self.uses: int = 0
        self.total: int = total


def _get_fwht_metal_kernel(D: int, normalize: bool):
    """Compile a D-specialized Metal FWHT kernel (zero-barrier shuffle for 32..512, SRAM fallback otherwise)."""
    key = (D, normalize)
    if key in _FWHT_KERNEL_CACHE:
        return _FWHT_KERNEL_CACHE[key]

    norm_expr = f"1.0f / metal::sqrt((float){D})" if normalize else "1.0f"
    if D in _SHUFFLE_FWHT_DIMS:
        E = D // 32
        n_sg = _SHUFFLE_FWHT_N_SG
        load_code, store_code = _build_shuffle_io_code(D, with_sign=False, inverse=False, fused_swiglu=False)
        butterfly = _build_shuffle_butterfly_code(D)
        source = f"""
            constexpr uint DIM = {D}u;
            constexpr uint E = {E}u;
            constexpr uint N_SG = {n_sg}u;
            uint tid = thread_position_in_threadgroup.x;
            uint sg_id = tid >> 5;
            uint lane = tid & 31u;
            uint row = threadgroup_position_in_grid.x * N_SG + sg_id;
            if (row >= Shape[0]) return;
            uint base = row * DIM + lane * E;

            float v[{E}];
            {load_code}
            {butterfly}
            float scale = {norm_expr};
            {store_code}
        """
        kernel = mx.fast.metal_kernel(
            name=f"fermat_fwht_shuf_{D}_{int(normalize)}",
            input_names=["x", "Shape"],
            output_names=["out"],
            ensure_row_contiguous=True,
            source=source,
        )
        _FWHT_KERNEL_CACHE[key] = kernel
        return kernel

    source = f"""
        constexpr uint DIM = {D};
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint base = row * DIM;

        threadgroup float smem[2048];
        uint i0 = 2 * tid;
        uint i1 = i0 + 1;
        smem[i0] = (float)x[base + i0];
        smem[i1] = (float)x[base + i1];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint half_step = 1; half_step < DIM; half_step <<= 1) {{
            uint block = tid / half_step;
            uint offset = tid % half_step;
            uint idx0 = block * (2 * half_step) + offset;
            uint idx1 = idx0 + half_step;
            float a = smem[idx0];
            float b = smem[idx1];
            smem[idx0] = a + b;
            smem[idx1] = a - b;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        float scale = {norm_expr};
        out[base + i0] = (T)(smem[i0] * scale);
        out[base + i1] = (T)(smem[i1] * scale);
    """
    kernel = mx.fast.metal_kernel(
        name=f"fermat_fwht_{D}_{int(normalize)}",
        input_names=["x"],
        output_names=["out"],
        ensure_row_contiguous=True,
        source=source,
    )
    _FWHT_KERNEL_CACHE[key] = kernel
    return kernel


def _fwht_metal_raw(x: mx.array, normalize: bool) -> mx.array:
    """Execute Fast Walsh-Hadamard Transform along the last dimension using Metal."""
    D = x.shape[-1]
    if D == 1:
        return x
    if D & (D - 1) != 0:
        raise ValueError(f"FWHT requires power-of-2 last dimension, got {D}")

    if D > 2048:
        # Exact Kronecker decomposition H_{D1 * D2} = H_{D1} (x) H_{D2}
        d2 = 1024
        d1 = D // d2
        orig_shape = x.shape
        x2 = x.reshape(*orig_shape[:-1], d1, d2)
        y = _fwht_metal_raw(x2, normalize=normalize)
        y = y.swapaxes(-1, -2)
        y = _fwht_metal_raw(y, normalize=normalize)
        return y.swapaxes(-1, -2).reshape(orig_shape)

    orig_shape = x.shape
    flat = x.reshape(-1, D)
    rows = flat.shape[0]
    kernel = _get_fwht_metal_kernel(D, normalize)
    if D in _SHUFFLE_FWHT_DIMS:
        n_sg = _SHUFFLE_FWHT_N_SG
        tpg = 32 * n_sg
        n_tg = (rows + n_sg - 1) // n_sg
        sh = _get_rows_shape(rows)
        out = kernel(
            inputs=[flat, sh],
            template=[("T", x.dtype)],
            grid=(n_tg * tpg, 1, 1),
            threadgroup=(tpg, 1, 1),
            output_shapes=[flat.shape],
            output_dtypes=[x.dtype],
        )[0]
    else:
        tpg = D // 2
        out = kernel(
            inputs=[flat],
            template=[("T", x.dtype)],
            grid=(rows * tpg, 1, 1),
            threadgroup=(tpg, 1, 1),
            output_shapes=[flat.shape],
            output_dtypes=[x.dtype],
        )[0]
    return out.reshape(orig_shape)


def _get_rht_sign(dim: int, seed: int) -> mx.array:
    """Return cached deterministic Rademacher {-1, +1} sign vector matching HadamardQuantLinear."""
    key = (int(dim), int(seed))
    cached = _RHT_SIGN_CACHE.get(key)
    if cached is not None:
        return cached
    rng = np.random.default_rng(int(seed))
    arr = mx.array(rng.choice([-1.0, 1.0], size=(int(dim),)).astype(np.float32))
    mx.eval(arr)
    if len(_RHT_SIGN_CACHE) >= 256:
        _RHT_SIGN_CACHE.clear()
    _RHT_SIGN_CACHE[key] = arr
    return arr


def _get_fused_swiglu_rht_kernel(D: int, n_blk: int):
    """Compile single-launch zero-barrier Metal kernel for silu(gate) * up + randomized Hadamard."""
    key = (D, n_blk)
    if key in _SWIGLU_RHT_KERNEL_CACHE:
        return _SWIGLU_RHT_KERNEL_CACHE[key]

    E = D // 32
    n_sg = _SHUFFLE_FWHT_N_SG
    load_code, store_code = _build_shuffle_io_code(D, with_sign=True, inverse=False, fused_swiglu=True)
    butterfly = _build_shuffle_butterfly_code(D)
    norm_expr = f"1.0f / metal::sqrt((float){D})"
    source = f"""
        constexpr uint DIM = {D}u;
        constexpr uint N_BLK = {n_blk}u;
        constexpr uint E = {E}u;
        constexpr uint N_SG = {n_sg}u;
        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid >> 5;
        uint lane = tid & 31u;
        uint row_blk = threadgroup_position_in_grid.x * N_SG + sg_id;
        if (row_blk >= Shape[0]) return;
        uint blk = row_blk % N_BLK;
        uint base = row_blk * DIM + lane * E;
        uint sbase = blk * DIM + lane * E;

        float v[{E}];
        {load_code}
        {butterfly}
        float scale = {norm_expr};
        {store_code}
    """
    kernel = mx.fast.metal_kernel(
        name=f"fermat_fused_swiglu_rht_{D}_{n_blk}",
        input_names=["gate", "up", "sign", "Shape"],
        output_names=["out"],
        ensure_row_contiguous=True,
        source=source,
    )
    _SWIGLU_RHT_KERNEL_CACHE[key] = kernel
    return kernel


def _fused_swiglu_rht_raw(
    gate: mx.array, up: mx.array, sign: mx.array, block_size: int
) -> mx.array:
    """Execute fused silu(gate) * up + randomized Hadamard in one zero-barrier Metal dispatch."""
    orig_shape = gate.shape
    total_in = orig_shape[-1]
    n_blk = 1 if int(sign.shape[0]) == block_size else (total_in // block_size)
    flat_g = gate.reshape(-1, block_size)
    flat_u = up.reshape(-1, block_size)
    rows_blk = flat_g.shape[0]
    n_sg = _SHUFFLE_FWHT_N_SG
    tpg = 32 * n_sg
    n_tg = (rows_blk + n_sg - 1) // n_sg
    sh = _get_rows_shape(rows_blk)
    kernel = _get_fused_swiglu_rht_kernel(block_size, n_blk)
    out = kernel(
        inputs=[flat_g, flat_u, sign, sh],
        template=[("T", gate.dtype), ("S", sign.dtype)],
        grid=(n_tg * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[flat_g.shape],
        output_dtypes=[gate.dtype],
    )[0]
    return out.reshape(orig_shape)


def fused_swiglu_rht(
    gate: mx.array,
    up: mx.array,
    seed: int | mx.array = 0,
    block_size: int = 256,
) -> mx.array:
    """Compute ``silu(gate) * up`` followed by block-randomized Hadamard in a single Metal launch.

    Args:
        gate: Gate projection output ``(..., D)``.
        up: Up projection output ``(..., D)`` matching ``gate.shape``.
        seed: Either an integer PRNG seed (matching ``HadamardQuantLinear`` Rademacher signs)
            or a precomputed 1D sign tensor ``mx.array``.
        block_size: Power-of-two Hadamard block size (default ``256``). Uses a zero-barrier,
            zero-SRAM ``simd_shuffle_xor`` Metal kernel for ``block_size in {32, 64, 128, 256, 512}``.
    """
    if gate.shape != up.shape:
        raise ValueError(f"gate and up must have matching shapes, got {gate.shape} vs {up.shape}")
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a positive power of 2, got {block_size}")

    out_dtype = mx.result_type(gate.dtype, up.dtype)
    if gate.dtype != out_dtype:
        gate = gate.astype(out_dtype)
    if up.dtype != out_dtype:
        up = up.astype(out_dtype)

    in_dim = gate.shape[-1]
    pad_dim = ((in_dim + block_size - 1) // block_size) * block_size
    if pad_dim > in_dim:
        pad_spec = [(0, 0)] * (gate.ndim - 1) + [(0, pad_dim - in_dim)]
        gate = mx.pad(gate, pad_spec)
        up = mx.pad(up, pad_spec)

    if isinstance(seed, mx.array):
        sign = seed
        if sign.ndim != 1 or int(sign.shape[0]) not in (block_size, pad_dim):
            raise ValueError(
                f"Expected 1D sign tensor of length {block_size} or {pad_dim}, got {sign.shape}"
            )
    else:
        sign = _get_rht_sign(pad_dim, int(seed))

    if block_size not in _SHUFFLE_FWHT_DIMS:
        z = (nn.silu(gate.astype(mx.float32)) * up.astype(mx.float32)).astype(out_dtype)
        sign_full = mx.tile(sign, (pad_dim // block_size,)) if int(sign.shape[0]) == block_size and pad_dim > block_size else sign
        return apply_randomized_hadamard(z, sign_full, block_dim=block_size)

    @mx.custom_function
    def _fn(g_in: mx.array, u_in: mx.array) -> mx.array:
        return _fused_swiglu_rht_raw(g_in, u_in, sign, block_size)

    @_fn.vjp
    def _fn_vjp(primals, cotangents, output):
        g_in, u_in = primals
        cot = cotangents[0] if isinstance(cotangents, (tuple, list)) else cotangents
        sign_full = (
            mx.tile(sign, (pad_dim // block_size,))
            if int(sign.shape[0]) == block_size and pad_dim > block_size
            else sign
        )
        g_z = apply_inverse_hadamard(cot.astype(mx.float32), sign_full, block_dim=block_size)
        g32 = g_in.astype(mx.float32)
        u32 = u_in.astype(mx.float32)
        sig = mx.sigmoid(g32)
        silu_g = g32 * sig
        d_silu = sig * (1.0 + g32 * (1.0 - sig))
        return (
            (g_z * u32 * d_silu).astype(g_in.dtype),
            (g_z * silu_g).astype(u_in.dtype),
        )

    return _fn(gate, up)


@mx.custom_function
def _fwht_norm_diff(x: mx.array) -> mx.array:
    return _fwht_metal_raw(x, normalize=True)


@_fwht_norm_diff.vjp
def _fwht_norm_vjp(primals, cotangent, output):
    return (_fwht_metal_raw(cotangent, normalize=True),)


@mx.custom_function
def _fwht_unnorm_diff(x: mx.array) -> mx.array:
    return _fwht_metal_raw(x, normalize=False)


@_fwht_unnorm_diff.vjp
def _fwht_unnorm_vjp(primals, cotangent, output):
    return (_fwht_metal_raw(cotangent, normalize=False),)


def fast_walsh_hadamard(x: mx.array, normalize: bool = True) -> mx.array:
    """Differentiable O(D log D) Fast Walsh-Hadamard Transform via custom Metal shader."""
    return _fwht_norm_diff(x) if normalize else _fwht_unnorm_diff(x)


def _factor_near_sqrt(n: int) -> tuple[int, int]:
    """Factor n = b1 * b2 with b1 closest to sqrt(n)."""
    root = math.isqrt(n)
    for d in range(root, 0, -1):
        if n % d == 0:
            return d, n // d
    return 1, n


class MonarchLinear(nn.Module):
    """Structured Monarch layer replacing dense (D_in, D_out) weights with O(D^{1.5}) block-diagonal factors.

    Parameterization (Dao et al., ICML 2022):
      x: (..., D_in) -> reshape (..., n1, n2)
      y1 = x @ B1   where B1: (n1, n2, m1)   -> (..., n1, m1)
      permute       -> (..., m1, n1)
      y2 = y1 @ B2  where B2: (m1, n1, m2)   -> (..., m1, m2) -> (..., D_out)
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        n1, n2 = _factor_near_sqrt(in_features)
        m1, m2 = _factor_near_sqrt(out_features)
        self.n1, self.n2 = n1, n2
        self.m1, self.m2 = m1, m2

        # Variance-preserving initialization: total fan-in per output is n1 * n2 = in_features
        scale1 = math.sqrt(1.0 / n2)
        scale2 = math.sqrt(1.0 / n1)
        self.blkdiag1 = mx.random.normal((n1, n2, m1)) * scale1
        self.blkdiag2 = mx.random.normal((m1, n1, m2)) * scale2
        self.bias = mx.zeros((out_features,)) if bias else None

    @property
    def num_parameters(self) -> int:
        total = self.blkdiag1.size + self.blkdiag2.size
        if self.bias is not None:
            total += self.bias.size
        return total

    def to_dense_matrix(self) -> mx.array:
        """Materialize equivalent dense weight matrix of shape (in_features, out_features)."""
        eye = mx.eye(self.in_features, dtype=self.blkdiag1.dtype)
        if self.bias is None:
            return self(eye)
        return self(eye) - self.bias

    @classmethod
    def from_dense(cls, weight: mx.array, bias: Optional[mx.array] = None) -> "MonarchLinear":
        """Project a dense (out_features, in_features) weight matrix onto Monarch factors via block SVD."""
        out_f, in_f = weight.shape
        layer = cls(in_f, out_f, bias=bias is not None)
        n1, n2, m1, m2 = layer.n1, layer.n2, layer.m1, layer.m2

        # W has shape (out_f, in_f) = (m1, m2, n1, n2). Permute to (m1, n1, m2, n2)
        # and take rank-1 SVD across each (m1, n1) sub-block (Dao et al. Alg. 1).
        W_np = np.array(weight, copy=False).reshape(m1, m2, n1, n2).transpose(0, 2, 1, 3)
        b1 = np.zeros((n1, n2, m1), dtype=np.float32)
        b2 = np.zeros((m1, n1, m2), dtype=np.float32)
        for j in range(m1):
            for i in range(n1):
                u, s, vt = np.linalg.svd(W_np[j, i], full_matrices=False)
                root_s = math.sqrt(float(s[0]))
                b2[j, i, :] = u[:, 0] * root_s
                b1[i, :, j] = vt[0, :] * root_s

        layer.blkdiag1 = mx.array(b1)
        layer.blkdiag2 = mx.array(b2)
        if bias is not None:
            layer.bias = bias
        return layer

    def __call__(self, x: mx.array) -> mx.array:
        lead = x.shape[:-1]
        flat = x.reshape(-1, self.n1, self.n2).swapaxes(0, 1)  # (n1, B, n2)
        y1 = mx.matmul(flat, self.blkdiag1)                     # (n1, B, m1)
        y1 = y1.transpose(2, 1, 0)                              # (m1, B, n1)
        y2 = mx.matmul(y1, self.blkdiag2)                       # (m1, B, m2)
        out = y2.transpose(1, 0, 2).reshape(*lead, self.out_features)
        if self.bias is not None:
            out = out + self.bias
        return out


def next_pow2(n: int) -> int:
    """Return smallest power of two >= n."""
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def _choose_hadamard_dim(in_features: int, full_hadamard: bool = False) -> tuple[int, int]:
    """Choose (padded_in, block_dim) avoiding zero-padding bloat on LLM dims like 896 or 4864.

    When ``full_hadamard=True`` and ``in_features = m * 2^k`` with ``m in {1, 12, 20, 28}``,
    returns ``(in_features, 2^k)`` for exact full-dimension Kronecker Hadamard ``H_m (x) H_{2^k}``.
    Otherwise, if a power of 2 >= 64 divides ``in_features`` evenly, uses block-diagonal Walsh-Hadamard
    of size ``min(pow2_divisor, 1024)`` with zero padding overhead, or pads up to ``next_pow2``.
    """
    if full_hadamard:
        kron = kronecker_hadamard_factor(in_features)
        if kron is not None:
            return in_features, kron[1]
    if (in_features & (in_features - 1)) == 0:
        return in_features, max(1, in_features)
    pow2_div = in_features & -in_features
    if pow2_div >= 64:
        return in_features, min(pow2_div, 1024)
    p2 = next_pow2(in_features)
    return p2, p2


def _apply_hadamard_core(
    x: mx.array,
    sign: mx.array,
    block_dim: Optional[int] = None,
    inverse: bool = False,
    full_hadamard: bool = False,
) -> mx.array:
    """Apply randomized block- or Kronecker-Hadamard transform (R = Q diag(s) or R^T = diag(s) Q^T)."""
    in_dim = x.shape[-1]
    pad_dim = sign.shape[0]
    if in_dim < pad_dim:
        pad_spec = [(0, 0)] * (x.ndim - 1) + [(0, pad_dim - in_dim)]
        x = mx.pad(x, pad_spec)

    if full_hadamard:
        kron = kronecker_hadamard_factor(pad_dim)
        if kron is not None:
            m, p2 = kron
            if m == 1:
                block_dim = pad_dim
            else:
                orig_shape = x.shape
                q_m = _get_kronecker_q_mx(m, dtype=mx.float32)
                if inverse:
                    x_k = x.astype(mx.float32).reshape(*orig_shape[:-1], m, p2)
                    y_m = mx.matmul(q_m.T, x_k).reshape(orig_shape)
                    return _apply_hadamard_core(y_m, sign, block_dim=p2, inverse=True, full_hadamard=False).astype(x.dtype)
                y_p2 = _apply_hadamard_core(x.astype(mx.float32), sign, block_dim=p2, inverse=False, full_hadamard=False)
                y_k = mx.matmul(q_m, y_p2.reshape(*orig_shape[:-1], m, p2))
                return y_k.reshape(orig_shape).astype(x.dtype)

    bdim = pad_dim if block_dim is None else block_dim
    if 2 <= bdim <= 2048 and pad_dim % bdim == 0:
        return _signed_fwht(x, sign, bdim, inverse=inverse)

    sign_cast = sign.astype(x.dtype)
    if bdim <= 1:
        return x * sign_cast

    if inverse:
        if bdim < pad_dim:
            orig_shape = x.shape
            n_blk = pad_dim // bdim
            h = fast_walsh_hadamard(x.reshape(*orig_shape[:-1], n_blk, bdim), normalize=True).reshape(*orig_shape)
        else:
            h = fast_walsh_hadamard(x, normalize=True)
        return h * sign_cast

    z = x * sign_cast
    if bdim < pad_dim:
        orig_shape = z.shape
        n_blk = pad_dim // bdim
        y_blk = fast_walsh_hadamard(z.reshape(*orig_shape[:-1], n_blk, bdim), normalize=True)
        return y_blk.reshape(*orig_shape)
    return fast_walsh_hadamard(z, normalize=True)


def apply_randomized_hadamard(
    x: mx.array,
    sign: mx.array,
    block_dim: Optional[int] = None,
    full_hadamard: bool = False,
) -> mx.array:
    """Rotate last dim via R = Q diag(sign), using Kronecker H_m (x) H_{2^k} when full_hadamard=True."""
    return _apply_hadamard_core(x, sign, block_dim=block_dim, inverse=False, full_hadamard=full_hadamard)


def apply_inverse_hadamard(
    y: mx.array,
    sign: mx.array,
    block_dim: Optional[int] = None,
    full_hadamard: bool = False,
) -> mx.array:
    """Invert randomized Hadamard rotation via R^T = diag(sign) Q^T."""
    return _apply_hadamard_core(y, sign, block_dim=block_dim, inverse=True, full_hadamard=full_hadamard)


class FermatFinalNorm(nn.Module):
    """Wraps final Transformer norm after R1-folded blocks: un-rotates residual, runs norm, optionally re-rotates."""

    def __init__(
        self,
        orig_norm: nn.Module,
        sign_r1: mx.array,
        block_dim: int,
        re_rotate_for_tied_head: bool = False,
        full_hadamard: bool = False,
    ) -> None:
        super().__init__()
        self.orig_norm = orig_norm
        self.sign_r1 = sign_r1
        self.block_dim = int(block_dim)
        self.re_rotate_for_tied_head = bool(re_rotate_for_tied_head)
        self.full_hadamard = bool(full_hadamard)

    def __call__(self, x: mx.array) -> mx.array:
        h = apply_inverse_hadamard(
            x, self.sign_r1, block_dim=self.block_dim, full_hadamard=self.full_hadamard
        )
        z = self.orig_norm(h)
        if self.re_rotate_for_tied_head:
            z = apply_randomized_hadamard(
                z, self.sign_r1, block_dim=self.block_dim, full_hadamard=self.full_hadamard
            )
        return z


def _pack_quantized_ints(q_all: mx.array, bits: int) -> mx.array:
    """Pack uint32 quantized integers (out_f, D) into MLX's little-endian uint32 word layout."""
    out_f, D = q_all.shape
    q = q_all.astype(mx.uint32)
    if 32 % bits == 0:
        pack = 32 // bits
        shifts = mx.arange(pack, dtype=mx.uint32) * bits
        return mx.sum(q.reshape(out_f, D // pack, pack) << shifts, axis=-1).astype(mx.uint32)
    if bits == 3:
        if D % 32 != 0:
            raise ValueError(f"3-bit MLX packing requires D divisible by 32, got {D}")
        qb = q.reshape(out_f, D // 32, 32)
        s0 = mx.array([0, 3, 6, 9, 12, 15, 18, 21, 24, 27], dtype=mx.uint32)
        s1 = mx.array([1, 4, 7, 10, 13, 16, 19, 22, 25, 28], dtype=mx.uint32)
        s2 = mx.array([2, 5, 8, 11, 14, 17, 20, 23, 26, 29], dtype=mx.uint32)
        w0 = mx.sum(qb[..., :10] << s0, axis=-1).astype(mx.uint32) | ((qb[..., 10] & 3) << 30)
        w1 = (qb[..., 10] >> 2) | mx.sum(qb[..., 11:21] << s1, axis=-1).astype(mx.uint32) | ((qb[..., 21] & 1) << 31)
        w2 = (qb[..., 21] >> 1) | mx.sum(qb[..., 22:32] << s2, axis=-1).astype(mx.uint32)
        return mx.stack([w0, w1, w2], axis=-1).reshape(out_f, (D // 32) * 3)
    raise ValueError(f"Unsupported quantization bit width for GPTQ packing: {bits}")


def _invert_cholesky_upper_fp64_with_reg(H_np: np.ndarray, damp: float = 0.01) -> tuple[np.ndarray, float]:
    """Compute upper-triangular Cholesky factor U such that U^T U = (H + reg*I)^{-1} and return used reg."""
    D = H_np.shape[0]
    mean_diag = float(np.mean(np.diag(H_np)))
    eye = np.eye(D, dtype=np.float64)
    for mult in (float(damp), max(float(damp) * 10.0, 0.1)):
        reg = max(mult * mean_diag, 1e-8 if mult == float(damp) else 1e-4)
        H_reg = H_np + reg * eye
        try:
            L_rev = np.linalg.cholesky(H_reg[::-1, ::-1])
            L_inv, info = scipy.linalg.lapack.dtrtri(L_rev, lower=1)
            if info == 0:
                return np.ascontiguousarray(np.triu(L_inv[::-1, ::-1]), dtype=np.float32), float(reg)
        except np.linalg.LinAlgError:
            pass
    reg = max(mean_diag * 0.1, 1e-4)
    H_reg = H_np + reg * eye
    return np.ascontiguousarray(np.linalg.cholesky(np.linalg.inv(H_reg)).T, dtype=np.float32), float(reg)


def _invert_cholesky_upper_fp64(H_np: np.ndarray, damp: float = 0.01) -> np.ndarray:
    """Compute upper-triangular Cholesky factor U such that U^T U = (H + reg*I)^{-1} in FP64."""
    U_np, _ = _invert_cholesky_upper_fp64_with_reg(H_np, damp=damp)
    return U_np


def _invert_cholesky_upper_fp64_spd(H_spd: np.ndarray) -> np.ndarray:
    """Compute upper Cholesky U with U^T U = H_spd^{-1} on an already-regularized SPD matrix."""
    try:
        L_rev = np.linalg.cholesky(H_spd[::-1, ::-1])
        L_inv, info = scipy.linalg.lapack.dtrtri(L_rev, lower=1)
        if info == 0:
            return np.ascontiguousarray(np.triu(L_inv[::-1, ::-1]), dtype=np.float32)
    except np.linalg.LinAlgError:
        pass
    U_fb, _ = _invert_cholesky_upper_fp64_with_reg(H_spd, damp=1e-4)
    return U_fb


def _accumulate_hessian_gpu(
    calibration_x: mx.array | Sequence[mx.array],
    in_features: int,
    sign_in: Optional[mx.array] = None,
    block_dim: Optional[int] = None,
    pre_rotated: bool = True,
    full_hadamard: bool = False,
) -> tuple[mx.array, int]:
    """Accumulate full D x D Hessian H = (X^T X) / N on GPU in memory-bounded chunks."""
    batches = [calibration_x] if isinstance(calibration_x, mx.array) else list(calibration_x)
    cal_dim = int(sign_in.shape[0]) if (pre_rotated and sign_in is not None) else in_features
    D_out = int(sign_in.shape[0]) if sign_in is not None else in_features
    sign32 = sign_in.astype(mx.float32) if (not pre_rotated and sign_in is not None) else None

    H = mx.zeros((D_out, D_out), dtype=mx.float32)
    n_total = 0
    for b in batches:
        if b.size == 0:
            continue
        b2d = b.reshape(-1, cal_dim)
        n_b = int(b2d.shape[0])
        if n_b == 0:
            continue
        for start in range(0, n_b, 4096):
            chunk = b2d[start : start + 4096].astype(mx.float32)
            if sign32 is not None:
                chunk = apply_randomized_hadamard(
                    chunk, sign32, block_dim=block_dim, full_hadamard=full_hadamard
                )
            H = H + mx.matmul(chunk.T, chunk)
            mx.eval(H)
            n_total += int(chunk.shape[0])

    if n_total == 0:
        return H, 0
    H = H / float(n_total)
    mx.eval(H)
    return H, n_total


def _compute_hessian_core(
    calibration_x: mx.array | Sequence[mx.array],
    in_features: int,
    damp: float = 0.01,
    sign_in: Optional[mx.array] = None,
    block_dim: Optional[int] = None,
    pre_rotated: bool = True,
    return_hessian: bool = False,
    full_hadamard: bool = False,
) -> tuple[Optional[mx.array], Optional[mx.array]]:
    H_mx, n_total = _accumulate_hessian_gpu(
        calibration_x,
        in_features=in_features,
        sign_in=sign_in,
        block_dim=block_dim,
        pre_rotated=pre_rotated,
        full_hadamard=full_hadamard,
    )
    if n_total == 0:
        return None, None
    H_np = np.array(H_mx, dtype=np.float64)
    U_np, used_reg = _invert_cholesky_upper_fp64_with_reg(H_np, damp=damp)
    H_reg_mx: Optional[mx.array] = None
    if return_hessian:
        D = H_np.shape[0]
        H_reg_np = H_np + used_reg * np.eye(D, dtype=np.float64)
        H_reg_mx = mx.array(np.ascontiguousarray(H_reg_np, dtype=np.float32), dtype=mx.float32)
    return mx.array(U_np), H_reg_mx


def _compute_full_hessian_and_cholesky(
    calibration_x: mx.array | Sequence[mx.array],
    in_features: int,
    damp: float = 0.01,
    sign_in: Optional[mx.array] = None,
    block_dim: Optional[int] = None,
    pre_rotated: bool = True,
    full_hadamard: bool = False,
) -> tuple[Optional[mx.array], Optional[mx.array]]:
    """Compute upper Cholesky ``U`` and regularized Hessian ``H_reg = (X^T X)/N + reg*I``."""
    return _compute_hessian_core(
        calibration_x,
        in_features=in_features,
        damp=damp,
        sign_in=sign_in,
        block_dim=block_dim,
        pre_rotated=pre_rotated,
        return_hessian=True,
        full_hadamard=full_hadamard,
    )


def _compute_full_hessian_cholesky(
    calibration_x: mx.array | Sequence[mx.array],
    in_features: int,
    damp: float = 0.01,
    sign_in: Optional[mx.array] = None,
    block_dim: Optional[int] = None,
    pre_rotated: bool = True,
    full_hadamard: bool = False,
) -> Optional[mx.array]:
    """Compute full D x D upper Cholesky factor U = chol(H^{-1})^T as an MLX GPU array."""
    U_mx, _ = _compute_hessian_core(
        calibration_x,
        in_features=in_features,
        damp=damp,
        sign_in=sign_in,
        block_dim=block_dim,
        pre_rotated=pre_rotated,
        return_hessian=False,
        full_hadamard=full_hadamard,
    )
    return U_mx


def _get_gptq_group_fn(group_size: int, qmax: int):
    """Return a cached compiled MLX GPU kernel for inner GPTQ group quantization."""
    key = (group_size, qmax)
    if key in _GPTQ_GROUP_FN_CACHE:
        return _GPTQ_GROUP_FN_CACHE[key]

    @mx.compile
    def _gptq_group(W_g: mx.array, sc32: mx.array, bi32: mx.array, U_g: mx.array) -> tuple[mx.array, mx.array]:
        sc_safe = mx.where(mx.abs(sc32) > 1e-12, sc32, mx.array(1.0, dtype=mx.float32))
        q_cols = []
        err_cols = []
        W_rem = W_g
        for j in range(group_size):
            w_col = W_rem[:, 0:1]
            q_col = mx.clip(mx.round((w_col - bi32) / sc_safe), 0, qmax)
            w_hat = q_col * sc32 + bi32
            q_cols.append(q_col.astype(mx.uint32))
            err_j = (w_col - w_hat) / U_g[j, j]
            err_cols.append(err_j)
            if j + 1 < group_size:
                W_rem = W_rem[:, 1:] - err_j * U_g[j, j + 1 :][None, :]
        return mx.concatenate(q_cols, axis=1), mx.concatenate(err_cols, axis=1)

    _GPTQ_GROUP_FN_CACHE[key] = _gptq_group
    return _gptq_group


def _get_gptq_act_order_block_fn(block_cols: int, qmax: int):
    """Return a cached compiled MLX GPU kernel for per-column static-scale GPTQ propagation."""
    key = (block_cols, qmax)
    if key in _GPTQ_ACT_ORDER_BLOCK_CACHE:
        return _GPTQ_ACT_ORDER_BLOCK_CACHE[key]

    @mx.compile
    def _gptq_act_block(
        W_b: mx.array, sc_b: mx.array, bi_b: mx.array, U_bb: mx.array
    ) -> tuple[mx.array, mx.array]:
        sc_safe = mx.where(mx.abs(sc_b) > 1e-12, sc_b, mx.array(1.0, dtype=mx.float32))
        q_cols = []
        err_cols = []
        W_rem = W_b
        for j in range(block_cols):
            w_col = W_rem[:, 0:1]
            sc_j = sc_b[:, j : j + 1]
            sc_j_safe = sc_safe[:, j : j + 1]
            bi_j = bi_b[:, j : j + 1]
            q_col = mx.clip(mx.round((w_col - bi_j) / sc_j_safe), 0, qmax)
            w_hat = q_col * sc_j + bi_j
            q_cols.append(q_col.astype(mx.uint32))
            err_j = (w_col - w_hat) / U_bb[j, j]
            err_cols.append(err_j)
            if j + 1 < block_cols:
                W_rem = W_rem[:, 1:] - err_j * U_bb[j, j + 1 :][None, :]
        return mx.concatenate(q_cols, axis=1), mx.concatenate(err_cols, axis=1)

    _GPTQ_ACT_ORDER_BLOCK_CACHE[key] = _gptq_act_block
    return _gptq_act_block


def _fit_gptq_group_scales(
    W_g: mx.array,
    U_gg: mx.array,
    bits: int,
    group_size: int,
    qmax: int,
    target_dtype: mx.Dtype,
    col_weights: Optional[mx.array] = None,
) -> tuple[mx.array, mx.array]:
    """Select per-row group scale/bias via Hessian-weighted clipping search."""
    _, sc0, bi0 = mx.quantize(W_g.astype(target_dtype), group_size=group_size, bits=bits)
    if bits > 4 or group_size < 32:
        return sc0, bi0

    sc0_32 = sc0.astype(mx.float32)
    bi0_32 = bi0.astype(mx.float32)
    span0 = float(qmax) * sc0_32
    mid = bi0_32 + 0.5 * span0
    w_col = (
        col_weights
        if col_weights is not None
        else (1.0 / mx.maximum(mx.diag(U_gg) ** 2, mx.array(1e-8, dtype=mx.float32)))
    )

    def _row_err(sc_t: mx.array, bi_t: mx.array) -> mx.array:
        sc_f = mx.where(mx.abs(sc_t.astype(mx.float32)) > 1e-12, sc_t.astype(mx.float32), mx.array(1.0, dtype=mx.float32))
        bi_f = bi_t.astype(mx.float32)
        q_c = mx.clip(mx.round((W_g - bi_f) / sc_f), 0, qmax)
        diff = W_g - (q_c * sc_f + bi_f)
        return mx.sum((diff * diff) * w_col[None, :], axis=1)

    best_err = _row_err(sc0, bi0)
    best_sc, best_bi = sc0, bi0
    alphas = (0.96, 0.92, 0.88, 0.84, 0.80, 0.76, 0.70, 0.64) if bits <= 3 else (0.96, 0.92, 0.88, 0.84, 0.80)
    for alpha in alphas:
        half_span = 0.5 * alpha * span0
        sc_try = mx.maximum(sc0_32 * alpha, mx.array(1e-8, dtype=mx.float32)).astype(target_dtype)
        bi_try = (mid - half_span).astype(target_dtype)
        err_try = _row_err(sc_try, bi_try)
        better = err_try < best_err
        best_err = mx.where(better, err_try, best_err)
        best_sc = mx.where(better[:, None], sc_try, best_sc)
        best_bi = mx.where(better[:, None], bi_try, best_bi)
    return best_sc, best_bi


def _gpu_gptq_quantize_weights(
    w32: mx.array,
    U: mx.array,
    bits: int,
    group_size: int,
    target_dtype: mx.Dtype,
    eval_every: int = 4,
) -> tuple[mx.array, mx.array, mx.array]:
    """Run all-GPU lazy-batch GPTQ over groups of size G and pack into MLX uint32 weights."""
    out_f, D = w32.shape
    if D % group_size != 0:
        raise ValueError(f"Weight input dim {D} must be divisible by group_size {group_size}")

    qmax = (1 << bits) - 1
    group_fn = _get_gptq_group_fn(group_size, qmax)
    n_groups = D // group_size
    W_cur = w32.astype(mx.float32)
    U32 = U.astype(mx.float32)

    q_groups: list[mx.array] = []
    sc_groups: list[mx.array] = []
    bi_groups: list[mx.array] = []

    for gb in range(n_groups):
        c0, c1 = gb * group_size, (gb + 1) * group_size
        W_g = W_cur[:, :group_size]
        U_gg = U32[c0:c1, c0:c1]
        sc_g, bi_g = _fit_gptq_group_scales(W_g, U_gg, bits=bits, group_size=group_size, qmax=qmax, target_dtype=target_dtype)
        sc_groups.append(sc_g)
        bi_groups.append(bi_g)

        q_g, Err_g = group_fn(W_g, sc_g.astype(mx.float32), bi_g.astype(mx.float32), U_gg)
        q_groups.append(q_g)

        if c1 < D:
            W_cur = W_cur[:, group_size:] - mx.matmul(Err_g, U32[c0:c1, c1:])

        if (gb + 1) % eval_every == 0 or (gb + 1) == n_groups:
            if c1 < D:
                mx.eval(W_cur, *q_groups[-eval_every:], *sc_groups[-eval_every:], *bi_groups[-eval_every:])
            else:
                mx.eval(*q_groups, *sc_groups, *bi_groups)

    q_all = mx.concatenate(q_groups, axis=1)
    w_q = _pack_quantized_ints(q_all, bits)
    scales = mx.concatenate(sc_groups, axis=1)
    biases = mx.concatenate(bi_groups, axis=1)
    mx.eval(w_q, scales, biases)
    return w_q, scales, biases


def _gpu_gptq_quantize_weights_act_order(
    w32: mx.array,
    H_reg_np: np.ndarray,
    U_orig: Optional[mx.array],
    bits: int,
    group_size: int,
    target_dtype: mx.Dtype,
    eval_every: int = 4,
) -> tuple[mx.array, mx.array, mx.array]:
    """Run static-group GPTQ with column ordering by descending diag(H) (act_order=True)."""
    out_f, D = w32.shape
    if D % group_size != 0:
        raise ValueError(f"Weight input dim {D} must be divisible by group_size {group_size}")

    diag_h = np.diag(H_reg_np)
    perm = np.argsort(-diag_h, kind="stable").astype(np.int32)
    if np.array_equal(perm, np.arange(D, dtype=np.int32)) and U_orig is not None:
        return _gpu_gptq_quantize_weights(w32, U_orig, bits=bits, group_size=group_size, target_dtype=target_dtype)

    qmax = (1 << bits) - 1
    n_groups = D // group_size
    w_f32 = w32.astype(mx.float32)
    diag_h_mx = mx.array(np.ascontiguousarray(np.maximum(diag_h, 1e-8), dtype=np.float32), dtype=mx.float32)

    # Fit static scales/biases on original contiguous groups before column permutation.
    sc_groups: list[mx.array] = []
    bi_groups: list[mx.array] = []
    dummy_u = mx.eye(group_size, dtype=mx.float32)
    for gb in range(n_groups):
        c0, c1 = gb * group_size, (gb + 1) * group_size
        sc_g, bi_g = _fit_gptq_group_scales(
            w_f32[:, c0:c1],
            dummy_u,
            bits=bits,
            group_size=group_size,
            qmax=qmax,
            target_dtype=target_dtype,
            col_weights=diag_h_mx[c0:c1],
        )
        sc_groups.append(sc_g)
        bi_groups.append(bi_g)
    scales = mx.concatenate(sc_groups, axis=1)
    biases = mx.concatenate(bi_groups, axis=1)

    H_perm_np = np.ascontiguousarray(H_reg_np[np.ix_(perm, perm)], dtype=np.float64)
    U_perm = mx.array(_invert_cholesky_upper_fp64_spd(H_perm_np), dtype=mx.float32)

    perm_mx = mx.array(perm, dtype=mx.int32)
    inv_perm_mx = mx.array(np.argsort(perm, kind="stable").astype(np.int32), dtype=mx.int32)
    grp_of_perm = mx.array(perm // group_size, dtype=mx.int32)

    W_cur = w_f32[:, perm_mx]
    sc_perm = scales[:, grp_of_perm].astype(mx.float32)
    bi_perm = biases[:, grp_of_perm].astype(mx.float32)
    mx.eval(W_cur, sc_perm, bi_perm, U_perm)

    block_cols = math.gcd(D, 64)
    if block_cols <= 0:
        block_cols = min(64, D)
    block_fn = _get_gptq_act_order_block_fn(block_cols, qmax)
    n_blocks = D // block_cols

    q_blocks: list[mx.array] = []
    for b in range(n_blocks):
        c0, c1 = b * block_cols, (b + 1) * block_cols
        q_b, Err_b = block_fn(W_cur[:, :block_cols], sc_perm[:, c0:c1], bi_perm[:, c0:c1], U_perm[c0:c1, c0:c1])
        q_blocks.append(q_b)
        if c1 < D:
            W_cur = W_cur[:, block_cols:] - mx.matmul(Err_b, U_perm[c0:c1, c1:])
        if (b + 1) % eval_every == 0 or (b + 1) == n_blocks:
            if c1 < D:
                mx.eval(W_cur, *q_blocks[-eval_every:])
            else:
                mx.eval(*q_blocks)

    q_perm = mx.concatenate(q_blocks, axis=1)
    q_all = q_perm[:, inv_perm_mx]
    w_q = _pack_quantized_ints(q_all, bits)
    mx.eval(w_q, scales, biases)
    return w_q, scales, biases


def gptq_quantize_linear(
    weight: mx.array,
    calibration_x: Optional[mx.array | Sequence[mx.array]] = None,
    bias: Optional[mx.array] = None,
    bits: int = 4,
    group_size: int = 64,
    damp: float = 0.01,
    precomputed_u: Optional[mx.array | np.ndarray] = None,
    dtype: Optional[mx.Dtype] = None,
    act_order: bool = False,
    precomputed_h: Optional[mx.array | np.ndarray] = None,
) -> nn.QuantizedLinear:
    """Quantize a dense linear weight directly to native ``nn.QuantizedLinear`` using GPU GPTQ."""
    out_f, in_f = weight.shape
    target_dtype = dtype if dtype is not None else (
        weight.dtype if weight.dtype in (mx.float16, mx.bfloat16) else mx.float32
    )

    U_mx: Optional[mx.array] = None
    H_reg_np: Optional[np.ndarray] = None
    if precomputed_h is not None:
        H_raw_np = np.asarray(precomputed_h, dtype=np.float64)
        if precomputed_u is not None:
            U_mx = precomputed_u if isinstance(precomputed_u, mx.array) else mx.array(precomputed_u, dtype=mx.float32)
            H_reg_np = H_raw_np
        else:
            U_np, used_reg = _invert_cholesky_upper_fp64_with_reg(H_raw_np, damp=damp)
            U_mx = mx.array(U_np)
            H_reg_np = H_raw_np + used_reg * np.eye(in_f, dtype=np.float64)
    elif precomputed_u is not None:
        U_mx = precomputed_u if isinstance(precomputed_u, mx.array) else mx.array(precomputed_u, dtype=mx.float32)
        if act_order:
            U_np = np.asarray(U_mx, dtype=np.float64)
            U_inv = scipy.linalg.solve_triangular(
                U_np, np.eye(in_f, dtype=np.float64), lower=False, check_finite=False
            )
            H_reg_np = U_inv @ U_inv.T
    elif calibration_x is not None:
        if act_order:
            U_mx, H_reg_mx = _compute_full_hessian_and_cholesky(
                calibration_x,
                in_features=in_f,
                damp=damp,
                sign_in=None,
                block_dim=None,
                pre_rotated=True,
            )
            if H_reg_mx is not None:
                H_reg_np = np.array(H_reg_mx, dtype=np.float64)
        else:
            U_mx = _compute_full_hessian_cholesky(
                calibration_x,
                in_features=in_f,
                damp=damp,
                sign_in=None,
                block_dim=None,
                pre_rotated=True,
            )

    ql = nn.QuantizedLinear(in_f, out_f, bias=(bias is not None), group_size=group_size, bits=bits)
    if U_mx is None:
        ql.weight, ql.scales, *biases = mx.quantize(
            weight.astype(target_dtype), group_size=group_size, bits=bits
        )
        ql.biases = biases[0] if biases else None
    elif act_order and H_reg_np is not None:
        ql.weight, ql.scales, ql.biases = _gpu_gptq_quantize_weights_act_order(
            weight.astype(mx.float32),
            H_reg_np,
            U_mx,
            bits=bits,
            group_size=group_size,
            target_dtype=target_dtype,
        )
    else:
        ql.weight, ql.scales, ql.biases = _gpu_gptq_quantize_weights(
            weight.astype(mx.float32), U_mx, bits=bits, group_size=group_size, target_dtype=target_dtype
        )

    if bias is not None:
        ql.bias = bias.astype(target_dtype)
    mx.eval(ql.weight, ql.scales)
    if ql.biases is not None:
        mx.eval(ql.biases)
    return ql


class HadamardQuantLinear(nn.Module):
    """Low-bit (2/3/4-bit) quantized linear layer using QuIP# / QuaRot / SpinQuant-style random Hadamard incoherence.

    Supports:
    - Arbitrary ``in_features`` (block-diagonal Hadamard with 0% padding on multiples of >=64,
      or zero-padding to ``next_pow2`` for irregular dimensions).
    - Optional ``full_hadamard=True`` for full-dimension Kronecker Hadamard ``H_m (x) H_{2^k}``.
    - Optional ``two_sided=False`` and ``pre_rotated_input=True`` so shared block rotations
      pay only ONE Metal FWHT across parallel Q/K/V or Gate/Up projections.
    - ``compile_safe=True`` to guarantee stateless execution compatible with ``mx.compile``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bits: int = 4,
        group_size: int = 64,
        bias: bool = True,
        seed: int = 0,
        two_sided: Optional[bool] = None,
        pre_rotated_input: bool = False,
        sign_in: Optional[mx.array] = None,
        compile_safe: bool = False,
        full_hadamard: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.full_hadamard = bool(full_hadamard)
        self.padded_in, self.block_dim = _choose_hadamard_dim(in_features, full_hadamard=self.full_hadamard)
        if sign_in is not None and sign_in.shape[0] != self.padded_in:
            self.padded_in = int(sign_in.shape[0])
            self.block_dim = (
                _choose_hadamard_dim(self.padded_in, full_hadamard=self.full_hadamard)[1]
                if self.full_hadamard
                else self.padded_in
            )
        self.out_features = out_features
        self.bits = bits
        self.group_size = min(group_size, self.padded_in)
        self.pre_rotated_input = pre_rotated_input
        self.compile_safe = bool(compile_safe)
        is_out_pow2 = (out_features & (out_features - 1)) == 0 and out_features >= 2
        self.two_sided = is_out_pow2 if two_sided is None else (two_sided and is_out_pow2)

        rng = np.random.default_rng(seed)
        self.sign_in = (
            sign_in
            if sign_in is not None
            else mx.array(rng.choice([-1.0, 1.0], size=(self.padded_in,)).astype(np.float32))
        )
        self.sign_out = (
            mx.array(rng.choice([-1.0, 1.0], size=(out_features,)).astype(np.float32))
            if self.two_sided
            else None
        )

        w_init = mx.random.normal((out_features, self.padded_in)) * math.sqrt(1.0 / self.padded_in)
        self.w_q, self.scales, self.biases = mx.quantize(w_init, group_size=self.group_size, bits=self.bits)
        self.bias = mx.zeros((out_features,)) if bias else None
        self._rot_slot: Optional[_RotationSlot] = None

    @property
    def quantized_bytes(self) -> int:
        total = self.w_q.nbytes + self.scales.nbytes + self.biases.nbytes
        if self.bias is not None:
            total += self.bias.nbytes
        return int(total)

    @staticmethod
    def incoherence_ratio(W: mx.array) -> float:
        """Compute QuIP# mu-incoherence metric: max|W_ij| * sqrt(m*n) / ||W||_F."""
        frob = mx.sqrt(mx.sum(W * W))
        max_abs = mx.max(mx.abs(W))
        val = (max_abs * math.sqrt(W.size)) / mx.maximum(frob, mx.array(1e-12, dtype=W.dtype))
        mx.eval(val)
        return float(val.item())

    def rotate_input(self, x: mx.array) -> mx.array:
        """Apply input Hadamard rotation R_in = Q diag(sign_in) (reusable across parallel layers)."""
        return apply_randomized_hadamard(
            x, self.sign_in, block_dim=self.block_dim, full_hadamard=self.full_hadamard
        )

    @staticmethod
    def _rotate_weight(weight: mx.array, layer: "HadamardQuantLinear") -> mx.array:
        """Apply randomized block-diagonal / Kronecker Walsh-Hadamard rotations along weight rows."""
        w_in = weight.astype(mx.float32)
        w_rot = apply_randomized_hadamard(
            w_in,
            layer.sign_in.astype(mx.float32),
            block_dim=layer.block_dim,
            full_hadamard=layer.full_hadamard,
        )
        if layer.two_sided:
            w_rot = fast_walsh_hadamard((w_rot * layer.sign_out.astype(mx.float32)[:, None]).T, normalize=True).T
        return w_rot

    @classmethod
    def from_linear(
        cls,
        weight: mx.array,
        bias: Optional[mx.array] = None,
        bits: int = 4,
        group_size: int = 64,
        seed: int = 0,
        two_sided: Optional[bool] = None,
        pre_rotated_input: bool = False,
        sign_in: Optional[mx.array] = None,
        compile_safe: bool = False,
        dtype: Optional[mx.Dtype] = None,
        full_hadamard: bool = False,
    ) -> "HadamardQuantLinear":
        """Rotate dense weight matrix W (out_features, in_features) into Hadamard space and quantize."""
        out_f, in_f = weight.shape
        layer = cls(
            in_f,
            out_f,
            bits=bits,
            group_size=group_size,
            bias=bias is not None,
            seed=seed,
            two_sided=two_sided,
            pre_rotated_input=pre_rotated_input,
            sign_in=sign_in,
            compile_safe=compile_safe,
            full_hadamard=full_hadamard,
        )
        target_dtype = dtype if dtype is not None else (
            weight.dtype if weight.dtype in (mx.float16, mx.bfloat16) else mx.float32
        )
        layer.sign_in = layer.sign_in.astype(target_dtype)
        if layer.sign_out is not None:
            layer.sign_out = layer.sign_out.astype(target_dtype)
        w_rot = cls._rotate_weight(weight, layer).astype(target_dtype)
        layer.w_q, layer.scales, layer.biases = mx.quantize(
            w_rot, group_size=layer.group_size, bits=bits
        )
        if bias is not None:
            layer.bias = bias.astype(target_dtype)
        mx.eval(layer.sign_in, layer.w_q, layer.scales, layer.biases)
        return layer

    @classmethod
    def compute_hessian_cholesky(
        cls,
        calibration_x: mx.array | Sequence[mx.array],
        in_features: int,
        sign_in: mx.array,
        group_size: int = 64,
        damp: float = 0.01,
        pre_rotated_input: bool = False,
        full_hadamard: bool = False,
    ) -> np.ndarray:
        """Compute full D x D upper-triangular Cholesky factor U = chol(H^{-1})^T in FP64 -> FP32."""
        del group_size
        D_pad, block_dim = _choose_hadamard_dim(in_features, full_hadamard=full_hadamard)
        if sign_in.shape[0] != D_pad:
            block_dim = int(sign_in.shape[0])
        U_mx = _compute_full_hessian_cholesky(
            calibration_x,
            in_features=in_features,
            damp=damp,
            sign_in=sign_in,
            block_dim=block_dim,
            pre_rotated=pre_rotated_input,
            full_hadamard=full_hadamard,
        )
        if U_mx is None:
            return np.eye(int(sign_in.shape[0]), dtype=np.float32)
        return np.ascontiguousarray(np.array(U_mx, dtype=np.float32), dtype=np.float32)

    @classmethod
    def from_linear_hessian(
        cls,
        weight: mx.array,
        calibration_x: Optional[mx.array | Sequence[mx.array]] = None,
        bias: Optional[mx.array] = None,
        bits: int = 4,
        group_size: int = 64,
        damp: float = 0.01,
        seed: int = 0,
        two_sided: bool = False,
        pre_rotated_input: bool = False,
        sign_in: Optional[mx.array] = None,
        precomputed_u_blk: Optional[mx.array | np.ndarray] = None,
        compile_safe: bool = False,
        dtype: Optional[mx.Dtype] = None,
        full_hadamard: bool = False,
        act_order: bool = False,
    ) -> "HadamardQuantLinear":
        """Rotate W into Hadamard space and quantize with all-GPU full-Hessian GPTQ compensation."""
        out_f, in_f = weight.shape
        layer = cls(
            in_f,
            out_f,
            bits=bits,
            group_size=group_size,
            bias=bias is not None,
            seed=seed,
            two_sided=two_sided,
            pre_rotated_input=pre_rotated_input,
            sign_in=sign_in,
            compile_safe=compile_safe,
            full_hadamard=full_hadamard,
        )

        target_dtype = dtype if dtype is not None else (
            weight.dtype if weight.dtype in (mx.float16, mx.bfloat16) else mx.float32
        )
        layer.sign_in = layer.sign_in.astype(target_dtype)
        if layer.sign_out is not None:
            layer.sign_out = layer.sign_out.astype(target_dtype)

        U_mx: Optional[mx.array] = None
        H_reg_np: Optional[np.ndarray] = None
        if precomputed_u_blk is not None:
            if isinstance(precomputed_u_blk, mx.array):
                if precomputed_u_blk.ndim == 2:
                    U_mx = precomputed_u_blk.astype(mx.float32)
                elif precomputed_u_blk.ndim == 3 and precomputed_u_blk.shape[0] == 1:
                    U_mx = precomputed_u_blk[0].astype(mx.float32)
                else:
                    blocks = [np.asarray(precomputed_u_blk[b], dtype=np.float32) for b in range(precomputed_u_blk.shape[0])]
                    U_mx = mx.array(scipy.linalg.block_diag(*blocks), dtype=mx.float32)
            else:
                u_arr = np.asarray(precomputed_u_blk, dtype=np.float32)
                if u_arr.ndim == 2:
                    U_mx = mx.array(u_arr)
                elif u_arr.ndim == 3 and u_arr.shape[0] == 1:
                    U_mx = mx.array(u_arr[0])
                else:
                    U_mx = mx.array(scipy.linalg.block_diag(*[u_arr[b] for b in range(u_arr.shape[0])]))
            if act_order and U_mx is not None:
                U_np = np.asarray(U_mx, dtype=np.float64)
                U_inv = scipy.linalg.solve_triangular(
                    U_np, np.eye(layer.padded_in, dtype=np.float64), lower=False, check_finite=False
                )
                H_reg_np = U_inv @ U_inv.T
        else:
            if calibration_x is None:
                raise ValueError("calibration_x or precomputed_u_blk must be provided")
            if act_order:
                U_mx, H_reg_mx = _compute_full_hessian_and_cholesky(
                    calibration_x,
                    in_features=in_f,
                    damp=damp,
                    sign_in=layer.sign_in,
                    block_dim=layer.block_dim,
                    pre_rotated=pre_rotated_input,
                    full_hadamard=layer.full_hadamard,
                )
                if H_reg_mx is not None:
                    H_reg_np = np.array(H_reg_mx, dtype=np.float64)
            else:
                U_mx = _compute_full_hessian_cholesky(
                    calibration_x,
                    in_features=in_f,
                    damp=damp,
                    sign_in=layer.sign_in,
                    block_dim=layer.block_dim,
                    pre_rotated=pre_rotated_input,
                    full_hadamard=layer.full_hadamard,
                )

        if U_mx is None:
            return cls.from_linear(
                weight,
                bias=bias,
                bits=bits,
                group_size=group_size,
                seed=seed,
                two_sided=two_sided,
                pre_rotated_input=pre_rotated_input,
                sign_in=layer.sign_in,
                compile_safe=compile_safe,
                dtype=target_dtype,
                full_hadamard=layer.full_hadamard,
            )

        w_rot = cls._rotate_weight(weight, layer)
        mx.eval(w_rot)
        if act_order and H_reg_np is not None:
            layer.w_q, layer.scales, layer.biases = _gpu_gptq_quantize_weights_act_order(
                w_rot, H_reg_np, U_mx, bits=bits, group_size=layer.group_size, target_dtype=target_dtype
            )
        else:
            layer.w_q, layer.scales, layer.biases = _gpu_gptq_quantize_weights(
                w_rot, U_mx, bits=bits, group_size=layer.group_size, target_dtype=target_dtype
            )

        if bias is not None:
            layer.bias = bias.astype(target_dtype)
        mx.eval(layer.sign_in, layer.w_q, layer.scales, layer.biases)
        return layer

    def __call__(self, x: mx.array) -> mx.array:
        if self.pre_rotated_input:
            x_rot = x
        elif not self.compile_safe and self._rot_slot is not None:
            slot = self._rot_slot
            if slot.x is x and slot.rot is not None:
                x_rot = slot.rot
                slot.uses += 1
            else:
                x_rot = self.rotate_input(x)
                slot.x = x
                slot.rot = x_rot
                slot.uses = 1
            if slot.uses >= slot.total:
                slot.x = None
                slot.rot = None
                slot.uses = 0
        else:
            x_rot = self.rotate_input(x)
        sc = self.scales.astype(x_rot.dtype) if self.scales.dtype != x_rot.dtype else self.scales
        bi = self.biases.astype(x_rot.dtype) if self.biases.dtype != x_rot.dtype else self.biases
        y = mx.quantized_matmul(
            x_rot,
            self.w_q,
            scales=sc,
            biases=bi,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
        )
        if self.two_sided:
            y = fast_walsh_hadamard(y, normalize=True) * self.sign_out.astype(y.dtype)
        if self.bias is not None:
            y = y + self.bias.astype(y.dtype)
        return y
