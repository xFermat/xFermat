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
_GPTQ_GROUP_FN_CACHE: dict[tuple[int, int], object] = {}


def _get_signed_fwht_metal_kernel(D: int, n_blk: int, normalize: bool, inverse: bool = False):
    """Compile a fused Metal kernel for sign-flip + block-diagonal FWHT (forward or inverse)."""
    key = (D, n_blk, normalize, inverse)
    if key in _SIGNED_FWHT_KERNEL_CACHE:
        return _SIGNED_FWHT_KERNEL_CACHE[key]

    norm_expr = f"1.0f / metal::sqrt((float){D})" if normalize else "1.0f"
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
        source=source,
    )
    _SIGNED_FWHT_KERNEL_CACHE[key] = kernel
    return kernel


def _signed_fwht_metal_raw(
    x: mx.array, sign: mx.array, block_dim: int, normalize: bool, inverse: bool = False
) -> mx.array:
    """Execute fused sign-flip + block-diagonal FWHT along last dim in ONE Metal SRAM dispatch."""
    total_in = x.shape[-1]
    n_blk = total_in // block_dim
    orig_shape = x.shape
    flat = x.reshape(-1, block_dim)
    rows_blk = flat.shape[0]
    tpg = block_dim // 2
    kernel = _get_signed_fwht_metal_kernel(block_dim, n_blk, normalize, inverse=inverse)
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
    """Compile a D-specialized Metal SRAM Fast Walsh-Hadamard kernel."""
    key = (D, normalize)
    if key in _FWHT_KERNEL_CACHE:
        return _FWHT_KERNEL_CACHE[key]

    norm_expr = f"1.0f / metal::sqrt((float){D})" if normalize else "1.0f"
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
        source=source,
    )
    _FWHT_KERNEL_CACHE[key] = kernel
    return kernel


def _fwht_metal_raw(x: mx.array, normalize: bool) -> mx.array:
    """Execute Fast Walsh-Hadamard Transform along the last dimension using Metal SRAM."""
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
    tpg = D // 2
    kernel = _get_fwht_metal_kernel(D, normalize)
    out = kernel(
        inputs=[flat],
        template=[("T", x.dtype)],
        grid=(rows * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[flat.shape],
        output_dtypes=[x.dtype],
    )[0]
    return out.reshape(orig_shape)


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
    """Differentiable O(D log D) Fast Walsh-Hadamard Transform via custom Metal SRAM shader."""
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


def _choose_hadamard_dim(in_features: int) -> tuple[int, int]:
    """Choose (padded_in, block_dim) avoiding zero-padding bloat on LLM dims like 896 or 4864.

    If a power of 2 >= 64 divides ``in_features`` evenly, use block-diagonal Walsh-Hadamard
    of size ``min(pow2_divisor, 1024)`` with zero padding overhead. Otherwise pad up to ``next_pow2``.
    """
    if (in_features & (in_features - 1)) == 0:
        return in_features, max(1, in_features)
    pow2_div = in_features & -in_features
    if pow2_div >= 64:
        return in_features, min(pow2_div, 1024)
    p2 = next_pow2(in_features)
    return p2, p2


def _apply_hadamard_core(
    x: mx.array, sign: mx.array, block_dim: Optional[int] = None, inverse: bool = False
) -> mx.array:
    """Apply randomized block-Hadamard transform (forward R = diag(s) H_blk or inverse R^T = H_blk diag(s))."""
    in_dim = x.shape[-1]
    pad_dim = sign.shape[0]
    if in_dim < pad_dim:
        pad_spec = [(0, 0)] * (x.ndim - 1) + [(0, pad_dim - in_dim)]
        x = mx.pad(x, pad_spec)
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


def apply_randomized_hadamard(x: mx.array, sign: mx.array, block_dim: Optional[int] = None) -> mx.array:
    """Rotate last dim via R = diag(sign) H_{block}, fused into one Metal kernel when block_dim <= 2048."""
    return _apply_hadamard_core(x, sign, block_dim=block_dim, inverse=False)


def apply_inverse_hadamard(y: mx.array, sign: mx.array, block_dim: Optional[int] = None) -> mx.array:
    """Invert randomized block-Hadamard rotation via R^T = H_{block} diag(sign) in one Metal dispatch."""
    return _apply_hadamard_core(y, sign, block_dim=block_dim, inverse=True)


class FermatFinalNorm(nn.Module):
    """Wraps final Transformer norm after R1-folded blocks: un-rotates residual, runs norm, optionally re-rotates."""

    def __init__(
        self,
        orig_norm: nn.Module,
        sign_r1: mx.array,
        block_dim: int,
        re_rotate_for_tied_head: bool = False,
    ) -> None:
        super().__init__()
        self.orig_norm = orig_norm
        self.sign_r1 = sign_r1
        self.block_dim = int(block_dim)
        self.re_rotate_for_tied_head = bool(re_rotate_for_tied_head)

    def __call__(self, x: mx.array) -> mx.array:
        h = apply_inverse_hadamard(x, self.sign_r1, block_dim=self.block_dim)
        z = self.orig_norm(h)
        if self.re_rotate_for_tied_head:
            z = apply_randomized_hadamard(z, self.sign_r1, block_dim=self.block_dim)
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


def _accumulate_hessian_gpu(
    calibration_x: mx.array | Sequence[mx.array],
    in_features: int,
    sign_in: Optional[mx.array] = None,
    block_dim: Optional[int] = None,
    pre_rotated: bool = True,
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
                chunk = apply_randomized_hadamard(chunk, sign32, block_dim=block_dim)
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
) -> tuple[Optional[mx.array], Optional[mx.array]]:
    H_mx, n_total = _accumulate_hessian_gpu(
        calibration_x,
        in_features=in_features,
        sign_in=sign_in,
        block_dim=block_dim,
        pre_rotated=pre_rotated,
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
    )


def _compute_full_hessian_cholesky(
    calibration_x: mx.array | Sequence[mx.array],
    in_features: int,
    damp: float = 0.01,
    sign_in: Optional[mx.array] = None,
    block_dim: Optional[int] = None,
    pre_rotated: bool = True,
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


def _fit_gptq_group_scales(
    W_g: mx.array,
    U_gg: mx.array,
    bits: int,
    group_size: int,
    qmax: int,
    target_dtype: mx.Dtype,
) -> tuple[mx.array, mx.array]:
    """Select per-row group scale/bias via Hessian-weighted clipping search."""
    _, sc0, bi0 = mx.quantize(W_g.astype(target_dtype), group_size=group_size, bits=bits)
    if bits > 4 or group_size < 32:
        return sc0, bi0

    sc0_32 = sc0.astype(mx.float32)
    bi0_32 = bi0.astype(mx.float32)
    span0 = float(qmax) * sc0_32
    mid = bi0_32 + 0.5 * span0
    w_col = 1.0 / mx.maximum(mx.diag(U_gg) ** 2, mx.array(1e-8, dtype=mx.float32))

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


def gptq_quantize_linear(
    weight: mx.array,
    calibration_x: Optional[mx.array | Sequence[mx.array]] = None,
    bias: Optional[mx.array] = None,
    bits: int = 4,
    group_size: int = 64,
    damp: float = 0.01,
    precomputed_u: Optional[mx.array | np.ndarray] = None,
    dtype: Optional[mx.Dtype] = None,
) -> nn.QuantizedLinear:
    """Quantize a dense linear weight directly to native ``nn.QuantizedLinear`` using GPU GPTQ."""
    out_f, in_f = weight.shape
    target_dtype = dtype if dtype is not None else (
        weight.dtype if weight.dtype in (mx.float16, mx.bfloat16) else mx.float32
    )

    U_mx: Optional[mx.array] = None
    if precomputed_u is not None:
        U_mx = precomputed_u if isinstance(precomputed_u, mx.array) else mx.array(precomputed_u, dtype=mx.float32)
    elif calibration_x is not None:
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
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.padded_in, self.block_dim = _choose_hadamard_dim(in_features)
        if sign_in is not None and sign_in.shape[0] != self.padded_in:
            self.padded_in = int(sign_in.shape[0])
            self.block_dim = self.padded_in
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
        """Apply input Hadamard rotation R_in = diag(sign_in) H (reusable across parallel layers)."""
        return apply_randomized_hadamard(x, self.sign_in, block_dim=self.block_dim)

    @staticmethod
    def _rotate_weight(weight: mx.array, layer: "HadamardQuantLinear") -> mx.array:
        """Apply randomized block-diagonal / padded Walsh-Hadamard rotations along weight rows."""
        w_in = weight.astype(mx.float32)
        w_rot = apply_randomized_hadamard(w_in, layer.sign_in.astype(mx.float32), block_dim=layer.block_dim)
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
    ) -> np.ndarray:
        """Compute full D x D upper-triangular Cholesky factor U = chol(H^{-1})^T in FP64 -> FP32."""
        del group_size
        D_pad, block_dim = _choose_hadamard_dim(in_features)
        if sign_in.shape[0] != D_pad:
            block_dim = int(sign_in.shape[0])
        U_mx = _compute_full_hessian_cholesky(
            calibration_x,
            in_features=in_features,
            damp=damp,
            sign_in=sign_in,
            block_dim=block_dim,
            pre_rotated=pre_rotated_input,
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
        )

        target_dtype = dtype if dtype is not None else (
            weight.dtype if weight.dtype in (mx.float16, mx.bfloat16) else mx.float32
        )
        layer.sign_in = layer.sign_in.astype(target_dtype)
        if layer.sign_out is not None:
            layer.sign_out = layer.sign_out.astype(target_dtype)

        U_mx: Optional[mx.array] = None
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
        else:
            if calibration_x is None:
                raise ValueError("calibration_x or precomputed_u_blk must be provided")
            U_mx = _compute_full_hessian_cholesky(
                calibration_x,
                in_features=in_f,
                damp=damp,
                sign_in=layer.sign_in,
                block_dim=layer.block_dim,
                pre_rotated=pre_rotated_input,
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
            )

        w_rot = cls._rotate_weight(weight, layer)
        mx.eval(w_rot)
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
