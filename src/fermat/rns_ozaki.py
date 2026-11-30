"""Pillar 1: Exact FP64 GPU Matrix Multiplication via Ozaki Scheme I/II & Chinese Remainder Theorem.

Implements:
- Uchino, Ozaki, & Imamura (2025), "Ozaki Scheme II: A GEMM-oriented emulation of
  floating-point matrix multiplication using an integer modular technique" (arXiv:2504.08009).
- Ootomo, Ozaki, & Yokota (2024), "DGEMM on Integer Matrix Multiplication Unit"
  (arXiv:2306.11975).

Apple Silicon GPUs lack native IEEE-754 float64 tensor/matrix hardware. By scaling
floating-point matrices into exact fixed-point (or residual-sliced) integers and mapping
matrix products across pairwise-coprime residue rings Z / m_r Z, every modular product fits
strictly within the 24-bit exact integer mantissa of float32 (or int32 Metal registers):
- 1-pass ``ozaki2`` with exact 150-bit mixed-radix Garner CRT guarantees block-exponent
  fixed-point accuracy ``|dC_ij| <= O(u * ||A_{i,:}||_inf * ||B_{:,j}||_inf)``
  (not unconditional IEEE-754 under >57-bit intra-row dynamic range).
- Multi-slice ``ozaki_crt_sliced`` restores multi-exponent IEEE-754 dynamic range across
  ill-conditioned intra-row scales via residual mantissa splitting and GPU int64 Garner CRT.
"""

from __future__ import annotations

import math
from typing import Literal

import mlx.core as mx
import numpy as np

# 24 pairwise-coprime moduli <= 128; product M ≈ 2^135.86 < 2^149, max centered residue <= 64.
OZAKI2_MODULI_24: tuple[int, ...] = (
    128, 81, 125, 49, 121, 13, 17, 19, 23, 29, 31, 37,
    41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89,
)

# 11 pairwise-coprime moduli whose product M ≈ 2^59.21 < 2^62 (exact single int64 Garner CRT).
OZAKI_SLICE_MODULI_11: tuple[int, ...] = (
    128, 81, 125, 49, 121, 13, 17, 19, 23, 29, 31,
)

_METAL_RNS_GEMM_KERNEL = None
_METAL_SPLIT32_CACHE: dict[int, object] = {}
_METAL_RECON_GARNER_150B_CACHE: dict[int, object] = {}
_METAL_GARNER_INT64_CACHE: dict[int, object] = {}


def _get_metal_split32_kernel(num_moduli: int):
    """Lazily compile Metal kernel splitting 57-bit int64 into 32-bit halves mod R coprime rings."""
    if num_moduli in _METAL_SPLIT32_CACHE:
        return _METAL_SPLIT32_CACHE[num_moduli]
    source = f"""
        uint idx = thread_position_in_grid.x;
        uint total = size_arr[0];
        if (idx >= total) return;
        long val = x_int[idx];
        int hi = (int)(val >> 29);
        int lo = (int)(val & ((1L << 29) - 1L));
        for (uint r = 0; r < {num_moduli}; ++r) {{
            int m = mods[r];
            int rem = ((hi % m) * s29[r] + (lo % m)) % m;
            if (rem < 0) rem += m;
            if (rem > (m >> 1)) rem -= m;
            out[r * total + idx] = (float)rem;
        }}
    """
    kernel = mx.fast.metal_kernel(
        name=f"fermat_rns_split32_r{num_moduli}",
        input_names=["x_int", "mods", "s29", "size_arr"],
        output_names=["out"],
        source=source,
    )
    _METAL_SPLIT32_CACHE[num_moduli] = kernel
    return kernel


def _get_metal_reconstruct_garner_150b_kernel(num_moduli: int):
    """Lazily compile Metal exact mixed-radix Garner CRT kernel producing signed 3x50-bit limbs."""
    if num_moduli in _METAL_RECON_GARNER_150B_CACHE:
        return _METAL_RECON_GARNER_150B_CACHE[num_moduli]
    source = f"""
        uint idx = thread_position_in_grid.x;
        uint total = size_arr[0];
        if (idx >= total) return;

        int v[{num_moduli}];
        int m0 = mods[0];
        int c0 = (int)metal::rint((float)c_in[idx]);
        int r0 = c0 % m0;
        if (r0 < 0) r0 += m0;
        v[0] = r0;

        for (uint i = 1; i < {num_moduli}; ++i) {{
            int mi = mods[i];
            int ci = (int)metal::rint((float)c_in[i * total + idx]);
            int ri = ci % mi;
            if (ri < 0) ri += mi;

            int s_mod = v[i - 1] % mi;
            for (int j = (int)i - 2; j >= 0; --j) {{
                s_mod = (s_mod * mods[j] + v[j]) % mi;
            }}
            int diff = ri - s_mod;
            if (diff < 0) diff += mi;
            v[i] = (diff * inv_prod[i]) % mi;
        }}

        constexpr ulong MASK50 = (1UL << 50) - 1UL;
        ulong l0 = (ulong)v[{num_moduli} - 1];
        ulong l1 = 0UL;
        ulong l2 = 0UL;
        for (int i = {num_moduli} - 2; i >= 0; --i) {{
            ulong mi = (ulong)mods[i];
            ulong p0 = l0 * mi + (ulong)v[i];
            ulong carry0 = p0 >> 50;
            l0 = p0 & MASK50;

            ulong p1 = l1 * mi + carry0;
            ulong carry1 = p1 >> 50;
            l1 = p1 & MASK50;

            l2 = l2 * mi + carry1;
        }}

        ulong M0 = (ulong)m_limbs[0];
        ulong M1 = (ulong)m_limbs[1];
        ulong M2 = (ulong)m_limbs[2];
        ulong H0 = (ulong)h_limbs[0];
        ulong H1 = (ulong)h_limbs[1];
        ulong H2 = (ulong)h_limbs[2];

        bool is_neg = (l2 > H2) || (l2 == H2 && (l1 > H1 || (l1 == H1 && l0 > H0)));
        if (is_neg) {{
            long d0 = (long)M0 - (long)l0;
            long b0 = 0;
            if (d0 < 0) {{ d0 += (1L << 50); b0 = 1; }}
            long d1 = (long)M1 - (long)l1 - b0;
            long b1 = 0;
            if (d1 < 0) {{ d1 += (1L << 50); b1 = 1; }}
            long d2 = (long)M2 - (long)l2 - b1;
            out_l0[idx] = -d0;
            out_l1[idx] = -d1;
            out_l2[idx] = -d2;
        }} else {{
            out_l0[idx] = (long)l0;
            out_l1[idx] = (long)l1;
            out_l2[idx] = (long)l2;
        }}
    """
    kernel = mx.fast.metal_kernel(
        name=f"fermat_rns_garner_150b_r{num_moduli}",
        input_names=["c_in", "mods", "inv_prod", "m_limbs", "h_limbs", "size_arr"],
        output_names=["out_l2", "out_l1", "out_l0"],
        source=source,
    )
    _METAL_RECON_GARNER_150B_CACHE[num_moduli] = kernel
    return kernel


def _get_metal_garner_int64_kernel(num_moduli: int):
    """Lazily compile Metal exact signed int64 Garner CRT kernel for batched slice pairs."""
    if num_moduli in _METAL_GARNER_INT64_CACHE:
        return _METAL_GARNER_INT64_CACHE[num_moduli]
    source = f"""
        uint elem = thread_position_in_grid.x;
        uint p = thread_position_in_grid.y;
        uint total = shape_info[0];
        uint n_pairs = shape_info[1];
        if (elem >= total || p >= n_pairs) return;

        uint base = p * {num_moduli} * total + elem;
        int v[{num_moduli}];
        int m0 = mods[0];
        int c0 = (int)metal::rint((float)c_in[base]);
        int r0 = c0 % m0;
        if (r0 < 0) r0 += m0;
        v[0] = r0;

        for (uint i = 1; i < {num_moduli}; ++i) {{
            int mi = mods[i];
            int ci = (int)metal::rint((float)c_in[base + i * total]);
            int ri = ci % mi;
            if (ri < 0) ri += mi;

            int s_mod = v[i - 1] % mi;
            for (int j = (int)i - 2; j >= 0; --j) {{
                s_mod = (s_mod * mods[j] + v[j]) % mi;
            }}
            int diff = ri - s_mod;
            if (diff < 0) diff += mi;
            v[i] = (diff * inv_prod[i]) % mi;
        }}

        long acc = (long)v[{num_moduli} - 1];
        for (int i = {num_moduli} - 2; i >= 0; --i) {{
            acc = acc * (long)mods[i] + (long)v[i];
        }}
        long M_prod = m_info[0];
        long M_half = m_info[1];
        out[p * total + elem] = (acc > M_half) ? (acc - M_prod) : acc;
    """
    kernel = mx.fast.metal_kernel(
        name=f"fermat_rns_garner_i64_r{num_moduli}",
        input_names=["c_in", "mods", "inv_prod", "m_info", "shape_info"],
        output_names=["out"],
        source=source,
    )
    _METAL_GARNER_INT64_CACHE[num_moduli] = kernel
    return kernel


def _get_metal_rns_gemm_kernel():
    """Lazily compile the custom Metal int32 modular tiled GEMM shader."""
    global _METAL_RNS_GEMM_KERNEL
    if _METAL_RNS_GEMM_KERNEL is not None:
        return _METAL_RNS_GEMM_KERNEL

    source = """
        constexpr uint TILE = 16;
        uint tx = thread_position_in_threadgroup.x;
        uint ty = thread_position_in_threadgroup.y;
        uint col = threadgroup_position_in_grid.x * TILE + tx;
        uint row = threadgroup_position_in_grid.y * TILE + ty;
        uint r = thread_position_in_grid.z;

        uint M = shape_info[0];
        uint K = shape_info[1];
        uint N = shape_info[2];
        int mod_m = moduli[r];

        threadgroup int As[TILE][TILE];
        threadgroup int Bs[TILE][TILE];

        long acc = 0;
        uint tiles = (K + TILE - 1) / TILE;
        for (uint t = 0; t < tiles; ++t) {
            uint kA = t * TILE + tx;
            uint kB = t * TILE + ty;
            As[ty][tx] = (row < M && kA < K) ? A_res[(r * M + row) * K + kA] : 0;
            Bs[ty][tx] = (kB < K && col < N) ? B_res[(r * K + kB) * N + col] : 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k = 0; k < TILE; ++k) {
                acc += (long)As[ty][k] * (long)Bs[k][tx];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (row < M && col < N) {
            long rem = acc % (long)mod_m;
            if (rem < 0) rem += (long)mod_m;
            if (rem > (long)(mod_m / 2)) rem -= (long)mod_m;
            C_res[(r * M + row) * N + col] = (int)rem;
        }
    """
    _METAL_RNS_GEMM_KERNEL = mx.fast.metal_kernel(
        name="fermat_rns_int32_gemm",
        input_names=["A_res", "B_res", "moduli", "shape_info"],
        output_names=["C_res"],
        source=source,
    )
    return _METAL_RNS_GEMM_KERNEL


def verify_coprime(moduli: tuple[int, ...]) -> None:
    """Assert that every pair of moduli is strictly coprime."""
    for i in range(len(moduli)):
        if moduli[i] < 2:
            raise ValueError(f"Modulus must be >= 2, got {moduli[i]}")
        for j in range(i + 1, len(moduli)):
            if math.gcd(moduli[i], moduli[j]) != 1:
                raise ValueError(f"Moduli {moduli[i]} and {moduli[j]} are not coprime")


def _two_sum(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Knuth error-free transformation: a + b = s + e in IEEE-754 float64."""
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


class CRTModularGEMM:
    """Exact FP64 GEMM executed on Apple Silicon GPU via Chinese Remainder Theorem.

    Supports four backend labels (three execution engines):
    - ``"gpu_150bit"`` / ``"gpu_120bit"`` (default, alias to exact 150-bit Garner CRT):
      Splits 57-bit integers into 32-bit halves across all rings inside Metal, batches
      ``mx.matmul`` on Apple GPU, and reconstructs exact signed 150-bit (3x50-bit limb)
      mixed-radix Garner CRT directly on the GPU without fraction cancellation.
    - ``"batched_simd"``: Batches all residue rings into GPU ``mx.matmul`` with exact
      150-bit mixed-radix Garner CRT reconstruction.
    - ``"metal_int32"``: Executes a custom 16x16 threadgroup-tiled ``int32``/``int64``
      modular GEMM kernel written in Metal Shading Language with exact 150-bit Garner CRT.

    Supports two precision schemes:
    - ``scheme="ozaki2"`` (1-pass CRT, Uchino et al. 2025): Guarantees block-exponent
      fixed-point accuracy ``|dC_ij| <= O(u * ||A_{i,:}||_inf * ||B_{:,j}||_inf)``
      (exact up to the ``precision_bits`` fixed-point quantization grid per row/column; not
      unconditional IEEE-754 under >57-bit intra-row dynamic range).
    - ``scheme="ozaki_crt_sliced"`` (multi-slice Ozaki + GPU int64 Garner CRT): Splits rows/cols
      into ``num_slices`` residual-rescaled ``slice_bits``-bit mantissa slices on GPU to restore
      multi-exponent IEEE-754 dynamic range under extreme intra-row scaling & cancellation.
    """

    def __init__(
        self,
        moduli: tuple[int, ...] = OZAKI2_MODULI_24,
        precision_bits: int = 57,
        k_chunk: int = 2048,
        backend: Literal["gpu_120bit", "gpu_150bit", "batched_simd", "metal_int32"] = "gpu_120bit",
    ) -> None:
        verify_coprime(moduli)
        if precision_bits < 24 or precision_bits > 60:
            raise ValueError("precision_bits must be in [24, 60]")
        if backend not in ("gpu_120bit", "gpu_150bit", "batched_simd", "metal_int32"):
            raise ValueError(f"Unsupported backend: {backend}")
        self.moduli = moduli
        self.precision_bits = precision_bits
        self.k_chunk = k_chunk
        self.backend = backend

        # Verify that k_chunk keeps inner products exact inside float32's 2^24 mantissa.
        max_res = max(m // 2 for m in moduli)
        if k_chunk * max_res * max_res >= (1 << 24):
            raise ValueError("k_chunk * (max_m/2)^2 exceeds float32 exact integer limit 2^24")

        M_total = 1
        for m in moduli:
            M_total *= m
        if M_total >= (1 << 149):
            raise ValueError("Product of moduli must be < 2^149 for signed 150-bit Garner limbs")
        self.M_total = M_total
        self.alphas = np.array([pow(M_total // m, -1, m) for m in moduli], dtype=np.int64)

        # Precompute exact mixed-radix Garner inverses and 3x50-bit limbs of M_total and M_total // 2.
        inv_prod = [1]
        prefix = moduli[0]
        for i in range(1, len(moduli)):
            mi = moduli[i]
            inv_prod.append(pow(prefix % mi, -1, mi))
            prefix *= mi
        self._inv_prod = np.array(inv_prod, dtype=np.int64)

        mask50 = (1 << 50) - 1
        half_M = M_total // 2
        self._m_limbs = (M_total & mask50, (M_total >> 50) & mask50, (M_total >> 100) & mask50)
        self._h_limbs = (half_M & mask50, (half_M >> 50) & mask50, (half_M >> 100) & mask50)

        self._mods_mx = mx.array(moduli, dtype=mx.int32)
        self._s29_mx = mx.array([(1 << 29) % m for m in moduli], dtype=mx.int32)
        self._inv_prod_mx = mx.array(inv_prod, dtype=mx.int32)
        self._m_limbs_mx = mx.array(self._m_limbs, dtype=mx.int64)
        self._h_limbs_mx = mx.array(self._h_limbs, dtype=mx.int64)
        mx.eval(self._mods_mx, self._s29_mx, self._inv_prod_mx, self._m_limbs_mx, self._h_limbs_mx)

        # Precompute constants for exact int64 Garner CRT (11-modulus multi-slice mode).
        verify_coprime(OZAKI_SLICE_MODULI_11)
        self._slice_moduli = OZAKI_SLICE_MODULI_11
        self._garner_invs = []
        slice_inv_prod = [1]
        slice_prefix = self._slice_moduli[0]
        for i, mi in enumerate(self._slice_moduli):
            row = [0] * i
            for j in range(i):
                row[j] = pow(self._slice_moduli[j], -1, mi)
            self._garner_invs.append(row)
            if i > 0:
                slice_inv_prod.append(pow(slice_prefix % mi, -1, mi))
                slice_prefix *= mi

        self._slice_M_prod = math.prod(self._slice_moduli)
        self._slice_mods_mx = mx.array(self._slice_moduli, dtype=mx.int32)
        self._slice_s29_mx = mx.array([(1 << 29) % m for m in self._slice_moduli], dtype=mx.int32)
        self._slice_inv_prod_mx = mx.array(slice_inv_prod, dtype=mx.int32)
        self._slice_m_info_mx = mx.array([self._slice_M_prod, self._slice_M_prod // 2], dtype=mx.int64)
        mx.eval(self._slice_mods_mx, self._slice_s29_mx, self._slice_inv_prod_mx, self._slice_m_info_mx)

    @staticmethod
    def _row_col_exponents(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        max_a = np.max(np.abs(A), axis=1)
        zero_a = max_a == 0.0
        _, eA = np.frexp(np.where(zero_a, 1.0, max_a))
        max_b = np.max(np.abs(B), axis=0)
        zero_b = max_b == 0.0
        _, eB = np.frexp(np.where(zero_b, 1.0, max_b))
        return eA, eB, zero_a, zero_b

    @staticmethod
    def _limbs_150b_to_float64(l2: np.ndarray, l1: np.ndarray, l0: np.ndarray) -> np.ndarray:
        """Convert exact signed 3x50-bit limbs (sharing sign) to float64 via Knuth TwoSum."""
        hi, r1 = _two_sum(
            np.ldexp(l2.astype(np.float64), 100),
            np.ldexp(l1.astype(np.float64), 50),
        )
        return hi + (r1 + l0.astype(np.float64))

    def _run_modular_gemms_simd(
        self,
        A_int: np.ndarray,
        B_int: np.ndarray,
        moduli: tuple[int, ...],
    ) -> np.ndarray:
        """Execute (R, M, K) @ (R, K, N) modular GEMMs via batched Apple GPU matmul."""
        R = len(moduli)
        M, K = A_int.shape
        _, N = B_int.shape

        A_res = np.empty((R, M, K), dtype=np.float32)
        B_res = np.empty((R, K, N), dtype=np.float32)
        for r, m in enumerate(moduli):
            ar = A_int % m
            ar = np.where(ar > m // 2, ar - m, ar)
            br = B_int % m
            br = np.where(br > m // 2, br - m, br)
            A_res[r] = ar
            B_res[r] = br

        A_mx = mx.array(A_res)
        B_mx = mx.array(B_res)
        mod_mx = mx.array(moduli, dtype=mx.float32)[:, None, None]

        if K <= self.k_chunk:
            C_mx = mx.matmul(A_mx, B_mx)
            mx.eval(C_mx)
            return np.rint(np.array(C_mx, copy=False)).astype(np.int64)

        # Accumulate K chunks in exact integers and reduce modulo m_r on GPU.
        C_acc = mx.zeros((R, M, N), dtype=mx.int32)
        for k0 in range(0, K, self.k_chunk):
            k1 = min(k0 + self.k_chunk, K)
            partial = mx.matmul(A_mx[:, :, k0:k1], B_mx[:, k0:k1, :])
            C_acc = C_acc + mx.round(partial).astype(mx.int32)
            # Keep modular remainder bounded to prevent int32 wrap on ultra-long K.
            C_acc = mx.remainder(C_acc, mod_mx.astype(mx.int32))
        mx.eval(C_acc)
        return np.array(C_acc, copy=False).astype(np.int64)

    def _run_modular_gemms_metal_mx(
        self,
        A_int: np.ndarray,
        B_int: np.ndarray,
        moduli: tuple[int, ...],
    ) -> mx.array:
        """Execute (R, M, K) @ (R, K, N) via custom Metal int32/int64 shader, returning mx.int32."""
        R = len(moduli)
        M, K = A_int.shape
        _, N = B_int.shape

        A_res = np.empty((R, M, K), dtype=np.int32)
        B_res = np.empty((R, K, N), dtype=np.int32)
        for r, m in enumerate(moduli):
            ar = A_int % m
            ar = np.where(ar > m // 2, ar - m, ar)
            br = B_int % m
            br = np.where(br > m // 2, br - m, br)
            A_res[r] = ar
            B_res[r] = br

        kernel = _get_metal_rns_gemm_kernel()
        grid_x = ((N + 15) // 16) * 16
        grid_y = ((M + 15) // 16) * 16
        return kernel(
            inputs=[
                mx.array(A_res),
                mx.array(B_res),
                mx.array(moduli, dtype=mx.int32),
                mx.array([M, K, N], dtype=mx.uint32),
            ],
            grid=(grid_x, grid_y, R),
            threadgroup=(16, 16, 1),
            output_shapes=[(R, M, N)],
            output_dtypes=[mx.int32],
        )[0]

    def _run_modular_gemms_metal(
        self,
        A_int: np.ndarray,
        B_int: np.ndarray,
        moduli: tuple[int, ...],
    ) -> np.ndarray:
        """Execute (R, M, K) @ (R, K, N) via our custom Metal int32/int64 shader."""
        out = self._run_modular_gemms_metal_mx(A_int, B_int, moduli)
        mx.eval(out)
        return np.array(out, copy=False).astype(np.int64)

    def _reconstruct_garner_150b_np(
        self,
        C_res: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact vectorized CPU mixed-radix Garner CRT into signed 3x50-bit limbs (l2, l1, l0)."""
        moduli = self.moduli
        R = len(moduli)
        v = [np.mod(C_res[0], moduli[0]).astype(np.int64)]
        for i in range(1, R):
            mi = moduli[i]
            ri = np.mod(C_res[i], mi).astype(np.int64)
            s_mod = np.mod(v[i - 1], mi)
            for j in range(i - 2, -1, -1):
                s_mod = (s_mod * moduli[j] + v[j]) % mi
            vi = ((ri - s_mod) * int(self._inv_prod[i])) % mi
            v.append(vi)

        mask50 = np.uint64((1 << 50) - 1)
        shift50 = np.uint64(50)
        l0 = v[-1].astype(np.uint64)
        l1 = np.zeros_like(l0)
        l2 = np.zeros_like(l0)
        for i in range(R - 2, -1, -1):
            mi = np.uint64(moduli[i])
            p0 = l0 * mi + v[i].astype(np.uint64)
            c0 = p0 >> shift50
            l0 = p0 & mask50

            p1 = l1 * mi + c0
            c1 = p1 >> shift50
            l1 = p1 & mask50

            l2 = l2 * mi + c1

        M0, M1, M2 = self._m_limbs
        H0, H1, H2 = self._h_limbs
        is_neg = (l2 > H2) | ((l2 == H2) & ((l1 > H1) | ((l1 == H1) & (l0 > H0))))

        l0_i = l0.astype(np.int64)
        l1_i = l1.astype(np.int64)
        l2_i = l2.astype(np.int64)
        if np.any(is_neg):
            d0 = np.int64(M0) - l0_i
            b0 = (d0 < 0).astype(np.int64)
            d0 = np.where(d0 < 0, d0 + np.int64(1 << 50), d0)

            d1 = np.int64(M1) - l1_i - b0
            b1 = (d1 < 0).astype(np.int64)
            d1 = np.where(d1 < 0, d1 + np.int64(1 << 50), d1)

            d2 = np.int64(M2) - l2_i - b1

            l0_i = np.where(is_neg, -d0, l0_i)
            l1_i = np.where(is_neg, -d1, l1_i)
            l2_i = np.where(is_neg, -d2, l2_i)
        return l2_i, l1_i, l0_i

    def _matmul_ozaki2_gpu_150bit(
        self,
        A_int: np.ndarray,
        B_int: np.ndarray,
        eA: np.ndarray,
        eB: np.ndarray,
        zero_a: np.ndarray,
        zero_b: np.ndarray,
    ) -> np.ndarray:
        """Execute split-32 residue extraction, batched SIMD GEMMs, and 150-bit Garner CRT on GPU."""
        R = len(self.moduli)
        M, K = A_int.shape
        _, N = B_int.shape

        k_split = _get_metal_split32_kernel(R)
        k_rec = _get_metal_reconstruct_garner_150b_kernel(R)

        gx_a = ((M * K + 255) // 256) * 256
        gx_b = ((K * N + 255) // 256) * 256
        gx_c = ((M * N + 255) // 256) * 256

        A_res = k_split(
            inputs=[mx.array(A_int), self._mods_mx, self._s29_mx, mx.array([M * K], dtype=mx.uint32)],
            grid=(gx_a, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(R, M, K)],
            output_dtypes=[mx.float32],
        )[0]
        B_res = k_split(
            inputs=[mx.array(B_int), self._mods_mx, self._s29_mx, mx.array([K * N], dtype=mx.uint32)],
            grid=(gx_b, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(R, K, N)],
            output_dtypes=[mx.float32],
        )[0]

        if K <= self.k_chunk:
            C_res = mx.matmul(A_res, B_res)
        else:
            C_acc = mx.zeros((R, M, N), dtype=mx.int32)
            mod_i32 = self._mods_mx[:, None, None]
            for k0 in range(0, K, self.k_chunk):
                k1 = min(k0 + self.k_chunk, K)
                partial = mx.matmul(A_res[:, :, k0:k1], B_res[:, k0:k1, :])
                C_acc = mx.remainder(C_acc + mx.round(partial).astype(mx.int32), mod_i32)
            C_res = C_acc.astype(mx.float32)

        l2_mx, l1_mx, l0_mx = k_rec(
            inputs=[
                C_res,
                self._mods_mx,
                self._inv_prod_mx,
                self._m_limbs_mx,
                self._h_limbs_mx,
                mx.array([M * N], dtype=mx.uint32),
            ],
            grid=(gx_c, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(M, N), (M, N), (M, N)],
            output_dtypes=[mx.int64, mx.int64, mx.int64],
        )
        mx.eval(l2_mx, l1_mx, l0_mx)

        val = self._limbs_150b_to_float64(
            np.array(l2_mx, copy=False),
            np.array(l1_mx, copy=False),
            np.array(l0_mx, copy=False),
        )
        out = np.ldexp(val, eA[:, None] + eB[None, :] - 2 * self.precision_bits)
        if np.any(zero_a):
            out[zero_a, :] = 0.0
        if np.any(zero_b):
            out[:, zero_b] = 0.0
        return out

    def matmul_ozaki2(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Compute block-exponent fixed-point A @ B via 1-pass Ozaki II + exact 150-bit Garner CRT."""
        A = np.asarray(A, dtype=np.float64)
        B = np.asarray(B, dtype=np.float64)
        if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[0]:
            raise ValueError(f"Incompatible shapes {A.shape} and {B.shape}")

        M, K = A.shape
        _, N = B.shape
        if M == 0 or N == 0 or K == 0:
            return np.zeros((M, N), dtype=np.float64)

        eA, eB, zero_a, zero_b = self._row_col_exponents(A, B)
        P = self.precision_bits
        A_int = np.rint(np.ldexp(A, P - eA[:, None])).astype(np.int64)
        B_int = np.rint(np.ldexp(B, P - eB[None, :])).astype(np.int64)

        if self.backend in ("gpu_120bit", "gpu_150bit"):
            return self._matmul_ozaki2_gpu_150bit(A_int, B_int, eA, eB, zero_a, zero_b)
        if self.backend == "metal_int32":
            C_res = self._run_modular_gemms_metal(A_int, B_int, self.moduli)
        else:
            C_res = self._run_modular_gemms_simd(A_int, B_int, self.moduli)

        l2, l1, l0 = self._reconstruct_garner_150b_np(C_res)
        val = self._limbs_150b_to_float64(l2, l1, l0)
        exp_shift = eA[:, None] + eB[None, :] - 2 * P
        out = np.ldexp(val, exp_shift)
        if np.any(zero_a):
            out[zero_a, :] = 0.0
        if np.any(zero_b):
            out[:, zero_b] = 0.0
        return out

    def _garner_int64(self, C_res: np.ndarray) -> np.ndarray:
        """Exact vectorized Garner CRT reconstruction in native int64 for 11-modulus rings."""
        moduli = self._slice_moduli
        R = len(moduli)
        v = [C_res[0] % moduli[0]]
        for i in range(1, R):
            mi = moduli[i]
            cur = C_res[i] % mi
            for j in range(i):
                cur = ((cur - v[j]) * self._garner_invs[i][j]) % mi
            v.append(cur)

        # Mixed-radix accumulation fits cleanly inside signed int64 (M < 2^60).
        result = v[-1].astype(np.int64)
        M_prod = self._slice_M_prod
        for i in range(R - 2, -1, -1):
            result = result * moduli[i] + v[i]
        half = M_prod // 2
        return np.where(result > half, result - M_prod, result)

    def _garner_int64_gpu(self, C_res_batch: mx.array, M: int, N: int) -> np.ndarray:
        """Run custom Metal signed int64 Garner CRT over (n_pairs, R_s, M, N) -> (n_pairs, M, N)."""
        n_pairs = int(C_res_batch.shape[0])
        R_s = len(self._slice_moduli)
        total = M * N
        k_garner = _get_metal_garner_int64_kernel(R_s)
        gx = ((total + 255) // 256) * 256
        out_mx = k_garner(
            inputs=[
                C_res_batch.astype(mx.float32),
                self._slice_mods_mx,
                self._slice_inv_prod_mx,
                self._slice_m_info_mx,
                mx.array([total, n_pairs], dtype=mx.uint32),
            ],
            grid=(gx, n_pairs, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_pairs, M, N)],
            output_dtypes=[mx.int64],
        )[0]
        mx.eval(out_mx)
        return np.array(out_mx, copy=False)

    def matmul_sliced(
        self,
        A: np.ndarray,
        B: np.ndarray,
        num_slices: int = 4,
        slice_bits: int = 21,
    ) -> np.ndarray:
        """Error-free multi-slice Ozaki splitting + GPU int64 Garner CRT for ill-conditioned inputs.

        Splits A and B into up to ``num_slices`` residual-scaled integer slices of ``slice_bits``
        bits each (restoring multi-exponent IEEE-754 dynamic range), extracts centered residues and
        batches slice-pair GEMMs on GPU over the 11-modulus ring (M ≈ 2^59.21 < 2^62), and
        reconstructs signed int64 slice products via a custom Metal Garner kernel.
        """
        A = np.asarray(A, dtype=np.float64)
        B = np.asarray(B, dtype=np.float64)
        if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[0]:
            raise ValueError(f"Incompatible shapes {A.shape} and {B.shape}")

        M, K = A.shape
        _, N = B.shape
        if M == 0 or N == 0 or K == 0:
            return np.zeros((M, N), dtype=np.float64)

        def _split_matrix(X: np.ndarray, axis: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
            rem = X.copy()
            slices_int: list[np.ndarray] = []
            exps: list[np.ndarray] = []
            for _ in range(num_slices):
                max_x = np.max(np.abs(rem), axis=axis)
                zero_mask = max_x == 0.0
                if np.all(zero_mask):
                    break
                _, exp = np.frexp(np.where(zero_mask, 1.0, max_x))
                shift = slice_bits - (exp[:, None] if axis == 1 else exp[None, :])
                q = np.rint(np.ldexp(rem, shift)).astype(np.int64)
                if axis == 1:
                    q[zero_mask, :] = 0
                else:
                    q[:, zero_mask] = 0
                if not np.any(q):
                    break
                rem = rem - np.ldexp(q.astype(np.float64), -shift)
                slices_int.append(q)
                exps.append(exp)
            return slices_int, exps

        A_slices, A_exps = _split_matrix(A, axis=1)
        B_slices, B_exps = _split_matrix(B, axis=0)
        if not A_slices or not B_slices:
            return np.zeros((M, N), dtype=np.float64)

        out_hi = np.zeros((M, N), dtype=np.float64)
        out_lo = np.zeros((M, N), dtype=np.float64)

        def _accum_term(c_int: np.ndarray, e_a: np.ndarray, e_b: np.ndarray) -> None:
            nonlocal out_hi, out_lo
            shift = e_a[:, None] + e_b[None, :] - 2 * slice_bits
            term = np.ldexp(c_int.astype(np.float64), shift)
            s_hi, err = _two_sum(out_hi, term)
            out_hi = s_hi
            out_lo = out_lo + err

        R_s = len(self._slice_moduli)
        if self.backend == "metal_int32":
            for s, a_sl in enumerate(A_slices):
                for t, b_sl in enumerate(B_slices):
                    c_res_mx = self._run_modular_gemms_metal_mx(a_sl, b_sl, self._slice_moduli)
                    c_int = self._garner_int64_gpu(c_res_mx[None, ...], M, N)[0]
                    _accum_term(c_int, A_exps[s], B_exps[t])
            return out_hi + out_lo

        # GPU residue extraction (k_split) + batched GPU matmuls + GPU Garner int64
        k_split = _get_metal_split32_kernel(R_s)
        gx_a = ((M * K + 255) // 256) * 256
        gx_b = ((K * N + 255) // 256) * 256
        sz_a = mx.array([M * K], dtype=mx.uint32)
        sz_b = mx.array([K * N], dtype=mx.uint32)

        A_res_list = [
            k_split(
                inputs=[mx.array(a_sl), self._slice_mods_mx, self._slice_s29_mx, sz_a],
                grid=(gx_a, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(R_s, M, K)],
                output_dtypes=[mx.float32],
            )[0]
            for a_sl in A_slices
        ]
        B_res_list = [
            k_split(
                inputs=[mx.array(b_sl), self._slice_mods_mx, self._slice_s29_mx, sz_b],
                grid=(gx_b, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(R_s, K, N)],
                output_dtypes=[mx.float32],
            )[0]
            for b_sl in B_slices
        ]
        A_stack = mx.stack(A_res_list, axis=0)  # (S_a, R_s, M, K)
        B_stack = mx.stack(B_res_list, axis=0)  # (S_b, R_s, K, N)
        S_a = len(A_slices)
        S_b = len(B_slices)

        # Keep batched C buffer <= 256 MB; chunk over A-slices if huge.
        max_bytes = 256 * 1024 * 1024
        bytes_per_pair = R_s * M * N * 4
        max_pairs = max(1, max_bytes // max(bytes_per_pair, 1))
        s_chunk = max(1, min(S_a, max_pairs // max(S_b, 1)))

        mod_i32 = self._slice_mods_mx[None, :, None, None]
        for s0 in range(0, S_a, s_chunk):
            s1 = min(s0 + s_chunk, S_a)
            t_chunk = max(1, min(S_b, max_pairs // max(s1 - s0, 1)))
            for t0 in range(0, S_b, t_chunk):
                t1 = min(t0 + t_chunk, S_b)
                n_s = s1 - s0
                n_t = t1 - t0
                n_pairs = n_s * n_t
                a_blk = A_stack[s0:s1, None, :, :, :]  # (n_s, 1, R_s, M, K)
                b_blk = B_stack[None, t0:t1, :, :, :]  # (1, n_t, R_s, K, N)
                if K <= self.k_chunk:
                    c_blk = mx.matmul(a_blk, b_blk).reshape(n_pairs, R_s, M, N)
                else:
                    c_acc = mx.zeros((n_s, n_t, R_s, M, N), dtype=mx.int32)
                    for k0 in range(0, K, self.k_chunk):
                        k1 = min(k0 + self.k_chunk, K)
                        partial = mx.matmul(a_blk[..., k0:k1], b_blk[..., k0:k1, :])
                        c_acc = mx.remainder(c_acc + mx.round(partial).astype(mx.int32), mod_i32[None, ...])
                    c_blk = c_acc.astype(mx.float32).reshape(n_pairs, R_s, M, N)

                c_ints = self._garner_int64_gpu(c_blk, M, N).reshape(n_s, n_t, M, N)
                for ds in range(n_s):
                    for dt in range(n_t):
                        _accum_term(c_ints[ds, dt], A_exps[s0 + ds], B_exps[t0 + dt])

        return out_hi + out_lo

    def matmul(
        self,
        A: np.ndarray,
        B: np.ndarray,
        scheme: Literal["ozaki2", "ozaki_crt_sliced"] = "ozaki2",
        **kwargs,
    ) -> np.ndarray:
        """Dispatch exact FP64 matrix multiplication via CRT on the Metal GPU."""
        if scheme == "ozaki_crt_sliced":
            return self.matmul_sliced(A, B, **kwargs)
        return self.matmul_ozaki2(A, B)
