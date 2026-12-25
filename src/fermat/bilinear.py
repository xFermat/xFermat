"""Pillar 2: Sub-Cubic Bilinear Tensor Decompositions on Metal GPU.

Implements:
- Novikov et al. (2025), AlphaEvolve rank-48 <4,4,4> complex matrix multiplication
  breaking Strassen's 56-year two-level bound of 49 (arXiv:2506.13131).
- Fawzi et al. (2022), AlphaTensor & Kauers-Moosbauer (2023) Flip Graph bilinear
  decompositions loaded from verified official tensor artifacts (arXiv:2212.01175).
- Winograd's 7-multiply / 15-addition Strassen variant with fused pre/post-additions
  and single-launch batched leaf GEMMs (cf. Huang et al. 2020; Jangda 2025 SubCuber).
"""

from __future__ import annotations

import pathlib
from functools import lru_cache

import mlx.core as mx
import numpy as np

def _default_tensor_dir() -> pathlib.Path:
    """Resolve bundled package tensors first, falling back to repo artifacts/tensors."""
    pkg_dir = pathlib.Path(__file__).resolve().parent / "_tensors"
    if (pkg_dir / "alphaevolve_tensors.npz").exists():
        return pkg_dir
    return pathlib.Path(__file__).resolve().parents[2] / "artifacts" / "tensors"


DEFAULT_TENSOR_DIR = _default_tensor_dir()


@lru_cache(maxsize=4)
def load_alphaevolve_tensors(tensor_dir: pathlib.Path = DEFAULT_TENSOR_DIR) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int]]:
    """Load verified AlphaEvolve bilinear tensor decompositions from disk."""
    path = tensor_dir / "alphaevolve_tensors.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing AlphaEvolve tensors at {path}; run scripts/download_literature_and_tensors.py")
    data = np.load(path)
    out = {}
    specs = {
        "ae_245_r32": (2, 4, 5),
        "ae_333_r23": (3, 3, 3),
        "ae_444_r48": (4, 4, 4),
        "ae_445_r61": (4, 4, 5),
        "ae_555_r93": (5, 5, 5),
    }
    for key, (n, m, p) in specs.items():
        out[key] = (data[f"{key}_u"], data[f"{key}_v"], data[f"{key}_w"], n, m, p)
    return out


@lru_cache(maxsize=2)
def load_alphatensor_factorizations(tensor_dir: pathlib.Path = DEFAULT_TENSOR_DIR) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load official AlphaTensor real bilinear decompositions."""
    path = tensor_dir / "factorizations_r.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing AlphaTensor factorizations at {path}")
    data = np.load(path, allow_pickle=True)
    return {k: tuple(data[k]) for k in data.files}


@mx.compile
def _winograd_pre_add(A: mx.array, B: mx.array) -> tuple[mx.array, mx.array]:
    """Fused Winograd-Strassen pre-additions (8 matrix ops -> batched (7, ...) operands)."""
    m2 = A.shape[0] // 2
    k2 = A.shape[1] // 2
    n2 = B.shape[1] // 2

    A11, A12 = A[:m2, :k2], A[:m2, k2:]
    A21, A22 = A[m2:, :k2], A[m2:, k2:]
    B11, B12 = B[:k2, :n2], B[:k2, n2:]
    B21, B22 = B[k2:, :n2], B[k2:, n2:]

    S1 = A21 + A22
    S2 = S1 - A11
    S3 = A11 - A21
    S4 = A12 - S2

    T1 = B12 - B11
    T2 = B22 - T1
    T3 = B22 - B12
    T4 = T2 - B21

    left = mx.stack([A11, A12, S4, A22, S1, S2, S3], axis=0)
    right = mx.stack([B11, B21, B22, T4, T1, T2, T3], axis=0)
    return left, right


@mx.compile
def _winograd_post_add(P: mx.array) -> mx.array:
    """Fused Winograd-Strassen post-additions (7 additions from 7 block products)."""
    M1, M2, M3, M4, M5, M6, M7 = P[0], P[1], P[2], P[3], P[4], P[5], P[6]
    U1 = M1 + M2
    U2 = M1 + M6
    U3 = U2 + M7
    U4 = U2 + M5
    U5 = U4 + M3
    U6 = U3 - M4
    U7 = U3 + M5
    top = mx.concatenate([U1, U5], axis=1)
    bot = mx.concatenate([U6, U7], axis=1)
    return mx.concatenate([top, bot], axis=0)


def winograd_strassen_matmul(A: mx.array, B: mx.array, cutoff: int = 512) -> mx.array:
    """Sub-cubic O(N^2.807) Winograd-Strassen GPU matmul with fused pre/post-additions.

    Automatically pads non-even dimensions and bottoms out to a single batched 7-way
    ``mx.matmul`` when child tiles fit inside ``cutoff``.
    """
    M, K = A.shape
    K2, N = B.shape
    if K != K2:
        raise ValueError(f"Incompatible shapes {A.shape} and {B.shape}")

    if min(M, K, N) <= cutoff:
        return mx.matmul(A, B)

    pad_m = M % 2
    pad_k = K % 2
    pad_n = N % 2
    Ap = mx.pad(A, [(0, pad_m), (0, pad_k)]) if (pad_m or pad_k) else A
    Bp = mx.pad(B, [(0, pad_k), (0, pad_n)]) if (pad_k or pad_n) else B

    left, right = _winograd_pre_add(Ap, Bp)
    child_min = min(left.shape[1], left.shape[2], right.shape[2])
    if child_min <= cutoff:
        products = mx.matmul(left, right)
    else:
        products = mx.stack(
            [winograd_strassen_matmul(left[i], right[i], cutoff=cutoff) for i in range(7)],
            axis=0,
        )
    out = _winograd_post_add(products)
    if pad_m or pad_n:
        out = out[:M, :N]
    return out


def gauss_complex_matmul(
    A_re: mx.array,
    A_im: mx.array,
    B_re: mx.array,
    B_im: mx.array,
) -> tuple[mx.array, mx.array]:
    """Gauss 3-real-multiplication complex matmul (25% fewer GEMMs than naive 4M).

    Computes (A_re + i A_im) @ (B_re + i B_im) using 3 batched real GEMMs:
      P1 = A_re @ B_re
      P2 = A_im @ B_im
      P3 = (A_re + A_im) @ (B_re + B_im)
      Re = P1 - P2, Im = P3 - P1 - P2
    Supports both 2D (M, K) and batched 3D (R, M, K) inputs.
    """
    stack_axis = -3 if A_re.ndim >= 2 else 0
    left = mx.concatenate([A_re[..., None, :, :], A_im[..., None, :, :], (A_re + A_im)[..., None, :, :]], axis=stack_axis)
    right = mx.concatenate([B_re[..., None, :, :], B_im[..., None, :, :], (B_re + B_im)[..., None, :, :]], axis=stack_axis)
    # Flatten leading batch dims so a single mx.matmul executes all 3M GEMMs at once.
    lead_shape = left.shape[:-3]
    L2 = left.reshape((-1, left.shape[-2], left.shape[-1]))
    R2 = right.reshape((-1, right.shape[-2], right.shape[-1]))
    P = mx.matmul(L2, R2).reshape((*lead_shape, 3, left.shape[-2], right.shape[-1]))
    p1 = P[..., 0, :, :]
    p2 = P[..., 1, :, :]
    p3 = P[..., 2, :, :]
    return p1 - p2, p3 - p1 - p2


def alphaevolve_4x4_complex_matmul(
    A_re: mx.array,
    A_im: mx.array,
    B_re: mx.array,
    B_im: mx.array,
    cutoff: int = 256,
) -> tuple[mx.array, mx.array]:
    """Sub-cubic <4,4,4> rank-48 complex matmul from DeepMind AlphaEvolve (2025).

    Multiplies 4x4 block-partitioned complex matrices in 48 complex block products
    (instead of 64 naive or 49 two-level Strassen), and accelerates each block product
    via Gauss's 3-real-multiply identity (144 real GEMMs vs 256 naive = 43.75% FLOP cut).
    """
    M, K = A_re.shape
    K2, N = B_re.shape
    if K != K2:
        raise ValueError(f"Incompatible shapes {A_re.shape} and {B_re.shape}")

    if min(M, K, N) <= cutoff:
        return gauss_complex_matmul(A_re, A_im, B_re, B_im)

    pad_m = (-M) % 4
    pad_k = (-K) % 4
    pad_n = (-N) % 4
    if pad_m or pad_k:
        A_re = mx.pad(A_re, [(0, pad_m), (0, pad_k)])
        A_im = mx.pad(A_im, [(0, pad_m), (0, pad_k)])
    if pad_k or pad_n:
        B_re = mx.pad(B_re, [(0, pad_k), (0, pad_n)])
        B_im = mx.pad(B_im, [(0, pad_k), (0, pad_n)])

    Mp, Kp = A_re.shape
    Np = B_re.shape[1]
    bm, bk, bn = Mp // 4, Kp // 4, Np // 4

    u, v, w, _, _, _ = load_alphaevolve_tensors()["ae_444_r48"]
    # w maps products -> C^T (k*4 + i); transpose block indices (k, i) -> (i, k) once here.
    w_t = w.reshape(4, 4, 48).transpose(1, 0, 2).reshape(16, 48)

    dtype = A_re.dtype
    U_re, U_im = mx.array(u.real, dtype=dtype), mx.array(u.imag, dtype=dtype)
    V_re, V_im = mx.array(v.real, dtype=dtype), mx.array(v.imag, dtype=dtype)
    W_re, W_im = mx.array(w_t.real, dtype=dtype), mx.array(w_t.imag, dtype=dtype)

    # Reshape into 16 tiles: (4, bm, 4, bk) -> (16, bm * bk)
    A_t_re = A_re.reshape(4, bm, 4, bk).transpose(0, 2, 1, 3).reshape(16, bm * bk)
    A_t_im = A_im.reshape(4, bm, 4, bk).transpose(0, 2, 1, 3).reshape(16, bm * bk)
    B_t_re = B_re.reshape(4, bk, 4, bn).transpose(0, 2, 1, 3).reshape(16, bk * bn)
    B_t_im = B_im.reshape(4, bk, 4, bn).transpose(0, 2, 1, 3).reshape(16, bk * bn)

    # Linear combinations for all 48 rank-1 factors: (48, bm, bk) and (48, bk, bn)
    L_re = (mx.matmul(U_re.T, A_t_re) - mx.matmul(U_im.T, A_t_im)).reshape(48, bm, bk)
    L_im = (mx.matmul(U_re.T, A_t_im) + mx.matmul(U_im.T, A_t_re)).reshape(48, bm, bk)
    R_re = (mx.matmul(V_re.T, B_t_re) - mx.matmul(V_im.T, B_t_im)).reshape(48, bk, bn)
    R_im = (mx.matmul(V_re.T, B_t_im) + mx.matmul(V_im.T, B_t_re)).reshape(48, bk, bn)

    if min(bm, bk, bn) <= cutoff:
        P_re, P_im = gauss_complex_matmul(L_re, L_im, R_re, R_im)
    else:
        re_list, im_list = [], []
        for idx in range(48):
            pr, pi = alphaevolve_4x4_complex_matmul(L_re[idx], L_im[idx], R_re[idx], R_im[idx], cutoff=cutoff)
            re_list.append(pr)
            im_list.append(pi)
        P_re = mx.stack(re_list, axis=0)
        P_im = mx.stack(im_list, axis=0)

    P_re_flat = P_re.reshape(48, bm * bn)
    P_im_flat = P_im.reshape(48, bm * bn)
    C_t_re = mx.matmul(W_re, P_re_flat) - mx.matmul(W_im, P_im_flat)
    C_t_im = mx.matmul(W_re, P_im_flat) + mx.matmul(W_im, P_re_flat)

    C_re = C_t_re.reshape(4, 4, bm, bn).transpose(0, 2, 1, 3).reshape(Mp, Np)[:M, :N]
    C_im = C_t_im.reshape(4, 4, bm, bn).transpose(0, 2, 1, 3).reshape(Mp, Np)[:M, :N]
    return C_re, C_im


def bilinear_tensor_matmul(
    A: mx.array,
    B: mx.array,
    tensor_key: str = "ae_333_r23",
    source: str = "alphaevolve",
) -> mx.array:
    """Multiply two real matrices using any downloaded AlphaEvolve or AlphaTensor <n,m,p;R> scheme."""
    if source == "alphaevolve":
        u, v, w, n, m, p = load_alphaevolve_tensors()[tensor_key]
    elif source == "alphatensor":
        parts = [int(x) for x in tensor_key.split(",")]
        n, m, p = parts[0], parts[1], parts[2]
        u, v, w = load_alphatensor_factorizations()[tensor_key]
    else:
        raise ValueError(f"Unknown tensor source: {source}")

    if np.iscomplexobj(u) or np.iscomplexobj(v) or np.iscomplexobj(w):
        raise ValueError(f"Tensor {tensor_key} is complex; call alphaevolve_4x4_complex_matmul instead")

    M, K = A.shape
    K2, N = B.shape
    if K != K2:
        raise ValueError(f"Incompatible shapes {A.shape} and {B.shape}")

    pad_m = (-M) % n
    pad_k = (-K) % m
    pad_n = (-N) % p
    Ap = mx.pad(A, [(0, pad_m), (0, pad_k)]) if (pad_m or pad_k) else A
    Bp = mx.pad(B, [(0, pad_k), (0, pad_n)]) if (pad_k or pad_n) else B

    Mp, Kp = Ap.shape
    Np = Bp.shape[1]
    bm, bk, bn = Mp // n, Kp // m, Np // p
    rank = u.shape[1]

    w_t = w.reshape(p, n, rank).transpose(1, 0, 2).reshape(n * p, rank)
    U = mx.array(u, dtype=A.dtype)
    V = mx.array(v, dtype=B.dtype)
    W = mx.array(w_t, dtype=A.dtype)

    A_tiles = Ap.reshape(n, bm, m, bk).transpose(0, 2, 1, 3).reshape(n * m, bm * bk)
    B_tiles = Bp.reshape(m, bk, p, bn).transpose(0, 2, 1, 3).reshape(m * p, bk * bn)

    L = mx.matmul(U.T, A_tiles).reshape(rank, bm, bk)
    R = mx.matmul(V.T, B_tiles).reshape(rank, bk, bn)
    P = mx.matmul(L, R).reshape(rank, bm * bn)
    C_tiles = mx.matmul(W, P).reshape(n, p, bm, bn).transpose(0, 2, 1, 3).reshape(Mp, Np)
    return C_tiles[:M, :N]
