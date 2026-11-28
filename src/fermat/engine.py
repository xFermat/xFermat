"""FermatEngine: Unified dispatch engine across all four pure-math GPU optimization pillars."""

from __future__ import annotations

import time
from typing import Callable, Literal, Optional, Union

import mlx.core as mx
import numpy as np

from fermat.bilinear import (
    alphaevolve_4x4_complex_matmul,
    bilinear_tensor_matmul,
    gauss_complex_matmul,
    winograd_strassen_matmul,
)
from fermat.io_algebra import WinogradConv2d, flash_tiled_attention
from fermat.rns_ozaki import CRTModularGEMM
from fermat.structured import HadamardQuantLinear, MonarchLinear, fast_walsh_hadamard

MatmulMode = Literal[
    "auto",
    "crt_fp64",
    "crt_sliced_fp64",
    "strassen",
    "alphaevolve_complex",
    "alphatensor",
    "native",
]


def _bench_op(fn: Callable[[], object], warmup: int = 2, iters: int = 5) -> float:
    """Measure median runtime (seconds) of a synchronized MLX GPU or NumPy op."""
    for _ in range(warmup):
        out = fn()
        if isinstance(out, tuple):
            mx.eval(*out)
        elif isinstance(out, mx.array):
            mx.eval(out)
    mx.synchronize()
    times: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        if isinstance(out, tuple):
            mx.eval(*out)
        elif isinstance(out, mx.array):
            mx.eval(out)
        mx.synchronize()
        times.append(time.perf_counter() - t0)
    times.sort()
    return times[len(times) // 2]


class FermatEngine:
    """Unified GPU pure-math compute engine running natively on Apple Metal via MLX."""

    def __init__(
        self,
        strassen_cutoff: Optional[int] = None,
        complex_cutoff: Optional[int] = None,
        crt_backend: Literal["gpu_120bit", "batched_simd", "metal_int32"] = "gpu_120bit",
        autotune: bool = True,
    ) -> None:
        self.strassen_cutoff = strassen_cutoff
        self.complex_cutoff = complex_cutoff
        self.autotune = autotune
        self.crt = CRTModularGEMM(backend=crt_backend)
        self._real_autotune_cache: dict[tuple[int, int, int, str], str] = {}
        self._complex_autotune_cache: dict[tuple[int, int, int, str, bool], str] = {}
        self._fp64_autotune_cache: dict[tuple[int, int, int], str] = {}

    def _complex_matmul_auto(
        self,
        A: Union[mx.array, np.ndarray, tuple[mx.array, mx.array]],
        B: Union[mx.array, np.ndarray, tuple[mx.array, mx.array]],
        is_complex_tuple: bool,
    ):
        if is_complex_tuple:
            a_re_in, a_im_in = A  # type: ignore[misc]
            b_re_in, b_im_in = B  # type: ignore[misc]
            a_re = a_re_in if isinstance(a_re_in, mx.array) else mx.array(a_re_in)
            a_im = a_im_in if isinstance(a_im_in, mx.array) else mx.array(a_im_in)
            b_re = b_re_in if isinstance(b_re_in, mx.array) else mx.array(b_re_in)
            b_im = b_im_in if isinstance(b_im_in, mx.array) else mx.array(b_im_in)
            out_dtype = mx.result_type(a_re, b_re)
            shape_a, shape_b, dtype_tag = a_re.shape, b_re.shape, str(a_re.dtype)
        else:
            if isinstance(A, np.ndarray):
                Ac = mx.array(np.asarray(A, dtype=np.complex64))
            else:
                Ac = A if A.dtype == mx.complex64 else A.astype(mx.complex64)  # type: ignore[union-attr]
            if isinstance(B, np.ndarray):
                Bc = mx.array(np.asarray(B, dtype=np.complex64))
            else:
                Bc = B if B.dtype == mx.complex64 else B.astype(mx.complex64)  # type: ignore[union-attr]
            out_dtype = mx.float32
            shape_a, shape_b, dtype_tag = Ac.shape, Bc.shape, str(Ac.dtype)

        if self.complex_cutoff is not None:
            if not is_complex_tuple:
                a_re, a_im = mx.real(Ac), mx.imag(Ac)
                b_re, b_im = mx.real(Bc), mx.imag(Bc)
            c_re, c_im = alphaevolve_4x4_complex_matmul(a_re, a_im, b_re, b_im, cutoff=self.complex_cutoff)
            return (c_re, c_im) if is_complex_tuple else (c_re + 1j * c_im)

        if len(shape_a) != 2 or len(shape_b) != 2:
            if is_complex_tuple:
                return gauss_complex_matmul(a_re, a_im, b_re, b_im)
            return mx.matmul(Ac, Bc)

        M, K = shape_a
        N = shape_b[1]
        key = (M, K, N, dtype_tag, is_complex_tuple)

        def _run_native():
            if is_complex_tuple:
                C = mx.matmul(a_re + 1j * a_im, b_re + 1j * b_im)
                return mx.real(C).astype(out_dtype), mx.imag(C).astype(out_dtype)
            return mx.matmul(Ac, Bc)

        def _run_gauss():
            if is_complex_tuple:
                return gauss_complex_matmul(a_re, a_im, b_re, b_im)
            c_re, c_im = gauss_complex_matmul(mx.real(Ac), mx.imag(Ac), mx.real(Bc), mx.imag(Bc))
            return c_re + 1j * c_im

        ae_cutoff = max(256, min(M, K, N) // 4)

        def _run_alphaevolve():
            if is_complex_tuple:
                return alphaevolve_4x4_complex_matmul(a_re, a_im, b_re, b_im, cutoff=ae_cutoff)
            c_re, c_im = alphaevolve_4x4_complex_matmul(
                mx.real(Ac), mx.imag(Ac), mx.real(Bc), mx.imag(Bc), cutoff=ae_cutoff
            )
            return c_re + 1j * c_im

        if not self.autotune:
            return _run_gauss() if is_complex_tuple else _run_native()

        winner = self._complex_autotune_cache.get(key)
        if winner is None:
            if is_complex_tuple:
                mx.eval(a_re, a_im, b_re, b_im)
            else:
                mx.eval(Ac, Bc)
            timings: dict[str, float] = {
                "native": _bench_op(_run_native),
                "gauss": _bench_op(_run_gauss),
            }
            if min(M, K, N) >= 512:
                timings["alphaevolve"] = _bench_op(_run_alphaevolve)
            if is_complex_tuple:
                winner = "gauss" if timings["gauss"] <= timings["native"] else "native"
                if "alphaevolve" in timings and timings["alphaevolve"] < 0.90 * min(timings["native"], timings["gauss"]):
                    winner = "alphaevolve"
            else:
                winner = "gauss" if timings["gauss"] < 0.90 * timings["native"] else "native"
                best_so_far = min(timings["native"], timings["gauss"])
                if "alphaevolve" in timings and timings["alphaevolve"] < 0.90 * best_so_far:
                    winner = "alphaevolve"
            self._complex_autotune_cache[key] = winner

        if winner == "native":
            return _run_native()
        if winner == "gauss":
            return _run_gauss()
        return _run_alphaevolve()

    def matmul(
        self,
        A: Union[mx.array, np.ndarray, tuple[mx.array, mx.array]],
        B: Union[mx.array, np.ndarray, tuple[mx.array, mx.array]],
        mode: MatmulMode = "auto",
        tensor_key: str = "ae_333_r23",
        tensor_source: str = "alphaevolve",
    ):
        """Multiply matrices using the optimal algebraic/modular GPU algorithm.

        - ``crt_fp64`` / ``crt_sliced_fp64``:
          Exact IEEE-754 FP64 emulation on Apple Silicon GPU via Ozaki Scheme II CRT.
        - ``alphaevolve_complex``:
          DeepMind AlphaEvolve rank-48 <4,4,4> + Gauss 3-real-multiply complex GEMM.
        - ``strassen``:
          Winograd-Strassen 7-multiply / 15-addition fused recursive GPU GEMM.
        - ``alphatensor``:
          Generic AlphaEvolve / AlphaTensor <n,m,p;R> bilinear contraction.
        - ``auto``:
          Honors explicit ``strassen_cutoff`` / ``complex_cutoff`` when given; routes NumPy
          ``float64`` arrays via fast CPU BLAS unless ``crt_fp64`` wins autotuning by >=10%
          on large shapes; uses native ``mx.matmul`` for real arrays (requiring >=10% speedup
          before choosing Strassen when ``min(M, K, N) >= 2048``) and median autotuning with
          a 10% safety margin across native / Gauss / AlphaEvolve for complex arrays.
        """
        if mode == "crt_fp64":
            return self.crt.matmul(np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64), scheme="ozaki2")
        if mode == "crt_sliced_fp64":
            return self.crt.matmul(np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64), scheme="ozaki_crt_sliced")

        # Handle explicit (real, imag) tuples or complex arrays
        is_complex_tuple = isinstance(A, tuple) and isinstance(B, tuple)
        is_complex_arr = (
            (isinstance(A, np.ndarray) and np.iscomplexobj(A))
            or (isinstance(B, np.ndarray) and np.iscomplexobj(B))
            or (isinstance(A, mx.array) and A.dtype == mx.complex64)
            or (isinstance(B, mx.array) and B.dtype == mx.complex64)
        )
        if mode == "alphaevolve_complex":
            if is_complex_tuple:
                a_re, a_im = A  # type: ignore[misc]
                b_re, b_im = B  # type: ignore[misc]
            elif isinstance(A, np.ndarray) or isinstance(B, np.ndarray):
                An = np.asarray(A, dtype=np.complex64)
                Bn = np.asarray(B, dtype=np.complex64)
                a_re, a_im = mx.array(An.real), mx.array(An.imag)
                b_re, b_im = mx.array(Bn.real), mx.array(Bn.imag)
            else:
                a_re, a_im = mx.real(A), mx.imag(A)  # type: ignore[arg-type]
                b_re, b_im = mx.real(B), mx.imag(B)  # type: ignore[arg-type]
            cutoff = 256 if self.complex_cutoff is None else self.complex_cutoff
            c_re, c_im = alphaevolve_4x4_complex_matmul(a_re, a_im, b_re, b_im, cutoff=cutoff)
            return (c_re, c_im) if is_complex_tuple else (c_re + 1j * c_im)

        if mode == "auto" and (is_complex_tuple or is_complex_arr):
            return self._complex_matmul_auto(A, B, is_complex_tuple=is_complex_tuple)

        if mode == "auto" and (
            (isinstance(A, np.ndarray) and A.dtype == np.float64)
            or (isinstance(B, np.ndarray) and B.dtype == np.float64)
        ):
            A64 = np.asarray(A, dtype=np.float64)
            B64 = np.asarray(B, dtype=np.float64)
            if self.autotune and A64.ndim == 2 and B64.ndim == 2 and min(A64.shape[0], A64.shape[1], B64.shape[1]) >= 512:
                fk = (int(A64.shape[0]), int(A64.shape[1]), int(B64.shape[1]))
                fw = self._fp64_autotune_cache.get(fk)
                if fw is None:
                    t_cpu = _bench_op(lambda: np.matmul(A64, B64))
                    t_crt = _bench_op(lambda: self.crt.matmul(A64, B64, scheme="ozaki2"))
                    fw = "crt" if t_crt < 0.90 * t_cpu else "cpu_blas"
                    self._fp64_autotune_cache[fk] = fw
                if fw == "crt":
                    return self.crt.matmul(A64, B64, scheme="ozaki2")
            return np.matmul(A64, B64)

        Amx = A if isinstance(A, mx.array) else mx.array(A)
        Bmx = B if isinstance(B, mx.array) else mx.array(B)

        if mode == "strassen":
            cutoff = 512 if self.strassen_cutoff is None else self.strassen_cutoff
            return winograd_strassen_matmul(Amx, Bmx, cutoff=cutoff)
        if mode == "alphatensor":
            return bilinear_tensor_matmul(Amx, Bmx, tensor_key=tensor_key, source=tensor_source)
        if mode == "native":
            return mx.matmul(Amx, Bmx)
        if mode == "auto":
            if self.strassen_cutoff is not None:
                if Amx.ndim == 2 and Bmx.ndim == 2 and min(Amx.shape[0], Amx.shape[1], Bmx.shape[1]) > self.strassen_cutoff:
                    return winograd_strassen_matmul(Amx, Bmx, cutoff=self.strassen_cutoff)
                return mx.matmul(Amx, Bmx)

            if self.autotune and Amx.ndim == 2 and Bmx.ndim == 2:
                M, K = Amx.shape
                N = Bmx.shape[1]
                if min(M, K, N) >= 2048:
                    key = (M, K, N, str(Amx.dtype))
                    strassen_leaf = max(512, min(M, K, N) // 2)
                    winner = self._real_autotune_cache.get(key)
                    if winner is None:
                        mx.eval(Amx, Bmx)
                        t_nat = _bench_op(lambda: mx.matmul(Amx, Bmx))
                        t_str = _bench_op(lambda: winograd_strassen_matmul(Amx, Bmx, cutoff=strassen_leaf))
                        winner = "strassen" if t_str < 0.90 * t_nat else "native"
                        self._real_autotune_cache[key] = winner
                    if winner == "strassen":
                        return winograd_strassen_matmul(Amx, Bmx, cutoff=strassen_leaf)
            return mx.matmul(Amx, Bmx)
        raise ValueError(f"Unsupported mode: {mode}")

    @staticmethod
    def fwht(x: mx.array, normalize: bool = True) -> mx.array:
        return fast_walsh_hadamard(x, normalize=normalize)

    @staticmethod
    def attention(
        Q: mx.array,
        K: mx.array,
        V: mx.array,
        causal: bool = False,
        scale: Optional[float] = None,
        backend: Literal["metal", "sdpa", "auto"] = "auto",
    ) -> mx.array:
        return flash_tiled_attention(Q, K, V, causal=causal, scale=scale, backend=backend)

    @staticmethod
    def make_monarch(in_features: int, out_features: int, bias: bool = True) -> MonarchLinear:
        return MonarchLinear(in_features, out_features, bias=bias)

    @staticmethod
    def quantize_hadamard(weight: mx.array, bias: Optional[mx.array] = None, bits: int = 4, group_size: int = 64) -> HadamardQuantLinear:
        return HadamardQuantLinear.from_linear(weight, bias=bias, bits=bits, group_size=group_size)

    @staticmethod
    def make_winograd_conv2d(in_channels: int, out_channels: int, padding: int = 1, bias: bool = True) -> WinogradConv2d:
        return WinogradConv2d(in_channels, out_channels, padding=padding, bias=bias)
