"""FermatEngine: Unified dispatch engine across all four pure-math GPU optimization pillars."""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import tempfile
import time
from typing import Any, Callable, Literal, Optional, Union
import warnings
import weakref

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_unflatten
import numpy as np

from fermat.bilinear import (
    alphaevolve_4x4_complex_matmul,
    bilinear_tensor_matmul,
    gauss_complex_matmul,
    winograd_strassen_matmul,
)
from fermat.io_algebra import WinogradConv2d, flash_tiled_attention
from fermat.rns_ozaki import CRTModularGEMM
from fermat.structured import (
    FermatRegisterQuantLinear,
    HadamardQuantLinear,
    MonarchLinear,
    fast_walsh_hadamard,
    register_quantized_matmul,
)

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


_AUTOTUNE_SCHEMA_VERSION = 1
_DEFAULT_AUTOTUNE_CACHE_PATH = Path.home() / ".fermat" / "autotune_cache.json"

_DTYPE_TO_NAME: dict[Any, str] = {
    mx.float16: "float16",
    mx.bfloat16: "bfloat16",
    mx.float32: "float32",
}
_NAME_TO_DTYPE: dict[str, Any] = {
    "float16": mx.float16,
    "mlx.core.float16": mx.float16,
    "bfloat16": mx.bfloat16,
    "mlx.core.bfloat16": mx.bfloat16,
    "float32": mx.float32,
    "mlx.core.float32": mx.float32,
}


def _resolve_autotune_cache_path(cache_path: Optional[Union[str, Path]]) -> Optional[Path]:
    """Resolve persistent autotuner cache path with FERMAT_AUTOTUNE_CACHE and FERMAT_TESTING isolation."""
    if cache_path is not None:
        raw = str(cache_path).strip()
        return Path(raw).expanduser() if raw else None
    env_path = os.environ.get("FERMAT_AUTOTUNE_CACHE", "").strip()
    if env_path:
        return Path(env_path).expanduser()
    testing_flag = os.environ.get("FERMAT_TESTING", "").strip().lower()
    if testing_flag in ("1", "true", "yes", "on"):
        return None
    return Path.home() / ".fermat" / "autotune_cache.json"


def _autotune_env_identity() -> dict[str, str]:
    """Return chip/MLX/xFermat environment identity used to namespace persisted autotune entries."""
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
    try:
        import fermat as _fermat_pkg

        fermat_ver = str(getattr(_fermat_pkg, "__version__", "1.0.0"))
    except Exception:
        fermat_ver = "1.0.0"
    mlx_ver = str(getattr(mx, "__version__", "unknown"))
    return {
        "chip_name": chip,
        "mlx_version": mlx_ver,
        "fermat_version": fermat_ver,
    }


def _format_env_key(ident: dict[str, str]) -> str:
    return f"{ident['chip_name']}|{ident['mlx_version']}|{ident['fermat_version']}"


def _serialize_real_key(key: tuple[int, int, int, str]) -> str:
    m, k, n, dt = key
    return f"{int(m)}|{int(k)}|{int(n)}|{str(dt)}"


def _deserialize_real_key(raw: str) -> Optional[tuple[int, int, int, str]]:
    parts = raw.split("|", 3)
    if len(parts) != 4:
        return None
    try:
        return (int(parts[0]), int(parts[1]), int(parts[2]), parts[3])
    except ValueError:
        return None


def _serialize_complex_key(key: tuple[int, int, int, str, bool]) -> str:
    m, k, n, dt, is_tup = key
    return f"{int(m)}|{int(k)}|{int(n)}|{str(dt)}|{1 if is_tup else 0}"


def _deserialize_complex_key(raw: str) -> Optional[tuple[int, int, int, str, bool]]:
    parts = raw.split("|")
    if len(parts) != 5 or parts[4] not in ("0", "1"):
        return None
    try:
        return (int(parts[0]), int(parts[1]), int(parts[2]), parts[3], parts[4] == "1")
    except ValueError:
        return None


def _serialize_fp64_key(key: tuple[int, int, int]) -> str:
    m, k, n = key
    return f"{int(m)}|{int(k)}|{int(n)}"


def _deserialize_fp64_key(raw: str) -> Optional[tuple[int, int, int]]:
    parts = raw.split("|")
    if len(parts) != 3:
        return None
    try:
        return (int(parts[0]), int(parts[1]), int(parts[2]))
    except ValueError:
        return None


def _serialize_quant_key(key: tuple) -> Optional[str]:
    if not isinstance(key, tuple) or len(key) != 8:
        return None
    kind, bits, k_in, n_out, m_rows, x_dt, bd, full_had = key
    dt_name = _DTYPE_TO_NAME.get(x_dt) or _DTYPE_TO_NAME.get(str(x_dt))
    if dt_name is None:
        dt_raw = str(x_dt)
        if dt_raw in _NAME_TO_DTYPE:
            dt_name = _DTYPE_TO_NAME[_NAME_TO_DTYPE[dt_raw]]
        else:
            return None
    return f"{kind}|{int(bits)}|{int(k_in)}|{int(n_out)}|{int(m_rows)}|{dt_name}|{int(bd)}|{1 if full_had else 0}"


def _deserialize_quant_key(raw: str) -> Optional[tuple]:
    parts = raw.split("|")
    if len(parts) != 8:
        return None
    kind, bits_s, k_s, n_s, m_s, dt_s, bd_s, full_s = parts
    if kind not in ("r4", "ql") or full_s not in ("0", "1"):
        return None
    x_dt = _NAME_TO_DTYPE.get(dt_s)
    if x_dt is None:
        return None
    try:
        bits = int(bits_s)
        k_in = int(k_s)
        n_out = int(n_s)
        m_rows = int(m_s)
        bd = int(bd_s)
    except ValueError:
        return None
    if bits not in (2, 3, 4) or k_in <= 0 or n_out <= 0 or not (1 <= m_rows <= 8) or bd < 0:
        return None
    return (kind, bits, k_in, n_out, m_rows, x_dt, bd, full_s == "1")


def _serialize_kivi_splitk_key(key: tuple) -> Optional[str]:
    if not isinstance(key, tuple) or len(key) != 9:
        return None
    _, bh_kv, gqa_tag, d, bits, k_gs, top_c, bucket, dt_tag = key
    return f"{int(bh_kv)}|{int(gqa_tag)}|{int(d)}|{int(bits)}|{int(k_gs)}|{int(top_c)}|{int(bucket)}|{str(dt_tag)}"


def _deserialize_kivi_splitk_key(raw: str, chip_name: str) -> Optional[tuple]:
    parts = raw.split("|")
    if len(parts) != 8:
        return None
    bh_s, gqa_s, d_s, b_s, kgs_s, tc_s, bk_s, dt_s = parts
    if dt_s not in ("fp16", "bf16", "fp32"):
        return None
    try:
        bh_kv = int(bh_s)
        gqa_tag = int(gqa_s)
        d = int(d_s)
        bits = int(b_s)
        k_gs = int(kgs_s)
        top_c = int(tc_s)
        bucket = int(bk_s)
    except ValueError:
        return None
    if bh_kv <= 0 or d not in (64, 128) or bits not in (2, 4) or k_gs <= 0 or top_c < 0 or bucket < 0:
        return None
    return (chip_name, bh_kv, gqa_tag, d, bits, k_gs, top_c, bucket, dt_s)


class _PersistentAutotuneDict(dict):
    """Dict subclass that triggers a save callback only when a new or modified key is inserted."""

    def __init__(self, on_change: Optional[Callable[[], None]] = None) -> None:
        super().__init__()
        self._on_change = on_change

    def __setitem__(self, key: Any, value: Any) -> None:
        changed = (key not in self) or (self.get(key) != value)
        super().__setitem__(key, value)
        if changed and self._on_change is not None:
            self._on_change()


class FermatEngine:
    """Unified GPU pure-math compute engine running natively on Apple Metal via MLX."""

    def __init__(
        self,
        strassen_cutoff: Optional[int] = None,
        complex_cutoff: Optional[int] = None,
        crt_backend: Literal["gpu_120bit", "batched_simd", "metal_int32"] = "gpu_120bit",
        autotune: bool = True,
        cache_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.strassen_cutoff = strassen_cutoff
        self.complex_cutoff = complex_cutoff
        self.autotune = autotune
        self.crt = CRTModularGEMM(backend=crt_backend)
        self.cache_path: Optional[Path] = _resolve_autotune_cache_path(cache_path)
        self._env_identity: dict[str, str] = _autotune_env_identity()
        self._env_key: str = _format_env_key(self._env_identity)
        self._suppress_auto_save: bool = False

        on_change = self._auto_save_autotune_cache
        self._real_autotune_cache: dict[tuple[int, int, int, str], str] = _PersistentAutotuneDict(on_change)
        self._complex_autotune_cache: dict[tuple[int, int, int, str, bool], str] = _PersistentAutotuneDict(on_change)
        self._fp64_autotune_cache: dict[tuple[int, int, int], str] = _PersistentAutotuneDict(on_change)
        self._quant_gemv_autotune_cache: dict[tuple, str] = _PersistentAutotuneDict(on_change)
        self._kivi_splitk_autotune_cache: dict[tuple, int] = _PersistentAutotuneDict(on_change)

        if self.cache_path is not None and self.autotune:
            self.load_autotune_cache()
            self._wire_kivi_splitk_callback()

    def _wire_kivi_splitk_callback(self) -> None:
        import fermat.kv_quant as _kvq

        eng_ref = weakref.ref(self)

        def _on_kivi_splitk(key: tuple, val: int) -> None:
            eng = eng_ref()
            if eng is None:
                return
            if key and key[0] == eng._env_identity["chip_name"]:
                eng._kivi_splitk_autotune_cache[key] = int(val)

        _kvq._KIVI_SPLITK_ON_UPDATE = _on_kivi_splitk

    def _auto_save_autotune_cache(self) -> None:
        if self._suppress_auto_save or (not self.autotune) or (self.cache_path is None):
            return
        try:
            self.save_autotune_cache()
        except OSError as exc:
            warnings.warn(f"Failed to persist xFermat autotune cache to {self.cache_path}: {exc}", RuntimeWarning)

    def _read_cache_root(self, target: Path) -> dict[str, Any]:
        if not target.exists():
            return {"schema_version": _AUTOTUNE_SCHEMA_VERSION, "environments": {}}
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            warnings.warn(f"Ignoring unreadable/corrupt autotune cache at {target}: {exc}", RuntimeWarning)
            return {"schema_version": _AUTOTUNE_SCHEMA_VERSION, "environments": {}}
        if not isinstance(raw, dict):
            return {"schema_version": _AUTOTUNE_SCHEMA_VERSION, "environments": {}}
        envs = raw.get("environments")
        if not isinstance(envs, dict):
            envs = {}
        return {
            "schema_version": _AUTOTUNE_SCHEMA_VERSION,
            "environments": envs,
        }

    def load_autotune_cache(self, path: Optional[Union[str, Path]] = None) -> int:
        """Load persisted autotune winners matching the current chip, MLX version, and xFermat version."""
        target = Path(path).expanduser() if path is not None else self.cache_path
        if target is None or not target.exists():
            return 0
        root = self._read_cache_root(target)
        entry = root["environments"].get(self._env_key)
        if not isinstance(entry, dict):
            return 0
        if (
            entry.get("chip_name") != self._env_identity["chip_name"]
            or entry.get("mlx_version") != self._env_identity["mlx_version"]
            or entry.get("fermat_version") != self._env_identity["fermat_version"]
        ):
            return 0

        loaded = 0
        self._suppress_auto_save = True
        try:
            real_map = entry.get("real")
            if isinstance(real_map, dict):
                for k_str, v in real_map.items():
                    if isinstance(k_str, str) and isinstance(v, str) and v:
                        dk = _deserialize_real_key(k_str)
                        if dk is not None:
                            self._real_autotune_cache[dk] = v
                            loaded += 1
            complex_map = entry.get("complex")
            if isinstance(complex_map, dict):
                for k_str, v in complex_map.items():
                    if isinstance(k_str, str) and isinstance(v, str) and v:
                        dk = _deserialize_complex_key(k_str)
                        if dk is not None:
                            self._complex_autotune_cache[dk] = v
                            loaded += 1
            fp64_map = entry.get("fp64")
            if isinstance(fp64_map, dict):
                for k_str, v in fp64_map.items():
                    if isinstance(k_str, str) and isinstance(v, str) and v:
                        dk = _deserialize_fp64_key(k_str)
                        if dk is not None:
                            self._fp64_autotune_cache[dk] = v
                            loaded += 1
            quant_map = entry.get("quant_gemv")
            if isinstance(quant_map, dict):
                for k_str, v in quant_map.items():
                    if isinstance(k_str, str) and isinstance(v, str) and v:
                        dk = _deserialize_quant_key(k_str)
                        if dk is not None:
                            self._quant_gemv_autotune_cache[dk] = v
                            loaded += 1
            kivi_map = entry.get("kivi_splitk")
            if isinstance(kivi_map, dict):
                import fermat.kv_quant as _kvq

                chip = self._env_identity["chip_name"]
                for k_str, v in kivi_map.items():
                    if isinstance(k_str, str) and isinstance(v, int) and v >= 1:
                        dk = _deserialize_kivi_splitk_key(k_str, chip)
                        if dk is not None:
                            self._kivi_splitk_autotune_cache[dk] = int(v)
                            _kvq._KIVI_SPLITK_AUTOTUNE_CACHE[dk] = int(v)
                            loaded += 1
        finally:
            self._suppress_auto_save = False
        return loaded

    def save_autotune_cache(self, path: Optional[Union[str, Path]] = None) -> Optional[Path]:
        """Atomically persist current autotune winners to JSON keyed by chip, MLX, and xFermat version."""
        target = Path(path).expanduser() if path is not None else self.cache_path
        if target is None:
            return None
        target.parent.mkdir(parents=True, exist_ok=True)
        root = self._read_cache_root(target)

        import fermat.kv_quant as _kvq

        self._suppress_auto_save = True
        try:
            chip = self._env_identity["chip_name"]
            for kk, kv in _kvq._KIVI_SPLITK_AUTOTUNE_CACHE.items():
                if isinstance(kk, tuple) and len(kk) == 9 and kk[0] == chip and kk not in self._kivi_splitk_autotune_cache:
                    self._kivi_splitk_autotune_cache[kk] = int(kv)
        finally:
            self._suppress_auto_save = False

        real_out = {_serialize_real_key(k): str(v) for k, v in self._real_autotune_cache.items()}
        complex_out = {_serialize_complex_key(k): str(v) for k, v in self._complex_autotune_cache.items()}
        fp64_out = {_serialize_fp64_key(k): str(v) for k, v in self._fp64_autotune_cache.items()}
        quant_out: dict[str, str] = {}
        for k, v in self._quant_gemv_autotune_cache.items():
            sk = _serialize_quant_key(k)
            if sk is not None:
                quant_out[sk] = str(v)
        kivi_out: dict[str, int] = {}
        for k, v in self._kivi_splitk_autotune_cache.items():
            sk = _serialize_kivi_splitk_key(k)
            if sk is not None:
                kivi_out[sk] = int(v)

        root["schema_version"] = _AUTOTUNE_SCHEMA_VERSION
        root["environments"][self._env_key] = {
            "chip_name": self._env_identity["chip_name"],
            "mlx_version": self._env_identity["mlx_version"],
            "fermat_version": self._env_identity["fermat_version"],
            "updated_at": round(time.time(), 3),
            "real": real_out,
            "complex": complex_out,
            "fp64": fp64_out,
            "quant_gemv": quant_out,
            "kivi_splitk": kivi_out,
        }
        self._atomic_write_json(target, root)
        return target

    @staticmethod
    def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
        tmp_path: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(target.parent),
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = fh.name
                json.dump(payload, fh, indent=2, sort_keys=True)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, target)
            tmp_path = None
        finally:
            if tmp_path is not None and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def clear_autotune_cache(self, *, clear_disk: bool = True, path: Optional[Union[str, Path]] = None) -> None:
        """Clear in-memory autotune caches and (optionally) remove this environment's persisted entries."""
        import fermat.kv_quant as _kvq

        self._real_autotune_cache.clear()
        self._complex_autotune_cache.clear()
        self._fp64_autotune_cache.clear()
        self._quant_gemv_autotune_cache.clear()
        self._kivi_splitk_autotune_cache.clear()
        _kvq._KIVI_SPLITK_AUTOTUNE_CACHE.clear()
        target = Path(path).expanduser() if path is not None else self.cache_path
        if clear_disk and target is not None and target.exists():
            root = self._read_cache_root(target)
            if self._env_key in root["environments"]:
                del root["environments"][self._env_key]
                self._atomic_write_json(target, root)

    def kivi_splitk_cache_stats(self) -> dict[str, int]:
        """Return count of cached KIVI Split-K decode winners."""
        return {"kivi_splitk": len(self._kivi_splitk_autotune_cache)}

    def autotune_cache_stats(self) -> dict[str, int]:
        """Return entry counts across in-memory autotuner caches."""
        n_real = len(self._real_autotune_cache)
        n_complex = len(self._complex_autotune_cache)
        n_fp64 = len(self._fp64_autotune_cache)
        n_quant = len(self._quant_gemv_autotune_cache)
        return {
            "real": n_real,
            "complex": n_complex,
            "fp64": n_fp64,
            "quant_gemv": n_quant,
            "total": n_real + n_complex + n_fp64 + n_quant,
        }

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

    def quantized_matmul(
        self,
        x: mx.array,
        w_q: mx.array,
        scales: mx.array,
        biases: mx.array,
        *,
        bits: int,
        group_size: int = 64,
        sign_in: Optional[mx.array] = None,
        block_dim: Optional[int] = None,
        full_hadamard: bool = False,
        mode: Literal["auto", "native", "register_gemv", "register_gemv_sg2", "register_gemv_sg4", "fused_r4"] = "auto",
        min_autotune_elems: int = 512 * 512,
    ) -> mx.array:
        """Execute 2/3-bit quantized matmul via hysteresis-autotuned register-unpacking Metal GEMV."""
        effective_mode = "native" if (mode == "auto" and not self.autotune) else mode
        return register_quantized_matmul(
            x,
            w_q,
            scales,
            biases,
            bits=bits,
            group_size=group_size,
            sign_in=sign_in,
            block_dim=block_dim,
            full_hadamard=full_hadamard,
            mode=effective_mode,  # type: ignore[arg-type]
            autotune_cache=self._quant_gemv_autotune_cache,
            min_autotune_elems=min_autotune_elems,
        )

    def optimize_quantized_model(
        self,
        model: nn.Module,
        *,
        wrap_scalar_quant: bool = True,
        mode: str = "auto",
    ) -> dict[str, int]:
        """Attach hysteresis-autotuned 2/3-bit register GEMV dispatch to quantized Transformer layers."""
        eff_mode = "native" if (mode == "auto" and not self.autotune) else mode
        hq_count = 0
        ql_wrapped = 0
        updates: list[tuple[str, nn.Module]] = []
        for path, mod in model.named_modules():
            if not path:
                continue
            if isinstance(mod, HadamardQuantLinear):
                mod._dispatch_mode = eff_mode
                mod._autotune_cache = self._quant_gemv_autotune_cache
                hq_count += 1
            elif isinstance(mod, FermatRegisterQuantLinear):
                mod._dispatch_mode = eff_mode
                mod._autotune_cache = self._quant_gemv_autotune_cache
                ql_wrapped += 1
            elif (
                wrap_scalar_quant
                and isinstance(mod, nn.QuantizedLinear)
                and int(getattr(mod, "bits", 4)) in (2, 3)
                and int(getattr(mod, "group_size", 64)) == 64
                and getattr(mod, "biases", None) is not None
            ):
                updates.append(
                    (
                        path,
                        FermatRegisterQuantLinear.wrap_existing(
                            mod, dispatch_mode=eff_mode, autotune_cache=self._quant_gemv_autotune_cache
                        ),
                    )
                )
                ql_wrapped += 1
        if updates:
            model.update_modules(tree_unflatten(updates))
        return {"hadamard_quant_layers": hq_count, "scalar_quant_wrapped": ql_wrapped}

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
