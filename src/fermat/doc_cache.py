"""Persistent SHA-256 content-addressed store for compressed document KV caches.

Open Inference Runtime module (Apache-2.0). Reopening a long contract / PDF should not re-run a
multi-thousand-token prefill: :class:`DocumentKVStore` persists the prompt KV cache produced for a
document (Fermat KIVI blocks or stock ``mlx-lm`` caches) under a 64-hex SHA-256 content key and
restores it on the next open.

Safety & durability contract
----------------------------
- **Zero pickle.** Tensors are stored in the `safetensors <https://github.com/huggingface/safetensors>`_
  container format (readable by ``mx.load`` / ``safetensors.numpy.load``) using a strict built-in
  reader/writer: a JSON header + raw little-endian buffers. Nothing is ever ``eval``'d or unpickled,
  and cache classes are only re-instantiated from a fixed allowlist.
- **Strict keys.** Every key must ``fullmatch`` ``^[0-9a-f]{64}$``; keys can never encode ``/``, ``..``
  or NUL, so no path traversal is expressible. Resolved paths are re-checked to stay inside the root.
- **No symlinks.** Shard directories and entry files that are symlinks are rejected
  (:class:`DocCacheSecurityError`); files are opened with ``O_NOFOLLOW`` where available.
- **Atomic writes.** ``tempfile.mkstemp`` in the destination directory → ``write`` → ``os.fsync`` →
  ``os.replace`` → directory ``fsync``. Readers never observe a partially written entry.
- **Bounded disk.** A byte quota (and optional entry cap) is enforced after each save with LRU eviction
  (entry ``mtime`` is refreshed on every hit).
- **Telemetry.** Hits / misses / saves / evictions / bytes and per-load latency against a reopen budget
  (default ``1.0 s``) are tracked in :class:`DocCacheStats` and emitted as structured log records.

Location: ``~/.fermat/doc_kv_cache/`` unless ``root=`` or ``$FERMAT_DOC_CACHE_DIR`` is given.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import stat
import struct
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Literal, Mapping, Optional, Sequence, Union

import numpy as np

__all__ = [
    "DEFAULT_MAX_BYTES",
    "DocCacheEntry",
    "DocCacheError",
    "DocCacheSecurityError",
    "DocCacheStats",
    "DocumentKVStore",
    "default_cache_dir",
    "make_document_key",
    "make_radix_path_key",
    "read_safetensors_bytes",
    "restore_prompt_cache",
    "snapshot_prompt_cache",
    "split_prompt_cache",
    "validate_key",
    "write_safetensors_bytes",
]

_LOG = logging.getLogger("fermat.doc_cache")

KEY_PATTERN = re.compile(r"[0-9a-f]{64}")
_ENTRY_SUFFIX = ".safetensors"
_ENTRY_NAME = re.compile(r"([0-9a-f]{64})\.safetensors")
_SHARD_NAME = re.compile(r"[0-9a-f]{2}")
_TMP_PREFIX = ".tmp-"
_FORMAT_NAME = "fermat-doc-kv"
_FORMAT_VERSION = "1"
_KEY_NAMESPACE = "fermat-doc-kv-v1"
_RESERVED_META_PREFIX = "fermat."
_PROMPT_CACHE_META = "fermat.prompt_cache"
_MAX_HEADER_BYTES = 64 * 1024 * 1024
_STALE_TMP_SECONDS = 3600.0

DEFAULT_MAX_BYTES = 2 * 1024**3  # 2 GiB of disk
DEFAULT_REOPEN_BUDGET_S = 1.0

ArrayLike = Any
Backend = Literal["auto", "numpy", "mlx"]

# safetensors dtype code <-> numpy dtype (little-endian)
_NP_BY_CODE: Mapping[str, np.dtype] = {
    "BOOL": np.dtype("bool"),
    "U8": np.dtype("<u1"),
    "I8": np.dtype("<i1"),
    "U16": np.dtype("<u2"),
    "I16": np.dtype("<i2"),
    "F16": np.dtype("<f2"),
    "U32": np.dtype("<u4"),
    "I32": np.dtype("<i4"),
    "F32": np.dtype("<f4"),
    "U64": np.dtype("<u8"),
    "I64": np.dtype("<i8"),
    "F64": np.dtype("<f8"),
    "BF16": np.dtype("<u2"),  # raw bit pattern; decoded explicitly
}
_CODE_BY_KIND: Mapping[tuple[str, int], str] = {
    ("b", 1): "BOOL",
    ("u", 1): "U8",
    ("i", 1): "I8",
    ("u", 2): "U16",
    ("i", 2): "I16",
    ("f", 2): "F16",
    ("u", 4): "U32",
    ("i", 4): "I32",
    ("f", 4): "F32",
    ("u", 8): "U64",
    ("i", 8): "I64",
    ("f", 8): "F64",
}


class DocCacheError(RuntimeError):
    """Malformed, oversized, or otherwise unusable document-cache entry / request."""


class DocCacheSecurityError(DocCacheError):
    """Rejected key, symlink, or path escaping the cache root."""


# --------------------------------------------------------------------------------------------------
# Keys
# --------------------------------------------------------------------------------------------------


def validate_key(key: Any) -> str:
    """Return ``key`` if it is exactly 64 lowercase hex characters, else raise :class:`DocCacheSecurityError`."""
    if not isinstance(key, str) or KEY_PATTERN.fullmatch(key) is None:
        shown = repr(key)[:80]
        raise DocCacheSecurityError(f"invalid document-cache key {shown}: expected ^[0-9a-f]{{64}}$")
    return key


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str).encode("ascii")


def _key_header(model_id: str, config: Optional[Mapping[str, Any]], namespace: str) -> bytes:
    return _canonical_json({"ns": namespace, "model": str(model_id), "config": dict(config or {})}) + b"\x00"


def make_document_key(
    content: Union[bytes, bytearray, memoryview, str, Iterable[bytes]],
    *,
    model_id: str = "",
    config: Optional[Mapping[str, Any]] = None,
    namespace: str = _KEY_NAMESPACE,
) -> str:
    """SHA-256 key binding document bytes to the model id and KV/prompt configuration.

    A KV cache is only reusable by the exact same model, tokenizer/prompt template and KV quantizer
    settings, so all of them belong in ``model_id`` / ``config`` (canonical sorted JSON).
    ``content`` may be bytes, ``str`` (UTF-8 encoded) or an iterable of byte chunks (streaming).
    """
    h = hashlib.sha256()
    h.update(_key_header(model_id, config, namespace))
    if isinstance(content, str):
        h.update(content.encode("utf-8"))
    elif isinstance(content, (bytes, bytearray, memoryview)):
        h.update(bytes(content))
    else:
        for chunk in content:
            if not isinstance(chunk, (bytes, bytearray, memoryview)):
                raise TypeError("streamed content chunks must be bytes-like")
            h.update(bytes(chunk))
    return h.hexdigest()


def make_radix_path_key(
    segment_keys: Sequence[str],
    *,
    model_id: str = "",
    config: Optional[Mapping[str, Any]] = None,
    namespace: str = _KEY_NAMESPACE,
) -> str:
    """Canonical SHA-256 key binding an ordered ancestor chain of radix-tree segment keys."""
    if not segment_keys:
        raise ValueError("segment_keys cannot be empty")
    cleaned: list[str] = []
    for item in segment_keys:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("Every segment key in make_radix_path_key must be a non-empty string")
        cleaned.append(item)
    return make_document_key(
        "|".join(cleaned).encode("utf-8"),
        model_id=model_id,
        config={"kind": "radix_path_v1", **dict(config or {})},
        namespace=namespace,
    )


def default_cache_dir() -> Path:
    """``$FERMAT_DOC_CACHE_DIR`` if set, else ``~/.fermat/doc_kv_cache``."""
    env = os.environ.get("FERMAT_DOC_CACHE_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".fermat" / "doc_kv_cache"


# --------------------------------------------------------------------------------------------------
# safetensors container (strict, dependency-free, no pickle)
# --------------------------------------------------------------------------------------------------


def _is_mlx_array(x: Any) -> bool:
    return (type(x).__module__ or "").startswith("mlx")


def _to_numpy_for_save(name: str, arr: ArrayLike) -> tuple[np.ndarray, str]:
    """Return ``(little-endian contiguous ndarray, safetensors dtype code)``."""
    if _is_mlx_array(arr):
        dt_name = str(arr.dtype).rsplit(".", 1)[-1]
        if dt_name == "bfloat16":
            import mlx.core as mx  # lazy: only when callers hand us MLX arrays

            u16 = mx.view(arr, mx.uint16) if hasattr(mx, "view") else arr.view(mx.uint16)
            u16_np = np.array(u16)
            # np.ascontiguousarray promotes 0-d arrays to 1-d; reshape to keep scalar shapes intact.
            return np.ascontiguousarray(u16_np, dtype="<u2").reshape(u16_np.shape), "BF16"
        np_arr = np.array(arr)
    elif isinstance(arr, np.ndarray):
        np_arr = arr
    else:
        np_arr = np.asarray(arr)
    if np_arr.dtype == object:
        raise DocCacheError(f"tensor {name!r} has object dtype (refusing to serialize)")
    code = _CODE_BY_KIND.get((np_arr.dtype.kind, np_arr.dtype.itemsize))
    if code is None:
        raise DocCacheError(f"tensor {name!r} has unsupported dtype {np_arr.dtype}")
    # np.ascontiguousarray promotes 0-d arrays to 1-d; reshape to keep scalar shapes intact.
    return np.ascontiguousarray(np_arr, dtype=_NP_BY_CODE[code]).reshape(np_arr.shape), code


def _validate_metadata(metadata: Optional[Mapping[str, Any]]) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in (metadata or {}).items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise DocCacheError("safetensors metadata must map str -> str")
        out[k] = v
    return out


def write_safetensors_bytes(
    tensors: Mapping[str, ArrayLike], metadata: Optional[Mapping[str, str]] = None
) -> Iterator[Union[bytes, memoryview]]:
    """Yield the safetensors serialization of ``tensors`` (8-byte header length, JSON header, raw buffers).

    Buffers are emitted as zero-copy ``memoryview`` slices of contiguous little-endian arrays, ordered by
    descending item size (then name) so every tensor stays naturally aligned for zero-copy readers.
    """
    meta = _validate_metadata(metadata)
    header: dict[str, Any] = {}
    if meta:
        header["__metadata__"] = meta
    prepared: list[tuple[str, np.ndarray, str]] = []
    for name in tensors:
        if not isinstance(name, str) or not name or name == "__metadata__":
            raise DocCacheError(f"invalid tensor name {name!r}")
        np_arr, code = _to_numpy_for_save(name, tensors[name])
        prepared.append((name, np_arr, code))
    prepared.sort(key=lambda t: (-t[1].dtype.itemsize, t[0]))
    buffers: list[memoryview] = []
    offset = 0
    for name, np_arr, code in prepared:
        raw = memoryview(np_arr.reshape(-1).view(np.uint8))
        header[name] = {"dtype": code, "shape": [int(s) for s in np_arr.shape], "data_offsets": [offset, offset + raw.nbytes]}
        buffers.append(raw)
        offset += raw.nbytes
    hdr = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    hdr += b" " * ((8 - len(hdr) % 8) % 8)  # spec: pad header with spaces to 8-byte alignment
    yield struct.pack("<Q", len(hdr))
    yield hdr
    yield from buffers


def _bf16_to_float32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def read_safetensors_bytes(
    data: Union[bytes, bytearray, memoryview], *, backend: Backend = "numpy"
) -> tuple[dict[str, ArrayLike], dict[str, str]]:
    """Strictly parse a safetensors blob into ``(tensors, metadata)``.

    Validates header size, JSON structure, dtype allowlist, shapes, and that data offsets are
    in-bounds, non-overlapping and exactly cover the buffer. ``BF16`` tensors decode to ``float32`` under
    ``backend="numpy"`` (lossless) and to ``mx.bfloat16`` under ``backend="mlx"``.
    """
    view = memoryview(data)
    if len(view) < 8:
        raise DocCacheError("truncated safetensors blob")
    (hlen,) = struct.unpack("<Q", view[:8])
    if hlen <= 0 or hlen > _MAX_HEADER_BYTES or 8 + hlen > len(view):
        raise DocCacheError(f"invalid safetensors header length {hlen}")
    try:
        header = json.loads(bytes(view[8 : 8 + hlen]).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DocCacheError(f"corrupt safetensors header: {exc}") from exc
    if not isinstance(header, dict):
        raise DocCacheError("safetensors header must be a JSON object")
    metadata = _validate_metadata(header.pop("__metadata__", None) or {})
    body = view[8 + hlen :]
    spans: list[tuple[int, int, str]] = []
    parsed: dict[str, tuple[str, tuple[int, ...], int, int]] = {}
    for name, spec in header.items():
        if not isinstance(spec, dict):
            raise DocCacheError(f"tensor {name!r}: malformed spec")
        code = spec.get("dtype")
        shape = spec.get("shape")
        offs = spec.get("data_offsets")
        if code not in _NP_BY_CODE:
            raise DocCacheError(f"tensor {name!r}: unsupported dtype {code!r}")
        if not isinstance(shape, list) or not all(isinstance(s, int) and not isinstance(s, bool) and s >= 0 for s in shape):
            raise DocCacheError(f"tensor {name!r}: invalid shape {shape!r}")
        if (
            not isinstance(offs, list)
            or len(offs) != 2
            or not all(isinstance(o, int) and not isinstance(o, bool) for o in offs)
            or not 0 <= offs[0] <= offs[1] <= len(body)
        ):
            raise DocCacheError(f"tensor {name!r}: invalid data_offsets {offs!r}")
        n_elem = 1
        for s in shape:
            n_elem *= s
        if n_elem * _NP_BY_CODE[code].itemsize != offs[1] - offs[0]:
            raise DocCacheError(f"tensor {name!r}: byte size does not match shape/dtype")
        spans.append((offs[0], offs[1], name))
        parsed[name] = (code, tuple(shape), offs[0], offs[1])
    spans.sort()
    cursor = 0
    for start, end, name in spans:
        if start != cursor:
            raise DocCacheError(f"tensor {name!r}: overlapping or non-contiguous buffer")
        cursor = end
    if cursor != len(body):
        raise DocCacheError("safetensors body has trailing or missing bytes")

    mx_mod = None
    if backend == "mlx":
        import mlx.core as mx_mod  # type: ignore[no-redef]  # lazy

    tensors: dict[str, ArrayLike] = {}
    for name, (code, shape, start, end) in parsed.items():
        # Zero-copy view into ``data`` (writable when ``data`` is a bytearray, read-only for ``bytes``).
        arr = np.frombuffer(body[start:end], dtype=_NP_BY_CODE[code]).reshape(shape)
        if code == "BF16":
            if mx_mod is not None:
                u16 = mx_mod.array(arr)
                tensors[name] = mx_mod.view(u16, mx_mod.bfloat16) if hasattr(mx_mod, "view") else u16.view(mx_mod.bfloat16)
            else:
                tensors[name] = _bf16_to_float32(arr)
        else:
            tensors[name] = mx_mod.array(arr) if mx_mod is not None else arr
    return tensors, metadata


# --------------------------------------------------------------------------------------------------
# Prompt-cache snapshot / restore (Fermat KIVI + allowlisted mlx-lm caches)
# --------------------------------------------------------------------------------------------------

_KIVI_CONFIG_FIELDS = (
    "bits",
    "v_bits",
    "v_quant_mode",
    "group_size",
    "residual_len",
    "block_step",
    "k_group_size",
    "k_outlier_ratio",
    "sink_tokens",
    "k_salient_metric",
    "k_hi_crest_limit",
)
_KIVI_INT_STATE = (
    "offset",
    "sink_len",
    "n_blocks",
    "tail_block_len",
    "res_len",
    "_batch",
    "_n_kv_heads",
    "_head_dim",
    "_top_c",
    "v_group_size",
)
#: (attribute, axis-2 length unit) — "k": n_blocks * n_k_sub, "v": n_blocks, None: fixed-size buffer.
_KIVI_ARRAYS: tuple[tuple[str, Optional[str]], ...] = (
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
_KIVI_TRANSIENT_RESET: Mapping[str, Callable[[], Any]] = {
    "_scale_log2_cache": dict,
    "_s1_info_cache": dict,
    "_s2_info_cache": dict,
    "_scale_raw_cache": dict,
    "_block_flat_cache": lambda: None,
    "_sink_flat_cache": lambda: None,
    "_res_flat_cache": lambda: None,
    "_decode_fast_plan": lambda: None,
}
_ALLOWED_DTYPES = frozenset({"float16", "bfloat16", "float32", "uint8", "uint16", "uint32", "int8", "int16", "int32"})
#: Only these mlx-lm cache classes may be re-instantiated from disk.
_MLX_LM_CACHE_ALLOWLIST = frozenset(
    {
        "KVCache",
        "RotatingKVCache",
        "ArraysCache",
        "MambaCache",
        "ChunkedKVCache",
        "QuantizedKVCache",
        "ConcatenateKVCache",
        "CacheList",
    }
)


def _dtype_name(dt: Any) -> Optional[str]:
    if dt is None:
        return None
    name = str(dt).rsplit(".", 1)[-1]
    if name not in _ALLOWED_DTYPES:
        raise DocCacheError(f"unsupported KV dtype {dt!r}")
    return name


def _kivi_core(entry: Any) -> tuple[Optional[str], Any]:
    """Return ``(wrapper_name, QuantizedKVCache-like core)`` or ``(None, None)`` if not a Fermat KIVI cache."""
    names = {c.__name__ for c in type(entry).__mro__}
    if "FermatKIVICache" in names and hasattr(entry, "_kivi"):
        return "FermatKIVICache", entry._kivi
    if "QuantizedKVCache" in names and hasattr(entry, "residual_len") and hasattr(entry, "n_blocks"):
        return "QuantizedKVCache", entry
    return None, None


def _snapshot_kivi(prefix: str, wrapper: str, core: Any, tensors: dict[str, ArrayLike]) -> dict[str, Any]:
    n_blocks = int(core.n_blocks)
    n_k_sub = int(getattr(core, "_n_k_sub", int(core.group_size) // int(core.k_group_size)))
    explicit_vgs = getattr(core, "_v_group_size_explicit", None)
    config = {f: getattr(core, f) for f in _KIVI_CONFIG_FIELDS}
    # v_group_size ctor arg: explicit value for rht_lm (resolved to head_dim lazily), resolved value for affine.
    config["v_group_size"] = explicit_vgs if config["v_quant_mode"] == "rht_lm" else int(core.v_group_size)
    present: list[str] = []
    for attr, unit in _KIVI_ARRAYS:
        arr = getattr(core, attr, None)
        if arr is None:
            continue
        if unit is not None:
            if n_blocks == 0:
                continue  # empty block storage is re-grown lazily
            n = n_blocks * n_k_sub if unit == "k" else n_blocks
            arr = arr[:, :, :n]
        tensors[f"{prefix}.{attr}"] = arr
        present.append(attr)
    return {
        "kind": "fermat_kivi",
        "wrapper": wrapper,
        "config": config,
        "state": {
            f: int(getattr(core, f, core.group_size) if f == "tail_block_len" else getattr(core, f))
            for f in _KIVI_INT_STATE
        },
        "dtype": _dtype_name(getattr(core, "_dtype", None)),
        "idx_dtype": _dtype_name(getattr(core, "_idx_dtype", None)),
        "arrays": present,
    }


def _flatten_state(obj: Any, key: str, tensors: dict[str, ArrayLike]) -> dict[str, Any]:
    if obj is None:
        return {"t": "n"}
    if isinstance(obj, bool):
        return {"t": "b", "v": bool(obj)}
    if isinstance(obj, int):
        return {"t": "i", "v": int(obj)}
    if isinstance(obj, float):
        return {"t": "f", "v": float(obj)}
    if isinstance(obj, str):
        return {"t": "s", "v": obj}
    if isinstance(obj, (list, tuple)):
        return {
            "t": "l" if isinstance(obj, list) else "u",
            "v": [_flatten_state(item, f"{key}.{i}", tensors) for i, item in enumerate(obj)],
        }
    if _is_mlx_array(obj) or isinstance(obj, np.ndarray):
        tensors[key] = obj
        return {"t": "a", "k": key}
    raise DocCacheError(f"unserializable cache state element of type {type(obj).__name__}")


def _unflatten_state(desc: Any, tensors: Mapping[str, ArrayLike]) -> Any:
    if not isinstance(desc, dict) or "t" not in desc:
        raise DocCacheError("corrupt prompt-cache state descriptor")
    t = desc["t"]
    if t == "n":
        return None
    if t in ("b", "i", "f", "s"):
        return desc["v"]
    if t in ("l", "u"):
        items = [_unflatten_state(d, tensors) for d in desc["v"]]
        return items if t == "l" else tuple(items)
    if t == "a":
        if desc.get("k") not in tensors:
            raise DocCacheError(f"missing tensor {desc.get('k')!r} for prompt-cache state")
        return tensors[desc["k"]]
    raise DocCacheError(f"unknown state descriptor type {t!r}")


def snapshot_prompt_cache(
    cache: Sequence[Any], *, flush_residual: bool = False
) -> tuple[dict[str, ArrayLike], dict[str, str]]:
    """Serialize a per-layer prompt cache into ``(tensors, metadata)`` for :meth:`DocumentKVStore.save`.

    Supports :class:`fermat.kv_quant.FermatKIVICache` / ``QuantizedKVCache`` (compressed blocks are trimmed
    to the active block count, so the snapshot stores only live bytes) and stock ``mlx-lm`` caches via
    their ``state`` / ``meta_state`` (``KVCache``, ``RotatingKVCache``, ``ArraysCache`` recurrent state ...).
    When ``flush_residual=True``, partial residual tails are flushed into masked quantized blocks on an
    isolated temporary clone so the caller's live cache stays untouched while disk bytes stay aligned.
    """
    tensors: dict[str, ArrayLike] = {}
    layers: list[dict[str, Any]] = []
    for i, entry in enumerate(cache):
        prefix = f"L{i}"
        if entry is None:
            layers.append({"kind": "none"})
            continue
        wrapper, core = _kivi_core(entry)
        if core is not None:
            snap_core = core
            if flush_residual and getattr(core, "res_len", 0) > 0:
                from fermat.kv_quant import _clone_kivi_empty_like, _copy_kivi_state  # lazy: imports mlx

                tmp = _clone_kivi_empty_like(core)
                _copy_kivi_state(tmp, core)
                # Force fresh block buffer allocation inside _grow_block_capacity if cap_blocks == n_blocks,
                # otherwise trim existing block slices so in-place flush never mutates caller's arrays.
                nb = int(tmp.n_blocks)
                n_k_sub = int(getattr(tmp, "_n_k_sub", int(tmp.group_size) // int(tmp.k_group_size)))
                nk = nb * n_k_sub
                for attr, unit in _KIVI_ARRAYS:
                    arr = getattr(tmp, attr, None)
                    if arr is not None and unit is not None:
                        setattr(tmp, attr, arr[:, :, : (nk if unit == "k" else nb)] if nb > 0 else None)
                tmp.cap_blocks = nb
                tmp.flush_residual()
                snap_core = tmp
            layers.append(_snapshot_kivi(prefix, str(wrapper), snap_core, tensors))
            continue
        cls_name = type(entry).__name__
        if cls_name not in _MLX_LM_CACHE_ALLOWLIST:
            raise DocCacheError(f"layer {i}: cache type {cls_name!r} is not snapshot-able")
        desc: dict[str, Any] = {
            "kind": "mlx_lm",
            "class": cls_name,
            "state": _flatten_state(entry.state, f"{prefix}.s", tensors),
        }
        meta_state = getattr(entry, "meta_state", None)
        if isinstance(meta_state, (list, tuple)) and meta_state and all(isinstance(m, str) for m in meta_state):
            desc["meta_state"] = list(meta_state)
        layers.append(desc)
    metadata = {_PROMPT_CACHE_META: json.dumps({"version": 1, "layers": layers}, separators=(",", ":"))}
    return tensors, metadata


def _default_fermat_factory(wrapper: str, config: Mapping[str, Any]) -> Any:
    from fermat.kv_quant import FermatKIVICache, QuantizedKVCache  # lazy: imports mlx

    cls = FermatKIVICache if wrapper == "FermatKIVICache" else QuantizedKVCache
    return cls(**dict(config))


def _default_mlx_lm_resolver(cls_name: str) -> Any:
    import importlib

    mod = importlib.import_module("mlx_lm.models.cache")
    return getattr(mod, cls_name)


def _resolve_dtype(name: Optional[str], backend: str) -> Any:
    if name is None:
        return None
    if name not in _ALLOWED_DTYPES:
        raise DocCacheError(f"unsupported KV dtype {name!r}")
    if backend == "mlx":
        import mlx.core as mx  # lazy

        return getattr(mx, name)
    return np.dtype("float32") if name == "bfloat16" else np.dtype(name)


def restore_prompt_cache(
    tensors: Mapping[str, ArrayLike],
    metadata: Mapping[str, str],
    *,
    backend: Literal["mlx", "numpy"] = "mlx",
    fermat_factory: Optional[Callable[[str, Mapping[str, Any]], Any]] = None,
    mlx_lm_resolver: Optional[Callable[[str], Any]] = None,
) -> list[Any]:
    """Rebuild a prompt cache produced by :func:`snapshot_prompt_cache`.

    Fermat caches are re-created through ``fermat_factory(wrapper_name, config)`` (defaults to the
    ``fermat.kv_quant`` constructors) and their packed buffers re-attached; mlx-lm caches are rebuilt with
    ``cls.from_state`` for allowlisted class names only.
    """
    raw = metadata.get(_PROMPT_CACHE_META)
    if not raw:
        raise DocCacheError("entry carries no prompt-cache descriptor")
    try:
        desc = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise DocCacheError(f"corrupt prompt-cache descriptor: {exc}") from exc
    if not isinstance(desc, dict) or desc.get("version") != 1 or not isinstance(desc.get("layers"), list):
        raise DocCacheError("unsupported prompt-cache descriptor version")
    make_fermat = fermat_factory or _default_fermat_factory
    resolve_cls = mlx_lm_resolver or _default_mlx_lm_resolver
    out: list[Any] = []
    for i, layer in enumerate(desc["layers"]):
        kind = layer.get("kind") if isinstance(layer, dict) else None
        prefix = f"L{i}"
        if kind == "none":
            out.append(None)
        elif kind == "fermat_kivi":
            wrapper = layer.get("wrapper")
            if wrapper not in ("FermatKIVICache", "QuantizedKVCache"):
                raise DocCacheSecurityError(f"layer {i}: disallowed Fermat cache wrapper {wrapper!r}")
            config = {k: layer["config"][k] for k in (*_KIVI_CONFIG_FIELDS, "v_group_size") if k in layer["config"]}
            obj = make_fermat(wrapper, config)
            core = obj._kivi if wrapper == "FermatKIVICache" else obj
            for f in _KIVI_INT_STATE:
                if f == "tail_block_len":
                    setattr(core, f, int(layer["state"].get(f, core.group_size)))
                else:
                    setattr(core, f, int(layer["state"][f]))
            core._dtype = _resolve_dtype(layer.get("dtype"), backend)
            idx_dt = _resolve_dtype(layer.get("idx_dtype"), backend)
            if idx_dt is not None:
                core._idx_dtype = idx_dt
            present = set(layer.get("arrays", []))
            for attr, _unit in _KIVI_ARRAYS:
                key = f"{prefix}.{attr}"
                if attr in present:
                    if key not in tensors:
                        raise DocCacheError(f"layer {i}: missing tensor {key!r}")
                    setattr(core, attr, tensors[key])
                else:
                    setattr(core, attr, None)
            core.cap_blocks = int(core.n_blocks) if "v_q" in present else 0
            for attr, fresh in _KIVI_TRANSIENT_RESET.items():
                if hasattr(core, attr):
                    setattr(core, attr, fresh())
            out.append(obj)
        elif kind == "mlx_lm":
            cls_name = layer.get("class")
            if cls_name not in _MLX_LM_CACHE_ALLOWLIST:
                raise DocCacheSecurityError(f"layer {i}: disallowed cache class {cls_name!r}")
            state = _unflatten_state(layer.get("state"), tensors)
            if cls_name == "CacheList":
                if not isinstance(state, (list, tuple)):
                    raise DocCacheError(f"layer {i}: malformed CacheList state")
                for sub in state:
                    if not isinstance(sub, (list, tuple)) or len(sub) != 2 or not isinstance(sub[1], str):
                        raise DocCacheError(f"layer {i}: malformed CacheList entry")
                    if sub[1] not in _MLX_LM_CACHE_ALLOWLIST or sub[1] == "CacheList":
                        raise DocCacheSecurityError(f"layer {i}: disallowed CacheList sub-cache {sub[1]!r}")
            cls = resolve_cls(cls_name)
            if hasattr(cls, "from_state"):
                obj = cls.from_state(state)
            else:
                obj = cls.__new__(cls)
                obj.state = state
            if "meta_state" in layer:
                try:
                    obj.meta_state = tuple(str(m) for m in layer["meta_state"])
                except AttributeError as exc:
                    raise DocCacheError(f"layer {i}: {cls_name}.meta_state is read-only in this mlx-lm") from exc
            out.append(obj)
        else:
            raise DocCacheError(f"layer {i}: unknown prompt-cache kind {kind!r}")
    return out


def split_prompt_cache(
    cache: Sequence[Any],
    split_index: int,
    *,
    flush_residual: bool = True,
) -> tuple[list[Any], list[Any]]:
    """Split a pure-KIVI ``batch_size=1`` prompt cache at ``split_index`` without re-prefilling.

    Splits every :class:`fermat.kv_quant.FermatKIVICache` / ``QuantizedKVCache`` layer cleanly via
    :func:`fermat.kv_quant.split_kivi_cache_segment`, preserving ``None`` layer placeholders.
    Raises :class:`DocCacheError` if any layer stores causal non-KIVI state (``ArraysCache``,
    ``RotatingKVCache``, ``CacheList``), since recurrent state requires causal model re-prefill.
    """
    idx = int(split_index)
    if idx < 1:
        raise DocCacheError(f"split_index must be >= 1, got {split_index}")
    from fermat.kv_quant import split_kivi_cache_segment  # lazy: imports mlx

    left_layers: list[Any] = []
    right_layers: list[Any] = []
    for i, entry in enumerate(cache):
        if entry is None:
            left_layers.append(None)
            right_layers.append(None)
            continue
        _, core = _kivi_core(entry)
        if core is None:
            raise DocCacheError(
                f"layer {i}: cannot offline-split non-KIVI cache of type {type(entry).__name__!r}; "
                "recurrent/sliding states require causal model re-prefill"
            )
        try:
            l_seg, r_seg = split_kivi_cache_segment(entry, idx, flush_residual=flush_residual)
        except ValueError as exc:
            raise DocCacheError(f"layer {i}: {exc}") from exc
        left_layers.append(l_seg)
        right_layers.append(r_seg)
    return left_layers, right_layers


# --------------------------------------------------------------------------------------------------
# Store
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DocCacheEntry:
    """One stored document KV entry."""

    key: str
    path: Path
    nbytes: int
    last_access: float  # POSIX seconds (mtime; refreshed on every hit)


@dataclass
class DocCacheStats:
    """Structured hit / load telemetry."""

    hits: int = 0
    misses: int = 0
    saves: int = 0
    evictions: int = 0
    rejected: int = 0
    corrupt: int = 0
    bytes_written: int = 0
    bytes_read: int = 0
    bytes_evicted: int = 0
    last_load_ms: float = 0.0
    max_load_ms: float = 0.0
    total_load_ms: float = 0.0
    reopen_budget_ms: float = DEFAULT_REOPEN_BUDGET_S * 1000.0
    budget_misses: int = 0
    recent_load_ms: list[float] = field(default_factory=list)

    @property
    def lookups(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        return float(self.hits) / float(self.lookups) if self.lookups else 0.0

    @property
    def mean_load_ms(self) -> float:
        return self.total_load_ms / float(self.hits) if self.hits else 0.0

    @property
    def p50_load_ms(self) -> float:
        if not self.recent_load_ms:
            return 0.0
        return float(np.median(np.asarray(self.recent_load_ms, dtype=np.float64)))

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out.pop("recent_load_ms", None)
        out.update(
            lookups=self.lookups,
            hit_rate=self.hit_rate,
            mean_load_ms=self.mean_load_ms,
            p50_load_ms=self.p50_load_ms,
            within_reopen_budget=self.budget_misses == 0,
        )
        return out


def _fsync_dir(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


class DocumentKVStore:
    """SHA-256 content-addressed, quota-bounded, atomic on-disk store for document KV caches.

    Example::

        store = DocumentKVStore()
        key = make_document_key(pdf_bytes, model_id="Qwen3-4B-4bit", config={"kv": "kivi4"})
        cache = store.load_prompt_cache(key)
        if cache is None:
            cache, _ = attach_fermat_kv(model)
            ...  # prefill the document into ``cache``
            store.save_prompt_cache(key, cache, metadata={"title": "NDA.pdf"})
    """

    def __init__(
        self,
        root: Optional[Union[str, os.PathLike[str]]] = None,
        *,
        max_bytes: Optional[int] = None,
        max_entries: Optional[int] = None,
        reopen_budget_s: float = DEFAULT_REOPEN_BUDGET_S,
        on_event: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
        create: bool = True,
    ) -> None:
        if max_bytes is None:
            env_max = os.environ.get("FERMAT_DOC_CACHE_MAX_BYTES", "").strip()
            max_bytes = int(env_max) if env_max else DEFAULT_MAX_BYTES
        if int(max_bytes) <= 0:
            raise ValueError(f"max_bytes must be > 0, got {max_bytes}")
        if max_entries is not None and int(max_entries) <= 0:
            raise ValueError(f"max_entries must be > 0, got {max_entries}")
        if reopen_budget_s <= 0:
            raise ValueError("reopen_budget_s must be > 0")
        root_path = Path(root).expanduser() if root is not None else default_cache_dir()
        if create:
            root_path.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._root = Path(os.path.realpath(root_path))
        self.max_bytes = int(max_bytes)
        self.max_entries = int(max_entries) if max_entries is not None else None
        self._lock = threading.RLock()
        self._on_event = on_event
        self.stats = DocCacheStats(reopen_budget_ms=float(reopen_budget_s) * 1000.0)
        if create:
            self._sweep_stale_tmp()

    # ---- paths & safety -------------------------------------------------------------------------
    @property
    def root(self) -> Path:
        return self._root

    validate_key = staticmethod(validate_key)
    make_key = staticmethod(make_document_key)

    @staticmethod
    def hash_file(
        path: Union[str, os.PathLike[str]],
        *,
        model_id: str = "",
        config: Optional[Mapping[str, Any]] = None,
        chunk_size: int = 1 << 20,
    ) -> str:
        """Stream a document file into :func:`make_document_key` (never loads it fully into RAM)."""

        def _chunks() -> Iterator[bytes]:
            with open(path, "rb") as fh:
                while True:
                    buf = fh.read(chunk_size)
                    if not buf:
                        return
                    yield buf

        return make_document_key(_chunks(), model_id=model_id, config=config)

    def _within_root(self, p: Path) -> bool:
        try:
            return os.path.commonpath([str(self._root), os.path.realpath(p)]) == str(self._root)
        except ValueError:
            return False

    def _shard_dir(self, key: str, *, create: bool) -> Path:
        shard = self._root / key[:2]
        try:
            st = os.lstat(shard)
        except FileNotFoundError:
            if not create:
                return shard
            try:
                os.mkdir(shard, 0o700)
            except FileExistsError:
                pass
            st = os.lstat(shard)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            self._reject("shard_not_directory", key)
            raise DocCacheSecurityError(f"cache shard {shard} is a symlink or not a directory")
        if not self._within_root(shard):
            self._reject("shard_escapes_root", key)
            raise DocCacheSecurityError(f"cache shard {shard} escapes cache root")
        return shard

    def path_for(self, key: str) -> Path:
        """Validated on-disk path for ``key`` (does not create anything)."""
        validate_key(key)
        return self._root / key[:2] / f"{key}{_ENTRY_SUFFIX}"

    def _checked_entry(self, key: str) -> Optional[tuple[Path, os.stat_result]]:
        """Return ``(path, lstat)`` for an existing regular entry, ``None`` if absent; raise on symlinks."""
        try:
            validate_key(key)
        except DocCacheSecurityError:
            self._reject("invalid_key", None)
            raise
        shard = self._shard_dir(key, create=False)
        path = shard / f"{key}{_ENTRY_SUFFIX}"
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            return None
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            self._reject("entry_not_regular_file", key)
            raise DocCacheSecurityError(f"cache entry {path} is a symlink or not a regular file")
        if not self._within_root(path):
            self._reject("entry_escapes_root", key)
            raise DocCacheSecurityError(f"cache entry {path} escapes cache root")
        return path, st

    # ---- telemetry --------------------------------------------------------------------------------
    def _emit(self, event: str, **fields: Any) -> None:
        payload = {"event": event, **fields}
        _LOG.debug("doc_kv %s %s", event, payload, extra={"fermat_event": payload})
        if self._on_event is not None:
            try:
                self._on_event(event, payload)
            except Exception:  # pragma: no cover - telemetry must never break the cache
                _LOG.exception("doc_kv on_event callback failed")

    def _reject(self, reason: str, key: Optional[str]) -> None:
        with self._lock:
            self.stats.rejected += 1
        self._emit("doc_kv_rejected", reason=reason, key=key)

    def telemetry(self) -> dict[str, Any]:
        """Snapshot of :class:`DocCacheStats` plus current disk usage."""
        with self._lock:
            out = self.stats.as_dict()
        entries = self.entries()
        out.update(entries=len(entries), disk_bytes=sum(e.nbytes for e in entries), max_bytes=self.max_bytes)
        return out

    # ---- core API -------------------------------------------------------------------------------
    def __contains__(self, key: object) -> bool:
        return self.contains(key)  # type: ignore[arg-type]

    def contains(self, key: str) -> bool:
        try:
            return self._checked_entry(key) is not None
        except DocCacheSecurityError:
            return False

    def save(
        self,
        key: str,
        tensors: Mapping[str, ArrayLike],
        metadata: Optional[Mapping[str, str]] = None,
    ) -> DocCacheEntry:
        """Atomically persist ``tensors`` (+ str→str ``metadata``) under ``key``, then enforce the quota."""
        try:
            validate_key(key)
        except DocCacheSecurityError:
            self._reject("invalid_key", None)
            raise
        user_meta = _validate_metadata(metadata)
        for k in user_meta:
            if k.startswith(_RESERVED_META_PREFIX) and k != _PROMPT_CACHE_META:
                raise DocCacheError(f"metadata key {k!r} uses reserved prefix {_RESERVED_META_PREFIX!r}")
        meta = dict(user_meta)
        meta.update(
            {
                "fermat.format": _FORMAT_NAME,
                "fermat.format_version": _FORMAT_VERSION,
                "fermat.key": key,
                "fermat.created_at": f"{time.time():.6f}",
            }
        )
        chunks = list(write_safetensors_bytes(tensors, meta))
        total = sum(len(c) for c in chunks)
        if total > self.max_bytes:
            raise DocCacheError(f"entry of {total} bytes exceeds store quota of {self.max_bytes} bytes")

        with self._lock:
            shard = self._shard_dir(key, create=True)
            final = shard / f"{key}{_ENTRY_SUFFIX}"
            try:
                st = os.lstat(final)
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                    self._reject("entry_not_regular_file", key)
                    raise DocCacheSecurityError(f"refusing to overwrite non-regular entry {final}")
            except FileNotFoundError:
                pass
            fd, tmp_name = tempfile.mkstemp(prefix=_TMP_PREFIX, suffix=_ENTRY_SUFFIX, dir=str(shard))
            tmp = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as fh:
                    for c in chunks:
                        fh.write(c)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.chmod(tmp, 0o600)
                os.replace(tmp, final)
                _fsync_dir(shard)
            except BaseException:
                try:
                    os.unlink(tmp)
                except FileNotFoundError:
                    pass
                raise
            self.stats.saves += 1
            self.stats.bytes_written += total
            entry = DocCacheEntry(key=key, path=final, nbytes=total, last_access=time.time())
            self._emit("doc_kv_save", key=key, nbytes=total, n_tensors=len(tensors))
            self.evict(protect=key)
        return entry

    def load(
        self,
        key: str,
        *,
        backend: Backend = "auto",
    ) -> Optional[tuple[dict[str, ArrayLike], dict[str, str]]]:
        """Return ``(tensors, metadata)`` for ``key`` or ``None`` on a miss.

        ``backend="auto"`` yields MLX arrays when ``mlx`` is importable, else NumPy. Corrupt entries are
        quarantined (deleted) and counted as misses; symlinks / invalid keys raise
        :class:`DocCacheSecurityError`.
        """
        t0 = time.perf_counter()
        found = self._checked_entry(key)
        if found is None:
            with self._lock:
                self.stats.misses += 1
            self._emit("doc_kv_miss", key=key)
            return None
        path, _ = found
        resolved_backend = self._resolve_backend(backend)
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(str(path), flags)
        except FileNotFoundError:
            with self._lock:
                self.stats.misses += 1
            self._emit("doc_kv_miss", key=key)
            return None
        except OSError as exc:  # ELOOP when a symlink was swapped in after lstat
            self._reject("open_failed", key)
            raise DocCacheSecurityError(f"refusing to open cache entry {path}: {exc}") from exc
        try:
            fst = os.fstat(fd)
            if not stat.S_ISREG(fst.st_mode):
                self._reject("entry_not_regular_file", key)
                raise DocCacheSecurityError(f"cache entry {path} is not a regular file")
            with os.fdopen(fd, "rb") as fh:
                fd = -1
                data = bytearray(int(fst.st_size))
                n_read = fh.readinto(data)
        finally:
            if fd >= 0:
                os.close(fd)
        try:
            if n_read != len(data):
                raise DocCacheError(f"short read ({n_read} of {len(data)} bytes)")
            tensors, metadata = read_safetensors_bytes(data, backend=resolved_backend)
            if metadata.get("fermat.key") != key or metadata.get("fermat.format") != _FORMAT_NAME:
                raise DocCacheError("entry metadata does not match its content key")
        except DocCacheError as exc:
            with self._lock:
                self.stats.corrupt += 1
                self.stats.misses += 1
            self._emit("doc_kv_corrupt", key=key, error=str(exc))
            self.delete(key)
            return None
        try:
            os.utime(path)  # LRU touch
        except OSError:
            pass
        dt_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            s = self.stats
            s.hits += 1
            s.bytes_read += len(data)
            s.last_load_ms = dt_ms
            s.total_load_ms += dt_ms
            s.max_load_ms = max(s.max_load_ms, dt_ms)
            s.recent_load_ms.append(dt_ms)
            if len(s.recent_load_ms) > 256:
                del s.recent_load_ms[: len(s.recent_load_ms) - 256]
            within = dt_ms <= s.reopen_budget_ms
            if not within:
                s.budget_misses += 1
        self._emit("doc_kv_hit", key=key, nbytes=len(data), load_ms=round(dt_ms, 3), within_reopen_budget=within)
        return tensors, metadata

    @staticmethod
    def _resolve_backend(backend: Backend) -> Literal["numpy", "mlx"]:
        if backend not in ("auto", "numpy", "mlx"):
            raise ValueError(f"backend must be 'auto', 'numpy' or 'mlx', got {backend!r}")
        if backend != "auto":
            return backend
        import importlib.util

        return "mlx" if importlib.util.find_spec("mlx") is not None else "numpy"

    def save_prompt_cache(
        self,
        key: str,
        cache: Sequence[Any],
        metadata: Optional[Mapping[str, str]] = None,
        *,
        flush_residual: bool = False,
    ) -> DocCacheEntry:
        """Snapshot a per-layer prompt cache (see :func:`snapshot_prompt_cache`) and :meth:`save` it."""
        tensors, pc_meta = snapshot_prompt_cache(cache, flush_residual=flush_residual)
        merged = dict(_validate_metadata(metadata))
        merged.update(pc_meta)
        return self.save(key, tensors, merged)

    def load_prompt_cache(
        self,
        key: str,
        *,
        backend: Literal["auto", "mlx", "numpy"] = "auto",
        fermat_factory: Optional[Callable[[str, Mapping[str, Any]], Any]] = None,
        mlx_lm_resolver: Optional[Callable[[str], Any]] = None,
    ) -> Optional[list[Any]]:
        """Load and rebuild a prompt cache saved by :meth:`save_prompt_cache` (``None`` on a miss)."""
        resolved = self._resolve_backend(backend)
        got = self.load(key, backend=resolved)
        if got is None:
            return None
        tensors, metadata = got
        return restore_prompt_cache(
            tensors, metadata, backend=resolved, fermat_factory=fermat_factory, mlx_lm_resolver=mlx_lm_resolver
        )

    def load_shared_prefix_cache(
        self,
        key: str,
        *,
        batch_size: int = 1,
        model: Optional[Any] = None,
        attach_fused_decode: bool = True,
        flush_residual: bool = False,
        fermat_factory: Optional[Callable[[str, Mapping[str, Any]], Any]] = None,
        mlx_lm_resolver: Optional[Callable[[str], Any]] = None,
    ) -> Optional[list[Any]]:
        """Load a saved ``B=1`` prefix snapshot and wrap it for ``batch_size`` concurrent requests."""
        prefix_cache = self.load_prompt_cache(
            key,
            backend="mlx",
            fermat_factory=fermat_factory,
            mlx_lm_resolver=mlx_lm_resolver,
        )
        if prefix_cache is None:
            return None
        from fermat.mlx_plugin import make_shared_prefix_cache  # lazy

        return make_shared_prefix_cache(
            prefix_cache,
            batch_size=int(batch_size),
            model=model,
            attach_fused_decode=attach_fused_decode,
            flush_residual=flush_residual,
        )

    def split_prompt_cache(
        self,
        src_key: str,
        split_index: int,
        *,
        left_key: Optional[str] = None,
        right_key: Optional[str] = None,
        flush_residual: bool = True,
        metadata: Optional[Mapping[str, str]] = None,
        delete_source: bool = False,
        fermat_factory: Optional[Callable[[str, Mapping[str, Any]], Any]] = None,
    ) -> tuple[list[Any], list[Any]]:
        """Load stored pure-KIVI snapshot ``src_key``, split at ``split_index``, and persist branches.

        Enables Sparse MoE and dense KIVI radix branches (``OLMoE``, ``Qwen3-30B-A3B``, ``Qwen2.5``)
        to split an already-persisted `.safetensors` prefix snapshot directly on disk without loading
        full model weights.
        """
        src_cache = self.load_prompt_cache(src_key, backend="mlx", fermat_factory=fermat_factory)
        if src_cache is None:
            raise DocCacheError(f"prompt cache entry not found for key {src_key!r}")
        left_layers, right_layers = split_prompt_cache(src_cache, split_index, flush_residual=flush_residual)
        del src_cache
        if left_key is not None:
            self.save_prompt_cache(left_key, left_layers, metadata=metadata, flush_residual=flush_residual)
        if right_key is not None:
            self.save_prompt_cache(right_key, right_layers, metadata=metadata, flush_residual=flush_residual)
        if delete_source:
            self.delete(src_key)
        return left_layers, right_layers

    def delete(self, key: str) -> bool:
        """Remove ``key``; returns ``True`` if an entry was deleted."""
        with self._lock:
            found = self._checked_entry(key)
            if found is None:
                return False
            path, _ = found
            try:
                os.unlink(path)
            except FileNotFoundError:
                return False
            self._emit("doc_kv_delete", key=key)
            return True

    def entries(self) -> list[DocCacheEntry]:
        """All regular, well-named entries (symlinks and foreign files are ignored), oldest access first."""
        out: list[DocCacheEntry] = []
        try:
            shards = list(os.scandir(self._root))
        except FileNotFoundError:
            return out
        for sh in shards:
            if not _SHARD_NAME.fullmatch(sh.name) or not sh.is_dir(follow_symlinks=False):
                continue
            try:
                files = list(os.scandir(sh.path))
            except OSError:
                continue
            for f in files:
                m = _ENTRY_NAME.fullmatch(f.name)
                if m is None or m.group(1)[:2] != sh.name or not f.is_file(follow_symlinks=False):
                    continue
                try:
                    st = f.stat(follow_symlinks=False)
                except OSError:
                    continue
                out.append(DocCacheEntry(key=m.group(1), path=Path(f.path), nbytes=int(st.st_size), last_access=st.st_mtime))
        out.sort(key=lambda e: (e.last_access, e.key))
        return out

    def total_bytes(self) -> int:
        return sum(e.nbytes for e in self.entries())

    def evict(self, *, target_bytes: Optional[int] = None, protect: Optional[str] = None) -> list[str]:
        """Evict least-recently-used entries until under ``target_bytes`` (default quota) and ``max_entries``."""
        limit = self.max_bytes if target_bytes is None else int(target_bytes)
        evicted: list[str] = []
        with self._lock:
            entries = self.entries()
            total = sum(e.nbytes for e in entries)
            count = len(entries)
            for e in entries:
                over_bytes = total > limit
                over_count = self.max_entries is not None and count > self.max_entries
                if not (over_bytes or over_count):
                    break
                if e.key == protect:
                    continue
                try:
                    os.unlink(e.path)
                except FileNotFoundError:
                    pass
                total -= e.nbytes
                count -= 1
                evicted.append(e.key)
                self.stats.evictions += 1
                self.stats.bytes_evicted += e.nbytes
                self._emit("doc_kv_evict", key=e.key, nbytes=e.nbytes)
        return evicted

    def clear(self) -> int:
        """Delete every entry; returns the number removed."""
        n = 0
        with self._lock:
            for e in self.entries():
                try:
                    os.unlink(e.path)
                    n += 1
                except FileNotFoundError:
                    pass
        return n

    def _sweep_stale_tmp(self) -> None:
        now = time.time()
        try:
            shards = list(os.scandir(self._root))
        except OSError:
            return
        for sh in shards:
            if not _SHARD_NAME.fullmatch(sh.name) or not sh.is_dir(follow_symlinks=False):
                continue
            try:
                for f in os.scandir(sh.path):
                    if f.name.startswith(_TMP_PREFIX) and f.is_file(follow_symlinks=False):
                        try:
                            if now - f.stat(follow_symlinks=False).st_mtime > _STALE_TMP_SECONDS:
                                os.unlink(f.path)
                        except OSError:
                            pass
            except OSError:
                continue
