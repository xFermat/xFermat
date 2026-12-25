"""Granular `.fermat-moe` Per-Expert Streaming, Hot-Expert Metal LRU Pool & 2.5-3-Bit Hadamard Compression.

Designed for memory-constrained Unified Memory Macs (e.g., 8 GB M2, strict < 2.50 GiB active Metal
working set) running large Sparse MoE models such as Qwen3.5-35B-A3B / Qwen4-35B-A3B (40L, 256
experts, 8 active) and Qwen3-30B-A3B without macOS swap thrashing:

1. Aligned ``.fermat-moe`` per-expert disk format (4,096-byte page alignment, CRC32 integrity,
   ``os.pread`` with macOS ``F_NOCACHE`` or bounded ``mmap`` + ``MADV_DONTNEED``).
2. Deterministic seeded Walsh-Hadamard incoherent 2.5-bit (salient 50% 3-bit / 50% 2-bit with
   compact 1-bit/group bitmask = 2.629 bpw @ gs=256) & 3.0-bit uniform expert weight packing
   (zero rotation-matrix storage overhead, ~65-80% more hot experts resident than Q4).
3. Direct binary ``.safetensors`` parser & streaming ``.fermat-moe`` builder supporting single-file
   and sharded checkpoints, ``BF16``/``F16``/``F32``/MLX affine ``QuantizedSwitchLinear`` slices, and
   idempotent ``(C, 1, K)`` <-> ``(C, K, 1)`` ``ple.conv1d.weight`` layout normalization.
4. Thread-safe byte-bounded ``HotExpertLRUCache`` (supporting both CPU packed payloads and compact
   Metal ``mx.array`` buffers at 2.63-3.25 bpw) with router-frequency hot pinning, async
   ``ThreadPoolExecutor`` layer-ahead ``ExpertPrefetcher``, and fused Metal 2.5/3/4-bit GEMV &
   ``StreamingSwitchGLU`` execution.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
import copy
from dataclasses import asdict, dataclass, field
import fcntl
import gc
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable, Literal, Mapping, Optional, Sequence
import weakref
import zlib

import numpy as np

_FERMAT_MOE_MAGIC = b"FMTE"
_FERMAT_MOE_VERSION = 1
_HEADER_STRUCT = struct.Struct("<4sIIIIQQI")  # magic, ver, align, n_layers, n_experts, toc_off, toc_len, hdr_crc
_PACKED_BIN_MAGIC = b"\xfeFM1"
_PACKED_BIN_STRUCT = struct.Struct("<4sIIIIIIIIII")
_PAGE_ALIGN = 4096
_SUPPORTED_BITS = (2.0, 2.5, 3.0, 4.0)
_PROJ_ORDER = ("gate_proj", "up_proj", "down_proj")
_MAX_SAFETENSORS_HEADER_BYTES = 128 * 1024 * 1024

_SAFETENSORS_DTYPE_INFO: dict[str, tuple[Optional[np.dtype], int]] = {
    "BOOL": (np.dtype("bool"), 1),
    "U8": (np.dtype("<u1"), 1),
    "I8": (np.dtype("<i1"), 1),
    "U16": (np.dtype("<u2"), 2),
    "I16": (np.dtype("<i2"), 2),
    "F16": (np.dtype("<f2"), 2),
    "BF16": (None, 2),
    "U32": (np.dtype("<u4"), 4),
    "I32": (np.dtype("<i4"), 4),
    "F32": (np.dtype("<f4"), 4),
    "U64": (np.dtype("<u8"), 8),
    "I64": (np.dtype("<i8"), 8),
    "F64": (np.dtype("<f8"), 8),
}

_METAL_SIGN_CACHE: OrderedDict[tuple[int, int], Any] = OrderedDict()
_METAL_SHAPE3_CACHE: OrderedDict[tuple[int, int, int], Any] = OrderedDict()
_METAL_SIGN_LOCK = threading.Lock()
_METAL_SIGN_CACHE_MAX = 2048
_METAL_GEMV_KERNEL_CACHE: dict[tuple[int, int, int], Any] = {}
_METAL_GATE_UP_KERNEL_CACHE: dict[tuple[int, int, int], Any] = {}
_METAL_DEQUANT_KERNEL_CACHE: dict[tuple[int, int], Any] = {}
_METAL_ZERO_U8_CACHE: Optional[Any] = None
_METAL_ZERO_U32_CACHE: Optional[Any] = None
_STRUCTURED_FAST_FNS: Optional[tuple[Any, Any]] = None
_HC_LOOKAHEAD_HOOKS: dict[int, tuple[weakref.ref[Any], Any, Any, Any, int]] = {}
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint32)


class MoEStreamingCancelled(RuntimeError):
    """Raised when an active `.fermat-moe` prefill or decode step is aborted via `cancel_event`."""


@dataclass(frozen=True)
class MoEArchitectureSpec:
    """Sparse MoE architecture metadata used for sizing & streaming planning."""

    name: str
    n_layers: int
    n_routed_experts: int
    n_experts_per_tok: int
    hidden_size: int
    moe_intermediate_size: int
    backbone_weights_gb: float = 1.25
    n_attn_layers: int = 10
    n_kv_heads: int = 2
    head_dim: int = 128

    @property
    def params_per_expert(self) -> int:
        return 3 * int(self.hidden_size) * int(self.moe_intermediate_size)


KNOWN_MOE_SPECS: dict[str, MoEArchitectureSpec] = {
    "Qwen3.5-35B-A3B": MoEArchitectureSpec(
        name="Qwen3.5-35B-A3B",
        n_layers=40,
        n_routed_experts=256,
        n_experts_per_tok=8,
        hidden_size=2048,
        moe_intermediate_size=512,
        backbone_weights_gb=1.15,
        n_attn_layers=10,
        n_kv_heads=2,
        head_dim=256,
    ),
    "Qwen4-35B-A3B": MoEArchitectureSpec(
        name="Qwen4-35B-A3B",
        n_layers=40,
        n_routed_experts=256,
        n_experts_per_tok=8,
        hidden_size=2048,
        moe_intermediate_size=512,
        backbone_weights_gb=1.15,
        n_attn_layers=10,
        n_kv_heads=2,
        head_dim=256,
    ),
    "Qwen3-30B-A3B": MoEArchitectureSpec(
        name="Qwen3-30B-A3B",
        n_layers=48,
        n_routed_experts=128,
        n_experts_per_tok=8,
        hidden_size=2048,
        moe_intermediate_size=768,
        backbone_weights_gb=1.20,
        n_attn_layers=48,
        n_kv_heads=4,
        head_dim=128,
    ),
    "OLMoE-1B-7B": MoEArchitectureSpec(
        name="OLMoE-1B-7B",
        n_layers=16,
        n_routed_experts=64,
        n_experts_per_tok=8,
        hidden_size=2048,
        moe_intermediate_size=1024,
        backbone_weights_gb=0.55,
        n_attn_layers=16,
        n_kv_heads=16,
        head_dim=128,
    ),
}


def _resolve_arch(spec: str | MoEArchitectureSpec) -> MoEArchitectureSpec:
    if isinstance(spec, str):
        if spec not in KNOWN_MOE_SPECS:
            raise ValueError(f"Unknown MoE spec {spec!r}; known: {tuple(KNOWN_MOE_SPECS)}")
        return KNOWN_MOE_SPECS[spec]
    return spec


def estimate_moe_streaming_budget(
    spec: str | MoEArchitectureSpec,
    *,
    max_expert_cache_mb: float = 640.0,
    bits: float = 2.5,
    group_size: int = 128,
    kv_cache_mb: float = 180.0,
    runtime_overhead_mb: float = 220.0,
) -> dict[str, Any]:
    """Compute resident hot-expert capacity, compression ratio vs Q4, and working-set headroom."""
    arch = _resolve_arch(spec)
    if float(bits) not in _SUPPORTED_BITS:
        raise ValueError(f"Unsupported bits={bits}; expected one of {_SUPPORTED_BITS}")
    if int(group_size) < 32 or (int(group_size) & (int(group_size) - 1)) != 0:
        raise ValueError(f"group_size must be a power of 2 >= 32, got {group_size}")

    # Q4 reference (4-bit weight + fp16 scale + fp16 min per 64 weights = 4.50 bpw)
    bpw_q4 = 4.50
    # 2.5-bit Hadamard: 50% salient groups at 3b + 50% at 2b + fp16 scale/min + 1-bit group bitmask
    # -> 2.5 + 33/group_size (2.629 bpw @ gs=256, 2.758 bpw @ gs=128).
    # 3.0-bit / 4.0-bit uniform Hadamard: bits + 32/group_size (3.125/3.250 bpw).
    meta_bits = 33.0 if float(bits) == 2.5 else 32.0
    bpw_hadamard = float(bits) + meta_bits / float(group_size)

    params_one = arch.params_per_expert
    total_experts = arch.n_layers * arch.n_routed_experts
    one_q4_bytes = int(math.ceil(params_one * bpw_q4 / 8.0))
    one_had_bytes = int(math.ceil(params_one * bpw_hadamard / 8.0))
    one_had_aligned = ((one_had_bytes + _PAGE_ALIGN - 1) // _PAGE_ALIGN) * _PAGE_ALIGN

    cap_bytes = int(max(float(max_expert_cache_mb), 1.0) * (1024**2))
    hot_cap_q4 = cap_bytes // max(one_q4_bytes, 1)
    hot_cap_had = cap_bytes // max(one_had_bytes, 1)
    gain_pct = round(((float(hot_cap_had) / max(float(hot_cap_q4), 1.0)) - 1.0) * 100.0, 2)

    active_mb_per_layer_had = round((arch.n_experts_per_tok * one_had_bytes) / (1024**2), 3)
    active_mb_per_layer_q4 = round((arch.n_experts_per_tok * one_q4_bytes) / (1024**2), 3)
    peak_gpu_gb = round(
        arch.backbone_weights_gb + (float(max_expert_cache_mb) + float(kv_cache_mb) + float(runtime_overhead_mb)) / 1024.0,
        3,
    )

    return {
        "model": arch.name,
        "n_layers": arch.n_layers,
        "n_routed_experts": arch.n_routed_experts,
        "total_experts": total_experts,
        "experts_per_token": arch.n_experts_per_tok,
        "bits": float(bits),
        "group_size": int(group_size),
        "effective_bpw_hadamard": round(bpw_hadamard, 4),
        "effective_bpw_q4_ref": bpw_q4,
        "expert_mb_q4": round(one_q4_bytes / (1024**2), 4),
        "expert_mb_hadamard": round(one_had_bytes / (1024**2), 4),
        "disk_archive_gb_q4": round((total_experts * one_q4_bytes) / (1024**3), 3),
        "disk_archive_gb_hadamard": round((total_experts * one_had_aligned) / (1024**3), 3),
        "max_expert_cache_mb": float(max_expert_cache_mb),
        "hot_experts_capacity_q4": int(hot_cap_q4),
        "hot_experts_capacity_hadamard": int(hot_cap_had),
        "hot_experts_capacity_gain_pct": gain_pct,
        "active_experts_mb_per_layer_q4": active_mb_per_layer_q4,
        "active_experts_mb_per_layer_hadamard": active_mb_per_layer_had,
        "estimated_working_set_gb": peak_gpu_gb,
        "fits_8gb_m2_budget_2_5gb": bool(peak_gpu_gb < 2.50),
    }


_MAC_PROFILE_CAPS_GB: dict[int, float] = {
    8: 2.45,
    16: 10.50,
    24: 18.00,
    32: 24.50,
    64: 50.00,
}

_KV_PRESET_BPW: dict[str, float] = {
    "ultra_1_85b": 1.85,
    "balanced_3_16b": 3.16,
    "high_3_48b": 3.48,
}


def estimate_moe_mac_profiles(
    spec: str | MoEArchitectureSpec = "Qwen4-35B-A3B",
    *,
    profile_rams_gb: Sequence[int] = (8, 16, 24, 32),
    kv_context: int = 16384,
    kv_preset: str = "balanced_3_16b",
    bits_list: Sequence[float] = (2.5, 3.0),
    group_size: int = 256,
) -> dict[str, Any]:
    """Compare Q4 vs 2.5-3-bit Hadamard hot-expert capacity across 8/16/24/32 GB Apple Silicon Macs."""
    arch = _resolve_arch(spec)
    if kv_preset not in _KV_PRESET_BPW:
        raise ValueError(f"Unknown kv_preset={kv_preset!r}; expected one of {tuple(_KV_PRESET_BPW)}")
    kv_bpw = _KV_PRESET_BPW[kv_preset]
    kv_bytes = (2 * arch.n_attn_layers * arch.n_kv_heads * arch.head_dim * int(kv_context) * kv_bpw) / 8.0
    kv_mb = round(kv_bytes / (1024**2), 2)
    fp16_kv_mb = round((2 * arch.n_attn_layers * arch.n_kv_heads * arch.head_dim * int(kv_context) * 16.0) / (8.0 * 1024**2), 2)
    runtime_mb = 220.0

    profiles: dict[str, Any] = {}
    for ram in profile_rams_gb:
        ram_i = int(ram)
        ws_cap_gb = _MAC_PROFILE_CAPS_GB.get(ram_i, round(ram_i * 0.72, 2))
        avail_expert_mb = max(64.0, (ws_cap_gb - arch.backbone_weights_gb) * 1024.0 - kv_mb - runtime_mb)
        # Keep 8 GB M2 strictly below 2.50 GiB working set; cap cache cleanly at full archive size on larger Macs
        full_q4_mb = arch.n_layers * arch.n_routed_experts * arch.params_per_expert * 4.5 / (8.0 * 1024**2)
        pool_mb = round(min(avail_expert_mb, full_q4_mb), 1)

        by_bits: dict[str, Any] = {}
        for b in bits_list:
            est = estimate_moe_streaming_budget(
                arch,
                max_expert_cache_mb=pool_mb,
                bits=float(b),
                group_size=group_size,
                kv_cache_mb=kv_mb,
                runtime_overhead_mb=runtime_mb,
            )
            by_bits[f"{b:.1f}bit"] = {
                "effective_bpw_hadamard": est["effective_bpw_hadamard"],
                "effective_bpw_q4_ref": est["effective_bpw_q4_ref"],
                "hot_experts_capacity_q4": est["hot_experts_capacity_q4"],
                "hot_experts_capacity_hadamard": est["hot_experts_capacity_hadamard"],
                "hot_experts_capacity_gain_pct": est["hot_experts_capacity_gain_pct"],
                "resident_pct_q4": round(min(100.0, 100.0 * est["hot_experts_capacity_q4"] / max(est["total_experts"], 1)), 2),
                "resident_pct_hadamard": round(
                    min(100.0, 100.0 * est["hot_experts_capacity_hadamard"] / max(est["total_experts"], 1)), 2
                ),
                "estimated_working_set_gb": est["estimated_working_set_gb"],
                "fits_profile_cap": bool(est["estimated_working_set_gb"] <= ws_cap_gb),
            }
        profiles[f"{ram_i}GB"] = {
            "ram_gb": ram_i,
            "working_set_cap_gb": ws_cap_gb,
            "expert_pool_mb": pool_mb,
            "kv_cache_mb": kv_mb,
            "kv_cache_fp16_mb": fp16_kv_mb,
            "quant_modes": by_bits,
        }

    return {
        "model": arch.name,
        "total_experts": arch.n_layers * arch.n_routed_experts,
        "kv_context": int(kv_context),
        "kv_preset": kv_preset,
        "kv_cache_mb": kv_mb,
        "kv_cache_fp16_mb": fp16_kv_mb,
        "group_size": int(group_size),
        "profiles": profiles,
    }


def _choose_block_dim(cols: int) -> int:
    """Largest power of 2 dividing `cols` up to 256 (minimum 32)."""
    for d in (256, 128, 64, 32):
        if cols % d == 0:
            return d
    raise ValueError(f"Dimension {cols} must be divisible by at least 32 for fast Hadamard transform")


def _rademacher_signs(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    return ((rng.integers(0, 2, size=(int(dim),), dtype=np.int64) << 1) - 1).astype(np.float32)


def _fwht_blocks(x: np.ndarray, block_dim: int) -> np.ndarray:
    """Orthonormal Walsh-Hadamard transform along the last axis in blocks of `block_dim`."""
    orig_shape = x.shape
    rows = int(np.prod(orig_shape[:-1])) if len(orig_shape) > 1 else 1
    cols = int(orig_shape[-1])
    if cols % block_dim != 0:
        raise ValueError(f"cols={cols} not divisible by block_dim={block_dim}")
    y = np.ascontiguousarray(x.astype(np.float32, copy=False)).reshape(rows * (cols // block_dim), block_dim).copy()
    h = 1
    while h < block_dim:
        y = y.reshape(-1, block_dim // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :]
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, block_dim)
        h *= 2
    y *= np.float32(1.0 / math.sqrt(float(block_dim)))
    return y.reshape(orig_shape)


def _pack_bits(q: np.ndarray, bits: int) -> bytes:
    """Pack integer array of shape `(n_groups, group_size)` with values in `[0, (1<<bits)-1]` cleanly."""
    flat = np.ascontiguousarray(q.astype(np.uint8, copy=False).reshape(-1))
    if bits == 4:
        if flat.size % 2 != 0:
            flat = np.pad(flat, (0, 1))
        lo = flat[0::2] & 0x0F
        hi = (flat[1::2] & 0x0F) << 4
        return (lo | hi).astype(np.uint8).tobytes()
    if bits == 2:
        rem = (-flat.size) % 4
        if rem:
            flat = np.pad(flat, (0, rem))
        p = (
            (flat[0::4] & 0x03)
            | ((flat[1::4] & 0x03) << 2)
            | ((flat[2::4] & 0x03) << 4)
            | ((flat[3::4] & 0x03) << 6)
        )
        return p.astype(np.uint8).tobytes()
    if bits == 3:
        rem = (-flat.size) % 8
        if rem:
            flat = np.pad(flat, (0, rem))
        v = flat.reshape(-1, 8).astype(np.uint32)
        word = (
            (v[:, 0] & 0x7)
            | ((v[:, 1] & 0x7) << 3)
            | ((v[:, 2] & 0x7) << 6)
            | ((v[:, 3] & 0x7) << 9)
            | ((v[:, 4] & 0x7) << 12)
            | ((v[:, 5] & 0x7) << 15)
            | ((v[:, 6] & 0x7) << 18)
            | ((v[:, 7] & 0x7) << 21)
        )
        b0 = (word & 0xFF).astype(np.uint8)
        b1 = ((word >> 8) & 0xFF).astype(np.uint8)
        b2 = ((word >> 16) & 0xFF).astype(np.uint8)
        return np.stack([b0, b1, b2], axis=1).reshape(-1).tobytes()
    raise ValueError(f"Unsupported pack bitwidth: {bits}")


def _unpack_bits(raw: bytes | memoryview, count: int, bits: int) -> np.ndarray:
    if count == 0:
        return np.empty(0, dtype=np.uint8)
    buf = np.frombuffer(raw, dtype=np.uint8)
    if bits == 4:
        out = np.empty(buf.size * 2, dtype=np.uint8)
        out[0::2] = buf & 0x0F
        out[1::2] = (buf >> 4) & 0x0F
        return out[:count]
    if bits == 2:
        out = np.empty(buf.size * 4, dtype=np.uint8)
        out[0::4] = buf & 0x03
        out[1::4] = (buf >> 2) & 0x03
        out[2::4] = (buf >> 4) & 0x03
        out[3::4] = (buf >> 6) & 0x03
        return out[:count]
    if bits == 3:
        triples = buf.reshape(-1, 3).astype(np.uint32)
        word = triples[:, 0] | (triples[:, 1] << 8) | (triples[:, 2] << 16)
        out = np.empty((triples.shape[0], 8), dtype=np.uint8)
        for shift_idx in range(8):
            out[:, shift_idx] = ((word >> (3 * shift_idx)) & 0x7).astype(np.uint8)
        return out.reshape(-1)[:count]
    raise ValueError(f"Unsupported unpack bitwidth: {bits}")


def _pack_group_bitmask(is_hi: np.ndarray) -> bytes:
    bits = np.ascontiguousarray(is_hi.astype(np.uint8, copy=False).reshape(-1))
    return np.packbits(bits, bitorder="little").tobytes()


def _unpack_group_bitmask(bitmask: bytes, n_groups: int) -> np.ndarray:
    if not bitmask or n_groups <= 0:
        return np.zeros(n_groups, dtype=bool)
    raw = np.frombuffer(bitmask, dtype=np.uint8)
    return np.unpackbits(raw, bitorder="little")[:n_groups].astype(bool)


def _build_hi_mask_and_prefix(hi_bitmask: bytes, n_groups_total: int) -> tuple[np.ndarray, np.ndarray]:
    n_grp = int(n_groups_total)
    n_words = (n_grp + 31) // 32
    if n_words <= 0:
        z = np.zeros(0, dtype=np.uint32)
        return z, z
    padded_bytes = np.zeros(n_words * 4, dtype=np.uint8)
    if hi_bitmask:
        src_bytes = np.frombuffer(hi_bitmask, dtype=np.uint8)
        copy_len = min(len(src_bytes), (n_grp + 7) // 8, len(padded_bytes))
        padded_bytes[:copy_len] = src_bytes[:copy_len]
    words_view = padded_bytes.view("<u4").reshape(-1)
    rem = n_grp & 31
    if rem:
        words_view[-1] &= np.uint32((1 << rem) - 1)
    counts = _POPCOUNT_LUT[padded_bytes].reshape(n_words, 4).sum(axis=1, dtype=np.uint32)
    prefix = np.zeros(n_words, dtype=np.uint32)
    if n_words > 1:
        prefix[1:] = np.cumsum(counts[:-1], dtype=np.uint32)
    return np.ascontiguousarray(words_view, dtype=np.uint32).copy(), prefix


@dataclass(frozen=True)
class PackedHadamardMatrix:
    """Packed 2.5/3/4-bit Hadamard weight matrix payload using compact 1-bit group bitmask."""

    shape: tuple[int, int]
    bits: float
    group_size: int
    block_dim: int
    seed: int
    n_groups_total: int
    hi_bitmask: bytes  # 1-bit per group (little-endian bitorder) for bits==2.5, empty for 3.0/4.0
    scales: np.ndarray  # float16 shape (n_groups_total,)
    mins: np.ndarray  # float16 shape (n_groups_total,)
    hi_packed: bytes
    lo_packed: bytes
    hi_mask_u32: Optional[np.ndarray] = None
    prefix_hi: Optional[np.ndarray] = None

    @property
    def hi_indices(self) -> np.ndarray:
        if not self.hi_bitmask:
            return np.empty(0, dtype=np.uint32)
        return np.flatnonzero(_unpack_group_bitmask(self.hi_bitmask, self.n_groups_total)).astype(np.uint32)

    @property
    def lo_indices(self) -> np.ndarray:
        if not self.hi_bitmask:
            return np.empty(0, dtype=np.uint32)
        return np.flatnonzero(~_unpack_group_bitmask(self.hi_bitmask, self.n_groups_total)).astype(np.uint32)

    @property
    def nbytes(self) -> int:
        return (
            len(self.hi_bitmask)
            + int(self.scales.nbytes)
            + int(self.mins.nbytes)
            + len(self.hi_packed)
            + len(self.lo_packed)
        )


def _quant_groups_mse_opt(
    groups: np.ndarray,
    *,
    bits: int,
    shrink_grid: Sequence[float] = (1.0, 0.93, 0.86, 0.79, 0.72, 0.65, 0.58, 0.50),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select MSE-optimal per-group affine range `(mins_f16, scales_f16, q_uint8)` with zero-point refinement."""
    q_max = float((1 << int(bits)) - 1)
    q_int = int(q_max)
    g_min = groups.min(axis=1)
    g_max = groups.max(axis=1)
    mean = 0.5 * (g_min + g_max)
    half = 0.5 * (g_max - g_min)

    best_err = np.full(groups.shape[0], np.inf, dtype=np.float32)
    best_min = g_min.astype(np.float16)
    best_scale = np.ones(groups.shape[0], dtype=np.float16)
    best_q = np.zeros_like(groups, dtype=np.uint8)

    for shrink in shrink_grid:
        lo = (mean - shrink * half).astype(np.float16)
        hi = (mean + shrink * half).astype(np.float16)
        lo_f = lo.astype(np.float32)
        sc = (np.maximum(hi.astype(np.float32) - lo_f, 1e-8) / q_max).astype(np.float16)
        sc_f = np.maximum(sc.astype(np.float32), 1e-8)
        q = np.clip(np.rint((groups - lo_f[:, None]) / sc_f[:, None]), 0, q_int).astype(np.uint8)

        # 1-step mean-shift zero-point refinement (zero extra storage bits, lower MSE)
        lo_ref = np.mean(groups - q.astype(np.float32) * sc_f[:, None], axis=1).astype(np.float16)
        lo_rf = lo_ref.astype(np.float32)
        q_ref = np.clip(np.rint((groups - lo_rf[:, None]) / sc_f[:, None]), 0, q_int).astype(np.uint8)
        rec = q_ref.astype(np.float32) * sc_f[:, None] + lo_rf[:, None]
        err = np.sum((rec - groups) ** 2, axis=1)

        mask = err < best_err
        best_err = np.where(mask, err, best_err)
        best_min = np.where(mask, lo_ref, best_min)
        best_scale = np.where(mask, sc, best_scale)
        best_q = np.where(mask[:, None], q_ref, best_q)
    return best_min, best_scale, best_q


def quantize_weight_hadamard(
    weight: np.ndarray,
    *,
    bits: float = 2.5,
    group_size: int = 128,
    seed: int = 1337,
    salient_fraction: float = 0.50,
) -> PackedHadamardMatrix:
    """Compress a 2D expert projection weight via seeded RHT + mixed 2.5-bit (50% 3b + 50% 2b) or uniform 3/4-bit."""
    if float(bits) not in _SUPPORTED_BITS:
        raise ValueError(f"Unsupported bits={bits}; expected one of {_SUPPORTED_BITS}")
    w = np.ascontiguousarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {w.shape}")
    out_dim, in_dim = w.shape
    if in_dim % int(group_size) != 0:
        raise ValueError(f"in_dim={in_dim} must be divisible by group_size={group_size}")

    block_dim = _choose_block_dim(in_dim)
    signs = _rademacher_signs(in_dim, seed)
    w_rot = _fwht_blocks(w * signs[None, :], block_dim)

    groups = w_rot.reshape(-1, int(group_size))
    n_groups = groups.shape[0]

    if float(bits) == 2.5:
        g_var = np.var(groups, axis=1)
        n_hi = max(1, min(n_groups - 1, int(round(n_groups * float(salient_fraction)))))
        order = np.argsort(g_var, kind="mergesort")
        hi_idx = np.sort(order[n_groups - n_hi :]).astype(np.uint32)
        is_hi = np.zeros(n_groups, dtype=bool)
        is_hi[hi_idx] = True
        lo_idx = np.flatnonzero(~is_hi).astype(np.uint32)

        scales = np.empty(n_groups, dtype=np.float16)
        mins = np.empty(n_groups, dtype=np.float16)

        hi_min, hi_scale, hi_q = _quant_groups_mse_opt(groups[hi_idx], bits=3)
        scales[hi_idx] = hi_scale
        mins[hi_idx] = hi_min

        lo_min, lo_scale, lo_q = _quant_groups_mse_opt(groups[lo_idx], bits=2)
        scales[lo_idx] = lo_scale
        mins[lo_idx] = lo_min

        return PackedHadamardMatrix(
            shape=(out_dim, in_dim),
            bits=2.5,
            group_size=int(group_size),
            block_dim=block_dim,
            seed=int(seed),
            n_groups_total=n_groups,
            hi_bitmask=_pack_group_bitmask(is_hi),
            scales=scales,
            mins=mins,
            hi_packed=_pack_bits(hi_q, 3),
            lo_packed=_pack_bits(lo_q, 2),
        )

    int_bits = int(round(float(bits)))
    mins_f16, scales_f16, q = _quant_groups_mse_opt(groups, bits=int_bits)
    return PackedHadamardMatrix(
        shape=(out_dim, in_dim),
        bits=float(int_bits),
        group_size=int(group_size),
        block_dim=block_dim,
        seed=int(seed),
        n_groups_total=n_groups,
        hi_bitmask=b"",
        scales=scales_f16,
        mins=mins_f16,
        hi_packed=_pack_bits(q, int_bits),
        lo_packed=b"",
    )


def dequantize_weight_hadamard(packed: PackedHadamardMatrix, *, dtype: np.dtype = np.float16) -> np.ndarray:
    """Dequantize and inverse-rotate a ``PackedHadamardMatrix`` back into weight space."""
    gs = packed.group_size
    n_groups = packed.n_groups_total
    groups = np.empty((n_groups, gs), dtype=np.float32)

    scales_f = packed.scales.astype(np.float32)
    mins_f = packed.mins.astype(np.float32)

    if packed.bits == 2.5:
        is_hi = _unpack_group_bitmask(packed.hi_bitmask, n_groups)
        hi_idx = np.flatnonzero(is_hi)
        lo_idx = np.flatnonzero(~is_hi)
        if hi_idx.size > 0:
            hi_q = _unpack_bits(packed.hi_packed, int(hi_idx.size) * gs, 3).reshape(-1, gs).astype(np.float32)
            groups[hi_idx] = hi_q * scales_f[hi_idx, None] + mins_f[hi_idx, None]
        if lo_idx.size > 0:
            lo_q = _unpack_bits(packed.lo_packed, int(lo_idx.size) * gs, 2).reshape(-1, gs).astype(np.float32)
            groups[lo_idx] = lo_q * scales_f[lo_idx, None] + mins_f[lo_idx, None]
    else:
        int_bits = int(round(packed.bits))
        q = _unpack_bits(packed.hi_packed, n_groups * gs, int_bits).reshape(n_groups, gs).astype(np.float32)
        groups[:] = q * scales_f[:, None] + mins_f[:, None]

    out_dim, in_dim = packed.shape
    w_rot = groups.reshape(out_dim, in_dim)
    w_inv = _fwht_blocks(w_rot, packed.block_dim) * _rademacher_signs(in_dim, packed.seed)[None, :]
    return w_inv.astype(dtype, copy=False)


def _serialize_packed_matrix(p: PackedHadamardMatrix, *, binary_header: bool = True) -> bytes:
    if binary_header:
        hdr = _PACKED_BIN_STRUCT.pack(
            _PACKED_BIN_MAGIC,
            int(p.shape[0]),
            int(p.shape[1]),
            int(round(float(p.bits) * 10.0)),
            int(p.group_size),
            int(p.block_dim),
            int(p.seed) & 0xFFFFFFFF,
            int(p.n_groups_total),
            len(p.hi_bitmask),
            len(p.hi_packed),
            len(p.lo_packed),
        )
        chunks = [
            hdr,
            p.hi_bitmask,
            p.scales.astype("<f2", copy=False).tobytes(),
            p.mins.astype("<f2", copy=False).tobytes(),
            p.hi_packed,
            p.lo_packed,
        ]
        return b"".join(chunks)

    meta = {
        "shape": [int(p.shape[0]), int(p.shape[1])],
        "bits": float(p.bits),
        "group_size": int(p.group_size),
        "block_dim": int(p.block_dim),
        "seed": int(p.seed),
        "n_groups_total": int(p.n_groups_total),
        "bm_len": len(p.hi_bitmask),
        "hi_len": len(p.hi_packed),
        "lo_len": len(p.lo_packed),
    }
    meta_b = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    chunks = [
        struct.pack("<I", len(meta_b)),
        meta_b,
        p.hi_bitmask,
        p.scales.astype("<f2", copy=False).tobytes(),
        p.mins.astype("<f2", copy=False).tobytes(),
        p.hi_packed,
        p.lo_packed,
    ]
    return b"".join(chunks)


def _deserialize_packed_matrix(buf: bytes | memoryview) -> PackedHadamardMatrix:
    mv = memoryview(buf)
    if len(mv) >= _PACKED_BIN_STRUCT.size and bytes(mv[:4]) == _PACKED_BIN_MAGIC:
        (
            _magic,
            out_dim,
            in_dim,
            bits_x10,
            group_size,
            block_dim,
            seed_u32,
            n_grp,
            bm_len,
            hi_len,
            lo_len,
        ) = _PACKED_BIN_STRUCT.unpack_from(mv, 0)
        expected_len = _PACKED_BIN_STRUCT.size + bm_len + (4 * n_grp) + hi_len + lo_len
        if len(mv) == expected_len:
            pos = _PACKED_BIN_STRUCT.size
            hi_bitmask = bytes(mv[pos : pos + bm_len]) if bm_len > 0 else b""
            pos += bm_len
            scales = np.frombuffer(mv[pos : pos + 2 * n_grp], dtype="<f2").copy()
            pos += 2 * n_grp
            mins = np.frombuffer(mv[pos : pos + 2 * n_grp], dtype="<f2").copy()
            pos += 2 * n_grp
            hi_packed = bytes(mv[pos : pos + hi_len]) if hi_len > 0 else b""
            pos += hi_len
            lo_packed = bytes(mv[pos : pos + lo_len]) if lo_len > 0 else b""
            bits_val = float(bits_x10) / 10.0
            hi_mask_u32, prefix_hi = (
                _build_hi_mask_and_prefix(hi_bitmask, n_grp) if bits_val == 2.5 else (None, None)
            )
            return PackedHadamardMatrix(
                shape=(int(out_dim), int(in_dim)),
                bits=bits_val,
                group_size=int(group_size),
                block_dim=int(block_dim),
                seed=int(seed_u32),
                n_groups_total=int(n_grp),
                hi_bitmask=hi_bitmask,
                scales=scales,
                mins=mins,
                hi_packed=hi_packed,
                lo_packed=lo_packed,
                hi_mask_u32=hi_mask_u32,
                prefix_hi=prefix_hi,
            )

    pos = 0
    (meta_len,) = struct.unpack_from("<I", mv, pos)
    pos += 4
    meta = json.loads(bytes(mv[pos : pos + meta_len]).decode("utf-8"))
    pos += meta_len

    n_grp = int(meta["n_groups_total"])
    hi_len = int(meta["hi_len"])
    lo_len = int(meta["lo_len"])

    if "bm_len" in meta:
        bm_len = int(meta["bm_len"])
        hi_bitmask = bytes(mv[pos : pos + bm_len]) if bm_len > 0 else b""
        pos += bm_len
    else:
        n_hi = int(meta.get("n_hi", 0))
        n_lo = int(meta.get("n_lo", 0))
        hi_idx = np.frombuffer(mv[pos : pos + 4 * n_hi], dtype="<u4")
        pos += 4 * n_hi
        pos += 4 * n_lo
        if float(meta["bits"]) == 2.5 and n_hi > 0:
            is_hi = np.zeros(n_grp, dtype=bool)
            is_hi[hi_idx] = True
            hi_bitmask = _pack_group_bitmask(is_hi)
        else:
            hi_bitmask = b""

    scales = np.frombuffer(mv[pos : pos + 2 * n_grp], dtype="<f2").copy()
    pos += 2 * n_grp
    mins = np.frombuffer(mv[pos : pos + 2 * n_grp], dtype="<f2").copy()
    pos += 2 * n_grp
    hi_packed = bytes(mv[pos : pos + hi_len]) if hi_len > 0 else b""
    pos += hi_len
    lo_packed = bytes(mv[pos : pos + lo_len]) if lo_len > 0 else b""

    bits_val = float(meta["bits"])
    hi_mask_u32, prefix_hi = _build_hi_mask_and_prefix(hi_bitmask, n_grp) if bits_val == 2.5 else (None, None)
    return PackedHadamardMatrix(
        shape=(int(meta["shape"][0]), int(meta["shape"][1])),
        bits=bits_val,
        group_size=int(meta["group_size"]),
        block_dim=int(meta["block_dim"]),
        seed=int(meta["seed"]),
        n_groups_total=n_grp,
        hi_bitmask=hi_bitmask,
        scales=scales,
        mins=mins,
        hi_packed=hi_packed,
        lo_packed=lo_packed,
        hi_mask_u32=hi_mask_u32,
        prefix_hi=prefix_hi,
    )


# --------------------------------------------------------------------------------------------------
# Metal GPU Packed Residency & Hadamard 2.5/3/4-bit Kernels
# --------------------------------------------------------------------------------------------------


_MLX_CORE_MOD: Any = None
_MLX_NN_MOD: Any = None
_METAL_AVAILABLE_CACHE: Optional[bool] = None
_EPS_F32_CACHE: Any = None


def _get_mlx_mods() -> tuple[Any, Any]:
    global _MLX_CORE_MOD, _MLX_NN_MOD
    mx_mod = _MLX_CORE_MOD
    nn_mod = _MLX_NN_MOD
    if mx_mod is None or nn_mod is None:
        import mlx.core as mx
        import mlx.nn as nn

        _MLX_CORE_MOD = mx
        _MLX_NN_MOD = nn
        mx_mod, nn_mod = mx, nn
    return mx_mod, nn_mod


def _get_eps_f32() -> Any:
    global _EPS_F32_CACHE
    eps = _EPS_F32_CACHE
    if eps is None:
        mx, _ = _get_mlx_mods()
        eps = mx.array(1e-9, dtype=mx.float32)
        _EPS_F32_CACHE = eps
    return eps


def _use_metal_kernels() -> bool:
    mx, _ = _get_mlx_mods()
    global _METAL_AVAILABLE_CACHE
    avail = _METAL_AVAILABLE_CACHE
    if avail is None:
        avail = bool(getattr(mx.metal, "is_available", lambda: False)())
        _METAL_AVAILABLE_CACHE = avail
    return avail and mx.default_device() == mx.gpu


def _get_rht_signs_mlx(dim: int, seed: int) -> Any:
    import mlx.core as mx

    key = (int(dim), int(seed) & 0xFFFFFFFF)
    with _METAL_SIGN_LOCK:
        arr = _METAL_SIGN_CACHE.get(key)
        if arr is not None:
            _METAL_SIGN_CACHE.move_to_end(key, last=True)
            return arr
    arr_np = _rademacher_signs(key[0], key[1])
    arr_new = mx.array(arr_np)
    with _METAL_SIGN_LOCK:
        existing = _METAL_SIGN_CACHE.get(key)
        if existing is not None:
            _METAL_SIGN_CACHE.move_to_end(key, last=True)
            return existing
        _METAL_SIGN_CACHE[key] = arr_new
        _METAL_SIGN_CACHE.move_to_end(key, last=True)
        while len(_METAL_SIGN_CACHE) > _METAL_SIGN_CACHE_MAX:
            _METAL_SIGN_CACHE.popitem(last=False)
    return arr_new


def _get_metal_shape3(m_rows: int, out_dim: int, in_dim: int) -> Any:
    import mlx.core as mx

    key = (int(m_rows), int(out_dim), int(in_dim))
    with _METAL_SIGN_LOCK:
        arr = _METAL_SHAPE3_CACHE.get(key)
        if arr is not None:
            _METAL_SHAPE3_CACHE.move_to_end(key, last=True)
            return arr
        arr_new = mx.array([key[0], key[1], key[2]], dtype=mx.uint32)
        _METAL_SHAPE3_CACHE[key] = arr_new
        _METAL_SHAPE3_CACHE.move_to_end(key, last=True)
        while len(_METAL_SHAPE3_CACHE) > 256:
            _METAL_SHAPE3_CACHE.popitem(last=False)
        return arr_new


def _get_zero_buffers() -> tuple[Any, Any]:
    import mlx.core as mx

    global _METAL_ZERO_U8_CACHE, _METAL_ZERO_U32_CACHE
    with _METAL_SIGN_LOCK:
        if _METAL_ZERO_U8_CACHE is None:
            _METAL_ZERO_U8_CACHE = mx.zeros((1,), dtype=mx.uint8)
            mx.eval(_METAL_ZERO_U8_CACHE)
        if _METAL_ZERO_U32_CACHE is None:
            _METAL_ZERO_U32_CACHE = mx.zeros((1,), dtype=mx.uint32)
            mx.eval(_METAL_ZERO_U32_CACHE)
        return _METAL_ZERO_U8_CACHE, _METAL_ZERO_U32_CACHE


def _get_structured_fast_fns() -> tuple[Any, Any]:
    global _STRUCTURED_FAST_FNS
    fn_pair = _STRUCTURED_FAST_FNS
    if fn_pair is None:
        from fermat.structured import _fused_swiglu_rht_raw, _signed_fwht_metal_raw

        fn_pair = (_signed_fwht_metal_raw, _fused_swiglu_rht_raw)
        _STRUCTURED_FAST_FNS = fn_pair
    return fn_pair


def _metal_unpack_8_snippet(
    bits_mode: int,
    group_size: int,
    *,
    hi_var: str = "hi_packed",
    lo_var: str = "lo_packed",
    mask_var: str = "hi_mask_u32",
    pref_var: str = "prefix_hi",
    sc_var: str = "sc",
    mn_var: str = "mn",
    out_prefix: str = "w",
    suffix: str = "",
) -> str:
    s = suffix
    p = out_prefix
    if bits_mode == 40:
        return f"""
            uint off{s} = g * ({group_size}u >> 1) + (chunk_in_g << 2);
            uint b0{s} = (uint){hi_var}[off{s}];
            uint b1{s} = (uint){hi_var}[off{s} + 1u];
            uint b2{s} = (uint){hi_var}[off{s} + 2u];
            uint b3{s} = (uint){hi_var}[off{s} + 3u];
            float {p}0 = fma((float)(b0{s} & 0xFu), {sc_var}, {mn_var});
            float {p}1 = fma((float)(b0{s} >> 4), {sc_var}, {mn_var});
            float {p}2 = fma((float)(b1{s} & 0xFu), {sc_var}, {mn_var});
            float {p}3 = fma((float)(b1{s} >> 4), {sc_var}, {mn_var});
            float {p}4 = fma((float)(b2{s} & 0xFu), {sc_var}, {mn_var});
            float {p}5 = fma((float)(b2{s} >> 4), {sc_var}, {mn_var});
            float {p}6 = fma((float)(b3{s} & 0xFu), {sc_var}, {mn_var});
            float {p}7 = fma((float)(b3{s} >> 4), {sc_var}, {mn_var});
        """
    if bits_mode == 30:
        stride_3b = (3 * int(group_size)) // 8
        return f"""
            uint off{s} = g * {stride_3b}u + chunk_in_g * 3u;
            uint word{s} = (uint){hi_var}[off{s}] | ((uint){hi_var}[off{s} + 1u] << 8) | ((uint){hi_var}[off{s} + 2u] << 16);
            float {p}0 = fma((float)(word{s} & 0x7u), {sc_var}, {mn_var});
            float {p}1 = fma((float)((word{s} >> 3) & 0x7u), {sc_var}, {mn_var});
            float {p}2 = fma((float)((word{s} >> 6) & 0x7u), {sc_var}, {mn_var});
            float {p}3 = fma((float)((word{s} >> 9) & 0x7u), {sc_var}, {mn_var});
            float {p}4 = fma((float)((word{s} >> 12) & 0x7u), {sc_var}, {mn_var});
            float {p}5 = fma((float)((word{s} >> 15) & 0x7u), {sc_var}, {mn_var});
            float {p}6 = fma((float)((word{s} >> 18) & 0x7u), {sc_var}, {mn_var});
            float {p}7 = fma((float)((word{s} >> 21) & 0x7u), {sc_var}, {mn_var});
        """
    if bits_mode == 20:
        stride_2b = int(group_size) // 4
        return f"""
            uint off{s} = g * {stride_2b}u + (chunk_in_g << 1);
            uint b0{s} = (uint){hi_var}[off{s}];
            uint b1{s} = (uint){hi_var}[off{s} + 1u];
            float {p}0 = fma((float)(b0{s} & 3u), {sc_var}, {mn_var});
            float {p}1 = fma((float)((b0{s} >> 2) & 3u), {sc_var}, {mn_var});
            float {p}2 = fma((float)((b0{s} >> 4) & 3u), {sc_var}, {mn_var});
            float {p}3 = fma((float)((b0{s} >> 6) & 3u), {sc_var}, {mn_var});
            float {p}4 = fma((float)(b1{s} & 3u), {sc_var}, {mn_var});
            float {p}5 = fma((float)((b1{s} >> 2) & 3u), {sc_var}, {mn_var});
            float {p}6 = fma((float)((b1{s} >> 4) & 3u), {sc_var}, {mn_var});
            float {p}7 = fma((float)((b1{s} >> 6) & 3u), {sc_var}, {mn_var});
        """
    stride_3b = (3 * int(group_size)) // 8
    stride_2b = int(group_size) // 4
    return f"""
        uint widx{s} = g >> 5;
        uint bidx{s} = g & 31u;
        uint mw{s} = {mask_var}[widx{s}];
        uint lo_mask{s} = (bidx{s} == 0u) ? 0u : (0xFFFFFFFFu >> (32u - bidx{s}));
        uint r_hi{s} = {pref_var}[widx{s}] + metal::popcount(mw{s} & lo_mask{s});
        float {p}0, {p}1, {p}2, {p}3, {p}4, {p}5, {p}6, {p}7;
        if (((mw{s} >> bidx{s}) & 1u) != 0u) {{
            uint off{s} = r_hi{s} * {stride_3b}u + chunk_in_g * 3u;
            uint word{s} = (uint){hi_var}[off{s}] | ((uint){hi_var}[off{s} + 1u] << 8) | ((uint){hi_var}[off{s} + 2u] << 16);
            {p}0 = fma((float)(word{s} & 0x7u), {sc_var}, {mn_var});
            {p}1 = fma((float)((word{s} >> 3) & 0x7u), {sc_var}, {mn_var});
            {p}2 = fma((float)((word{s} >> 6) & 0x7u), {sc_var}, {mn_var});
            {p}3 = fma((float)((word{s} >> 9) & 0x7u), {sc_var}, {mn_var});
            {p}4 = fma((float)((word{s} >> 12) & 0x7u), {sc_var}, {mn_var});
            {p}5 = fma((float)((word{s} >> 15) & 0x7u), {sc_var}, {mn_var});
            {p}6 = fma((float)((word{s} >> 18) & 0x7u), {sc_var}, {mn_var});
            {p}7 = fma((float)((word{s} >> 21) & 0x7u), {sc_var}, {mn_var});
        }} else {{
            uint r_lo{s} = g - r_hi{s};
            uint off{s} = r_lo{s} * {stride_2b}u + (chunk_in_g << 1);
            uint b0{s} = (uint){lo_var}[off{s}];
            uint b1{s} = (uint){lo_var}[off{s} + 1u];
            {p}0 = fma((float)(b0{s} & 3u), {sc_var}, {mn_var});
            {p}1 = fma((float)((b0{s} >> 2) & 3u), {sc_var}, {mn_var});
            {p}2 = fma((float)((b0{s} >> 4) & 3u), {sc_var}, {mn_var});
            {p}3 = fma((float)((b0{s} >> 6) & 3u), {sc_var}, {mn_var});
            {p}4 = fma((float)(b1{s} & 3u), {sc_var}, {mn_var});
            {p}5 = fma((float)((b1{s} >> 2) & 3u), {sc_var}, {mn_var});
            {p}6 = fma((float)((b1{s} >> 4) & 3u), {sc_var}, {mn_var});
            {p}7 = fma((float)((b1{s} >> 6) & 3u), {sc_var}, {mn_var});
        }}
    """


def _get_moe_packed_gemv_kernel(bits_mode: int, group_size: int, m_rows: int) -> Any:
    import mlx.core as mx

    key = (int(bits_mode), int(group_size), int(m_rows))
    cached = _METAL_GEMV_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    unpack_src = _metal_unpack_8_snippet(bits_mode, group_size)
    accum_src = "\n".join(
        f"""
        {{
            uint xbase = {m}u * K + col;
            float s = acc[{m}];
            s = fma((float)x_rot[xbase + 0u], w0, s);
            s = fma((float)x_rot[xbase + 1u], w1, s);
            s = fma((float)x_rot[xbase + 2u], w2, s);
            s = fma((float)x_rot[xbase + 3u], w3, s);
            s = fma((float)x_rot[xbase + 4u], w4, s);
            s = fma((float)x_rot[xbase + 5u], w5, s);
            s = fma((float)x_rot[xbase + 6u], w6, s);
            s = fma((float)x_rot[xbase + 7u], w7, s);
            acc[{m}] = s;
        }}
        """
        for m in range(m_rows)
    )
    store_src = "\n".join(
        f"""
        {{
            float tot = metal::simd_sum(acc[{m}]);
            if (lane == 0u) {{
                out[{m}u * N + row] = (T)tot;
            }}
        }}
        """
        for m in range(m_rows)
    )

    source = f"""
        constexpr uint GS = {int(group_size)}u;
        constexpr uint M_ROWS = {int(m_rows)}u;
        uint N = Shape[1];
        uint K = Shape[2];
        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid >> 5;
        uint lane = tid & 31u;
        uint row = threadgroup_position_in_grid.x * 4u + sg_id;
        if (row >= N) return;

        float acc[M_ROWS];
        for (uint m = 0u; m < M_ROWS; ++m) acc[m] = 0.0f;
        uint groups_per_row = K / GS;

        for (uint col_blk = 0u; col_blk < K; col_blk += 256u) {{
            uint col = col_blk + (lane << 3);
            if (col < K) {{
                uint g = row * groups_per_row + (col / GS);
                float sc = (float)scales[g];
                float mn = (float)mins[g];
                uint chunk_in_g = (col % GS) >> 3;
                {unpack_src}
                {accum_src}
            }}
        }}
        {store_src}
    """
    kernel = mx.fast.metal_kernel(
        name=f"fermat_moe_gemv_b{bits_mode}_g{group_size}_m{m_rows}",
        input_names=["x_rot", "scales", "mins", "hi_packed", "lo_packed", "hi_mask_u32", "prefix_hi", "Shape"],
        output_names=["out"],
        ensure_row_contiguous=True,
        source=source,
    )
    _METAL_GEMV_KERNEL_CACHE[key] = kernel
    return kernel


def _get_moe_packed_gate_up_gemv_kernel(bits_mode: int, group_size: int, m_rows: int) -> Any:
    import mlx.core as mx

    key = (int(bits_mode), int(group_size), int(m_rows))
    cached = _METAL_GATE_UP_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    unpack_g = _metal_unpack_8_snippet(
        bits_mode,
        group_size,
        hi_var="hi_g",
        lo_var="lo_g",
        mask_var="mask_g",
        pref_var="pref_g",
        sc_var="sc_g",
        mn_var="mn_g",
        out_prefix="wg",
        suffix="_g",
    )
    unpack_u = _metal_unpack_8_snippet(
        bits_mode,
        group_size,
        hi_var="hi_u",
        lo_var="lo_u",
        mask_var="mask_u",
        pref_var="pref_u",
        sc_var="sc_u",
        mn_var="mn_u",
        out_prefix="wu",
        suffix="_u",
    )
    accum_src = "\n".join(
        f"""
        {{
            uint xbase = {m}u * K + col;
            float x0 = (float)x_rot[xbase + 0u];
            float x1 = (float)x_rot[xbase + 1u];
            float x2 = (float)x_rot[xbase + 2u];
            float x3 = (float)x_rot[xbase + 3u];
            float x4 = (float)x_rot[xbase + 4u];
            float x5 = (float)x_rot[xbase + 5u];
            float x6 = (float)x_rot[xbase + 6u];
            float x7 = (float)x_rot[xbase + 7u];
            float sg = acc_g[{m}];
            sg = fma(x0, wg0, sg); sg = fma(x1, wg1, sg); sg = fma(x2, wg2, sg); sg = fma(x3, wg3, sg);
            sg = fma(x4, wg4, sg); sg = fma(x5, wg5, sg); sg = fma(x6, wg6, sg); sg = fma(x7, wg7, sg);
            acc_g[{m}] = sg;
            float su = acc_u[{m}];
            su = fma(x0, wu0, su); su = fma(x1, wu1, su); su = fma(x2, wu2, su); su = fma(x3, wu3, su);
            su = fma(x4, wu4, su); su = fma(x5, wu5, su); su = fma(x6, wu6, su); su = fma(x7, wu7, su);
            acc_u[{m}] = su;
        }}
        """
        for m in range(m_rows)
    )
    store_src = "\n".join(
        f"""
        {{
            float tg = metal::simd_sum(acc_g[{m}]);
            float tu = metal::simd_sum(acc_u[{m}]);
            if (lane == 0u) {{
                out_g[{m}u * N + row] = (T)tg;
                out_u[{m}u * N + row] = (T)tu;
            }}
        }}
        """
        for m in range(m_rows)
    )
    source = f"""
        constexpr uint GS = {int(group_size)}u;
        constexpr uint M_ROWS = {int(m_rows)}u;
        uint N = Shape[1];
        uint K = Shape[2];
        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid >> 5;
        uint lane = tid & 31u;
        uint row = threadgroup_position_in_grid.x * 4u + sg_id;
        if (row >= N) return;

        float acc_g[M_ROWS];
        float acc_u[M_ROWS];
        for (uint m = 0u; m < M_ROWS; ++m) {{ acc_g[m] = 0.0f; acc_u[m] = 0.0f; }}
        uint groups_per_row = K / GS;

        for (uint col_blk = 0u; col_blk < K; col_blk += 256u) {{
            uint col = col_blk + (lane << 3);
            if (col < K) {{
                uint g = row * groups_per_row + (col / GS);
                uint chunk_in_g = (col % GS) >> 3;
                float sc_g = (float)scales_g[g];
                float mn_g = (float)mins_g[g];
                {unpack_g}
                float sc_u = (float)scales_u[g];
                float mn_u = (float)mins_u[g];
                {unpack_u}
                {accum_src}
            }}
        }}
        {store_src}
    """
    kernel = mx.fast.metal_kernel(
        name=f"fermat_moe_gate_up_b{bits_mode}_g{group_size}_m{m_rows}",
        input_names=[
            "x_rot",
            "scales_g", "mins_g", "hi_g", "lo_g", "mask_g", "pref_g",
            "scales_u", "mins_u", "hi_u", "lo_u", "mask_u", "pref_u",
            "Shape",
        ],
        output_names=["out_g", "out_u"],
        ensure_row_contiguous=True,
        source=source,
    )
    _METAL_GATE_UP_KERNEL_CACHE[key] = kernel
    return kernel


def _get_moe_dequant_rot_kernel(bits_mode: int, group_size: int) -> Any:
    import mlx.core as mx

    key = (int(bits_mode), int(group_size))
    cached = _METAL_DEQUANT_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    unpack_src = _metal_unpack_8_snippet(bits_mode, group_size)
    source = f"""
        constexpr uint GS = {int(group_size)}u;
        uint N = Shape[1];
        uint K = Shape[2];
        uint chunk_id = thread_position_in_grid.x;
        uint chunks_per_row = K >> 3;
        uint total_chunks = N * chunks_per_row;
        if (chunk_id >= total_chunks) return;

        uint row = chunk_id / chunks_per_row;
        uint col = (chunk_id % chunks_per_row) << 3;
        uint groups_per_row = K / GS;
        uint g = row * groups_per_row + (col / GS);
        float sc = (float)scales[g];
        float mn = (float)mins[g];
        uint chunk_in_g = (col % GS) >> 3;
        {unpack_src}
        uint obase = row * K + col;
        out[obase + 0u] = (T)w0;
        out[obase + 1u] = (T)w1;
        out[obase + 2u] = (T)w2;
        out[obase + 3u] = (T)w3;
        out[obase + 4u] = (T)w4;
        out[obase + 5u] = (T)w5;
        out[obase + 6u] = (T)w6;
        out[obase + 7u] = (T)w7;
    """
    kernel = mx.fast.metal_kernel(
        name=f"fermat_moe_dequant_b{bits_mode}_g{group_size}",
        input_names=["scales", "mins", "hi_packed", "lo_packed", "hi_mask_u32", "prefix_hi", "Shape"],
        output_names=["out"],
        ensure_row_contiguous=True,
        source=source,
    )
    _METAL_DEQUANT_KERNEL_CACHE[key] = kernel
    return kernel


def _build_qmm_args(
    hi_mx: Any,
    scales_mx: Any,
    mins_mx: Any,
    shape: tuple[int, int],
    bits: float,
    group_size: int,
    *,
    scales_np: Optional[np.ndarray] = None,
    mins_np: Optional[np.ndarray] = None,
    allow_views: bool = True,
) -> Optional[tuple[Any, Any, Any, int, int]]:
    """Build zero-copy MLX ``quantized_matmul`` args for 2/3/4-bit ``MetalPackedMatrix`` (incl. gs=256->128).

    When ``allow_views=False`` (worker I/O threads), avoids creating lazy MLX view/reshape nodes tied
    to a worker thread's GPU stream; ``_unpack_qmm_args`` creates the zero-copy views on the caller thread.
    """
    import mlx.core as mx

    bf = float(bits)
    if bf not in (2.0, 3.0, 4.0):
        return None
    b_int = int(bf)
    gs = int(group_size)
    if gs in (32, 64, 128):
        eff_gs = gs
        repeat_k = 1
    elif gs == 256:
        eff_gs = 128
        repeat_k = 2
    else:
        return None
    out_d, in_d = int(shape[0]), int(shape[1])
    if out_d <= 0 or in_d <= 0 or (in_d % gs) != 0 or (in_d * b_int) % 32 != 0:
        return None
    if getattr(hi_mx, "dtype", None) != mx.uint8 or int(getattr(hi_mx, "nbytes", -1)) != out_d * ((in_d * b_int) // 8):
        return None
    if getattr(scales_mx, "dtype", None) != getattr(mins_mx, "dtype", None):
        return None
    try:
        wq_u32 = hi_mx.view(mx.uint32).reshape(out_d, (in_d * b_int) // 32) if allow_views else None
        if repeat_k == 1:
            sc_2d = scales_mx.reshape(out_d, in_d // eff_gs) if allow_views else None
            bi_2d = mins_mx.reshape(out_d, in_d // eff_gs) if allow_views else None
        elif scales_np is not None and mins_np is not None:
            sc_2d = mx.array(np.repeat(scales_np.reshape(out_d, in_d // gs), 2, axis=-1))
            bi_2d = mx.array(np.repeat(mins_np.reshape(out_d, in_d // gs), 2, axis=-1))
        elif allow_views:
            sc_2d = mx.repeat(scales_mx.reshape(out_d, in_d // gs), 2, axis=-1)
            bi_2d = mx.repeat(mins_mx.reshape(out_d, in_d // gs), 2, axis=-1)
        else:
            return None
    except Exception:
        return None
    return (wq_u32, sc_2d, bi_2d, eff_gs, b_int)


def _unpack_qmm_args(m_mat: MetalPackedMatrix) -> Optional[tuple[Any, Any, Any, int, int]]:
    qa = m_mat.qmm_args
    if qa is None:
        return None
    wq_u32, sc_2d, bi_2d, eff_gs, b_int = qa
    if wq_u32 is not None and sc_2d is not None and bi_2d is not None:
        return qa
    mx, _ = _get_mlx_mods()

    out_d, in_d = int(m_mat.shape[0]), int(m_mat.shape[1])
    if wq_u32 is None:
        wq_u32 = m_mat.hi_packed.view(mx.uint32).reshape(out_d, (in_d * int(b_int)) // 32)
    if sc_2d is None:
        sc_2d = m_mat.scales.reshape(out_d, in_d // int(eff_gs))
    if bi_2d is None:
        bi_2d = m_mat.mins.reshape(out_d, in_d // int(eff_gs))
    resolved = (wq_u32, sc_2d, bi_2d, int(eff_gs), int(b_int))
    try:
        object.__setattr__(m_mat, "qmm_args", resolved)
    except Exception:
        pass
    return resolved


@dataclass(frozen=True)
class MetalPackedMatrix:
    """Compact Metal GPU representation of ``PackedHadamardMatrix`` (~2.63-3.25 bpw)."""

    shape: tuple[int, int]
    bits: float
    group_size: int
    block_dim: int
    seed: int
    n_groups_total: int
    scales: Any  # mx.array float16
    mins: Any  # mx.array float16
    hi_packed: Any  # mx.array uint8
    lo_packed: Any  # mx.array uint8
    hi_mask_u32: Any  # mx.array uint32
    prefix_hi: Any  # mx.array uint32
    signs: Any  # mx.array float32 (shared across experts via _METAL_SIGN_CACHE)
    qmm_args: Optional[tuple[Any, Any, Any, int, int]] = None  # (wq_u32, sc_2d, bi_2d, eff_gs, bits_int)

    @property
    def nbytes(self) -> int:
        # Mirror exact payload size (excluding shared cached sign vector and zero-copy uint32 views)
        total = int(self.scales.nbytes) + int(self.mins.nbytes) + int(self.hi_packed.nbytes)
        if self.bits == 2.5:
            total += int(self.lo_packed.nbytes) + int(self.hi_mask_u32.nbytes) + int(self.prefix_hi.nbytes)
        if self.qmm_args is not None and int(self.qmm_args[3]) != int(self.group_size):
            if self.qmm_args[1] is not None and self.qmm_args[2] is not None:
                total += int(self.qmm_args[1].nbytes) + int(self.qmm_args[2].nbytes)
        return total

    @classmethod
    def from_packed(cls, p: PackedHadamardMatrix, *, sync: bool = True) -> MetalPackedMatrix:
        import mlx.core as mx

        z_u8, z_u32 = _get_zero_buffers()
        scales_np = p.scales.astype(np.float16, copy=False)
        mins_np = p.mins.astype(np.float16, copy=False)
        scales_mx = mx.array(scales_np)
        mins_mx = mx.array(mins_np)
        hi_np = np.frombuffer(p.hi_packed, dtype=np.uint8)
        hi_mx = mx.array(hi_np) if hi_np.size > 0 else z_u8

        if p.bits == 2.5:
            lo_np = np.frombuffer(p.lo_packed, dtype=np.uint8)
            lo_mx = mx.array(lo_np) if lo_np.size > 0 else z_u8
            if p.hi_mask_u32 is not None and p.prefix_hi is not None:
                words, prefix = p.hi_mask_u32, p.prefix_hi
            else:
                words, prefix = _build_hi_mask_and_prefix(p.hi_bitmask, p.n_groups_total)
            if words.size > 0:
                mask_mx = mx.array(words.astype(np.uint32, copy=False))
                pref_mx = mx.array(prefix.astype(np.uint32, copy=False))
            else:
                mask_mx = z_u32
                pref_mx = z_u32
        else:
            lo_mx = z_u8
            mask_mx = z_u32
            pref_mx = z_u32

        qmm_args = _build_qmm_args(
            hi_mx,
            scales_mx,
            mins_mx,
            p.shape,
            p.bits,
            p.group_size,
            scales_np=scales_np,
            mins_np=mins_np,
        )
        signs_mx = _get_rht_signs_mlx(p.shape[1], p.seed)
        if sync:
            to_sync = [scales_mx, mins_mx, hi_mx, lo_mx, mask_mx, pref_mx]
            if qmm_args is not None and int(qmm_args[3]) != int(p.group_size):
                if qmm_args[1] is not None and qmm_args[2] is not None:
                    to_sync.extend([qmm_args[1], qmm_args[2]])
            mx.eval(*to_sync)
        return cls(
            shape=p.shape,
            bits=p.bits,
            group_size=p.group_size,
            block_dim=p.block_dim,
            seed=p.seed,
            n_groups_total=p.n_groups_total,
            scales=scales_mx,
            mins=mins_mx,
            hi_packed=hi_mx,
            lo_packed=lo_mx,
            hi_mask_u32=mask_mx,
            prefix_hi=pref_mx,
            signs=signs_mx,
            qmm_args=qmm_args,
        )


@dataclass(frozen=True)
class MetalExpertPayload:
    """Compact Metal GPU-resident expert projections stored in ``HotExpertLRUCache``."""

    layer_idx: int
    expert_idx: int
    projections: dict[str, MetalPackedMatrix]

    @property
    def nbytes(self) -> int:
        return sum(m.nbytes for m in self.projections.values())


def _apply_rht_mlx(x: Any, signs: Any, block_dim: int) -> Any:
    """Rotate activations via ``R = H_block diag(signs)`` using Metal shuffle FWHT or MLX fallback."""
    if _use_metal_kernels():
        cols = int(x.shape[-1])
        if 2 <= int(block_dim) <= 2048 and cols % int(block_dim) == 0 and int(signs.shape[0]) == cols:
            fwht_raw, _ = _get_structured_fast_fns()
            return fwht_raw(x, signs, int(block_dim), normalize=True, inverse=False)
        from fermat.structured import apply_randomized_hadamard

        return apply_randomized_hadamard(x, signs, block_dim=block_dim)

    import mlx.core as mx

    orig_shape = x.shape
    orig_dtype = x.dtype
    cols = int(orig_shape[-1])
    z = x.astype(mx.float32) * signs.astype(mx.float32)
    y = z.reshape(*orig_shape[:-1], cols // block_dim, block_dim)
    h = 1
    while h < block_dim:
        y2 = y.reshape(*orig_shape[:-1], cols // block_dim, block_dim // (2 * h), 2, h)
        a = y2[..., 0, :]
        b = y2[..., 1, :]
        y = mx.stack([a + b, a - b], axis=-2).reshape(*orig_shape[:-1], cols // block_dim, block_dim)
        h <<= 1
    y = y * (1.0 / math.sqrt(float(block_dim)))
    out = y.reshape(orig_shape)
    return out.astype(orig_dtype) if orig_dtype != mx.float32 else out


def _bits_mode_int(bits: float) -> int:
    if float(bits) == 2.0:
        return 20
    if float(bits) == 2.5:
        return 25
    if float(bits) == 3.0:
        return 30
    if float(bits) == 4.0:
        return 40
    raise ValueError(f"Unsupported bits={bits}")


def dequantize_weight_hadamard_mlx(
    packed_or_metal: PackedHadamardMatrix | MetalPackedMatrix,
    *,
    dtype: Any = None,
) -> Any:
    """Dequantize a ``PackedHadamardMatrix`` or ``MetalPackedMatrix`` cleanly on Metal GPU (or CPU MLX)."""
    import mlx.core as mx

    target_dtype = dtype if dtype is not None else mx.float16
    if isinstance(packed_or_metal, PackedHadamardMatrix) and not _use_metal_kernels():
        np_dtype = np.float32 if target_dtype == mx.float32 else np.float16
        return mx.array(dequantize_weight_hadamard(packed_or_metal, dtype=np_dtype)).astype(target_dtype)

    m_mat = (
        packed_or_metal
        if isinstance(packed_or_metal, MetalPackedMatrix)
        else MetalPackedMatrix.from_packed(packed_or_metal)
    )
    out_dim, in_dim = m_mat.shape
    if _use_metal_kernels():
        bits_mode = _bits_mode_int(m_mat.bits)
        kernel = _get_moe_dequant_rot_kernel(bits_mode, m_mat.group_size)
        sh = _get_metal_shape3(1, out_dim, in_dim)
        n_chunks = (out_dim * in_dim) >> 3
        tpg = 128
        grid_x = ((n_chunks + tpg - 1) // tpg) * tpg
        w_rot = kernel(
            inputs=[
                m_mat.scales,
                m_mat.mins,
                m_mat.hi_packed,
                m_mat.lo_packed,
                m_mat.hi_mask_u32,
                m_mat.prefix_hi,
                sh,
            ],
            template=[("T", target_dtype)],
            grid=(grid_x, 1, 1),
            threadgroup=(tpg, 1, 1),
            output_shapes=[(out_dim, in_dim)],
            output_dtypes=[target_dtype],
        )[0]
        from fermat.structured import apply_inverse_hadamard

        return apply_inverse_hadamard(w_rot, m_mat.signs.astype(target_dtype), block_dim=m_mat.block_dim)

    raise RuntimeError("unreachable")


def forward_hadamard_linear_mlx(
    x: Any,
    mat: PackedHadamardMatrix | MetalPackedMatrix,
    *,
    x_is_rotated: bool = False,
) -> Any:
    """Compute ``x @ W^T`` directly from compact 2.5/3/4-bit Metal buffers via orthogonal RHT invariance."""
    import mlx.core as mx

    if not _use_metal_kernels() and isinstance(mat, PackedHadamardMatrix):
        w = mx.array(dequantize_weight_hadamard(mat, dtype=np.float32)).astype(x.dtype)
        return mx.matmul(x, mx.swapaxes(w, -1, -2))

    m_mat = mat if isinstance(mat, MetalPackedMatrix) else MetalPackedMatrix.from_packed(mat)
    lead_shape = x.shape[:-1]
    in_dim = int(x.shape[-1])
    out_dim, mat_in = m_mat.shape
    if in_dim != mat_in:
        raise ValueError(f"Input dim {in_dim} does not match matrix in_dim {mat_in}")

    x_flat = x.reshape(-1, in_dim)
    m_rows = int(x_flat.shape[0])
    work_dtype = x.dtype if x.dtype in (mx.float16, mx.float32) else mx.float16
    if x_flat.dtype != work_dtype:
        x_flat = x_flat.astype(work_dtype)

    x_rot = x_flat if x_is_rotated else _apply_rht_mlx(x_flat, m_mat.signs, m_mat.block_dim)

    qmm_ok = _use_metal_kernels() and m_mat.qmm_args is not None and (m_rows > 8 or float(m_mat.bits) == 2.0)
    if qmm_ok:
        wq_u32, sc_2d, bi_2d, eff_gs, b_int = _unpack_qmm_args(m_mat)  # type: ignore[misc]
        y_flat = mx.quantized_matmul(
            x_rot,
            wq_u32,
            sc_2d,
            bi_2d,
            transpose=True,
            group_size=eff_gs,
            bits=b_int,
        )
    elif _use_metal_kernels() and 1 <= m_rows <= 8:
        bits_mode = _bits_mode_int(m_mat.bits)
        kernel = _get_moe_packed_gemv_kernel(bits_mode, m_mat.group_size, m_rows)
        sh = _get_metal_shape3(m_rows, out_dim, in_dim)
        n_tg = (out_dim + 3) // 4
        y_flat = kernel(
            inputs=[
                x_rot,
                m_mat.scales,
                m_mat.mins,
                m_mat.hi_packed,
                m_mat.lo_packed,
                m_mat.hi_mask_u32,
                m_mat.prefix_hi,
                sh,
            ],
            template=[("T", work_dtype)],
            grid=(n_tg * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(m_rows, out_dim)],
            output_dtypes=[work_dtype],
        )[0]
    elif _use_metal_kernels():
        bits_mode = _bits_mode_int(m_mat.bits)
        kernel = _get_moe_dequant_rot_kernel(bits_mode, m_mat.group_size)
        sh = _get_metal_shape3(1, out_dim, in_dim)
        n_chunks = (out_dim * in_dim) >> 3
        tpg = 128
        grid_x = ((n_chunks + tpg - 1) // tpg) * tpg
        w_rot = kernel(
            inputs=[
                m_mat.scales,
                m_mat.mins,
                m_mat.hi_packed,
                m_mat.lo_packed,
                m_mat.hi_mask_u32,
                m_mat.prefix_hi,
                sh,
            ],
            template=[("T", work_dtype)],
            grid=(grid_x, 1, 1),
            threadgroup=(tpg, 1, 1),
            output_shapes=[(out_dim, in_dim)],
            output_dtypes=[work_dtype],
        )[0]
        y_flat = mx.matmul(x_rot, mx.swapaxes(w_rot, -1, -2))
    else:
        w = dequantize_weight_hadamard_mlx(m_mat, dtype=work_dtype)
        y_flat = mx.matmul(x_flat, mx.swapaxes(w, -1, -2))

    y = y_flat.reshape(*lead_shape, out_dim)
    return y.astype(x.dtype) if y.dtype != x.dtype else y


def forward_swiglu_mlx(
    x: Any,
    payload: ExpertPayload | MetalExpertPayload,
    *,
    x_rot_shared: Any = None,
) -> Any:
    """Execute ``down(silu(gate(x)) * up(x))`` directly on Metal GPU from compact 2-4-bit buffers."""
    mx, nn = _get_mlx_mods()

    if isinstance(payload, MetalExpertPayload):
        m_exp = payload
    else:
        m_exp = payload.to_metal_packed()

    gate_m = m_exp.projections["gate_proj"]
    up_m = m_exp.projections["up_proj"]
    down_m = m_exp.projections["down_proj"]

    work_dtype = x.dtype if x.dtype in (mx.float16, mx.float32) else mx.float16
    xw = x if x.dtype == work_dtype else x.astype(work_dtype)
    lead_shape = xw.shape[:-1]
    x_flat = xw.reshape(-1, int(xw.shape[-1]))
    m_rows = int(x_flat.shape[0])

    metal_ok = _use_metal_kernels()
    use_qmm_gu = (
        metal_ok
        and gate_m.qmm_args is not None
        and up_m.qmm_args is not None
        and (m_rows > 8 or (float(gate_m.bits) == 2.0 and float(up_m.bits) == 2.0))
    )
    use_qmm_dn = (
        metal_ok
        and down_m.qmm_args is not None
        and (m_rows > 8 or float(down_m.bits) == 2.0)
    )

    if gate_m.seed == up_m.seed and gate_m.block_dim == up_m.block_dim:
        x_rot = x_rot_shared if x_rot_shared is not None else _apply_rht_mlx(x_flat, gate_m.signs, gate_m.block_dim)
        if x_rot.dtype != work_dtype:
            x_rot = x_rot.astype(work_dtype)
        if use_qmm_gu:
            wq_g, sc_g, bi_g, gs_g, b_g = _unpack_qmm_args(gate_m)  # type: ignore[misc]
            wq_u, sc_u, bi_u, gs_u, b_u = _unpack_qmm_args(up_m)  # type: ignore[misc]
            gate_out = mx.quantized_matmul(x_rot, wq_g, sc_g, bi_g, transpose=True, group_size=gs_g, bits=b_g)
            up_out = mx.quantized_matmul(x_rot, wq_u, sc_u, bi_u, transpose=True, group_size=gs_u, bits=b_u)
        elif (
            _use_metal_kernels()
            and 1 <= m_rows <= 8
            and gate_m.bits == up_m.bits
            and gate_m.group_size == up_m.group_size
            and gate_m.shape == up_m.shape
        ):
            out_dim_gu, in_dim_gu = gate_m.shape
            sh_gu = _get_metal_shape3(m_rows, out_dim_gu, in_dim_gu)
            n_tg = (out_dim_gu + 3) // 4
            kernel_gu = _get_moe_packed_gate_up_gemv_kernel(
                _bits_mode_int(gate_m.bits),
                gate_m.group_size,
                m_rows,
            )
            gate_out, up_out = kernel_gu(
                inputs=[
                    x_rot,
                    gate_m.scales, gate_m.mins, gate_m.hi_packed, gate_m.lo_packed, gate_m.hi_mask_u32, gate_m.prefix_hi,
                    up_m.scales, up_m.mins, up_m.hi_packed, up_m.lo_packed, up_m.hi_mask_u32, up_m.prefix_hi,
                    sh_gu,
                ],
                template=[("T", work_dtype)],
                grid=(n_tg * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(m_rows, out_dim_gu), (m_rows, out_dim_gu)],
                output_dtypes=[work_dtype, work_dtype],
            )
        else:
            gate_out = forward_hadamard_linear_mlx(x_rot, gate_m, x_is_rotated=True)
            up_out = forward_hadamard_linear_mlx(x_rot, up_m, x_is_rotated=True)
    else:
        gate_out = forward_hadamard_linear_mlx(x_flat, gate_m, x_is_rotated=False)
        up_out = forward_hadamard_linear_mlx(x_flat, up_m, x_is_rotated=False)

    if (
        _use_metal_kernels()
        and down_m.block_dim in (32, 64, 128, 256, 512)
        and int(gate_out.shape[-1]) % down_m.block_dim == 0
        and int(down_m.signs.shape[0]) in (down_m.block_dim, int(gate_out.shape[-1]))
    ):
        _, swiglu_rht_raw = _get_structured_fast_fns()
        act_rot = swiglu_rht_raw(gate_out, up_out, down_m.signs, down_m.block_dim)
        if use_qmm_dn:
            wq_d, sc_d, bi_d, gs_d, b_d = _unpack_qmm_args(down_m)  # type: ignore[misc]
            out_flat = mx.quantized_matmul(act_rot, wq_d, sc_d, bi_d, transpose=True, group_size=gs_d, bits=b_d)
        elif m_rows == 1:
            out_dim_dn, in_dim_dn = down_m.shape
            sh_dn = _get_metal_shape3(1, out_dim_dn, in_dim_dn)
            k_dn = _get_moe_packed_gemv_kernel(_bits_mode_int(down_m.bits), down_m.group_size, 1)
            n_tg_dn = (out_dim_dn + 3) // 4
            out_flat = k_dn(
                inputs=[
                    act_rot,
                    down_m.scales,
                    down_m.mins,
                    down_m.hi_packed,
                    down_m.lo_packed,
                    down_m.hi_mask_u32,
                    down_m.prefix_hi,
                    sh_dn,
                ],
                template=[("T", work_dtype)],
                grid=(n_tg_dn * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(1, out_dim_dn)],
                output_dtypes=[work_dtype],
            )[0]
        else:
            out_flat = forward_hadamard_linear_mlx(act_rot, down_m, x_is_rotated=True)
    else:
        act = nn.silu(gate_out) * up_out
        out_flat = forward_hadamard_linear_mlx(act, down_m, x_is_rotated=False)

    out = out_flat.reshape(*lead_shape, int(down_m.shape[0]))
    return out.astype(x.dtype) if out.dtype != x.dtype else out


@dataclass(frozen=True)
class ExpertPayload:
    """Packed or decoded MoE expert payload cached in ``HotExpertLRUCache``."""

    layer_idx: int
    expert_idx: int
    projections: dict[str, PackedHadamardMatrix]
    unpacked: Optional[dict[str, np.ndarray]] = None
    metal_packed: Optional[MetalExpertPayload] = None

    @property
    def nbytes(self) -> int:
        if self.metal_packed is not None:
            return self.metal_packed.nbytes
        packed_b = sum(p.nbytes for p in self.projections.values())
        unpacked_b = sum(int(arr.nbytes) for arr in self.unpacked.values()) if self.unpacked is not None else 0
        return packed_b + unpacked_b

    def ensure_unpacked(self, *, dtype: np.dtype = np.float16) -> dict[str, np.ndarray]:
        if self.unpacked is not None:
            return self.unpacked
        return {name: dequantize_weight_hadamard(mat, dtype=dtype) for name, mat in self.projections.items()}

    def forward_swiglu_numpy(self, x: np.ndarray) -> np.ndarray:
        """Compute exact SwiGLU MLP output ``down(silu(gate(x)) * up(x))`` on CPU for parity testing."""
        w = self.ensure_unpacked(dtype=np.float32)
        xf = np.ascontiguousarray(x, dtype=np.float32)
        gate = xf @ w["gate_proj"].T
        up = xf @ w["up_proj"].T
        sig = 1.0 / (1.0 + np.exp(-np.clip(gate, -30.0, 30.0)))
        act = (gate * sig) * up
        return act @ w["down_proj"].T

    def to_metal_packed(self, *, sync: bool = True) -> MetalExpertPayload:
        """Materialize compact 2.5-3-bit Metal GPU buffers (without FP16 weight expansion)."""
        if self.metal_packed is not None:
            return self.metal_packed
        return MetalExpertPayload(
            layer_idx=self.layer_idx,
            expert_idx=self.expert_idx,
            projections={name: MetalPackedMatrix.from_packed(mat, sync=sync) for name, mat in self.projections.items()},
        )

    def to_mlx_arrays(self) -> dict[str, Any]:
        """Materialize unpacked FP16 arrays on MLX/Metal device lazily."""
        import mlx.core as mx

        w = self.ensure_unpacked(dtype=np.float16)
        return {name: mx.array(arr) for name, arr in w.items()}


def serialize_expert_payload(payload: ExpertPayload) -> bytes:
    """Serialize all three projections of one MoE expert into a compact byte blob."""
    names = sorted(payload.projections)
    parts = [struct.pack("<H", len(names))]
    for name in names:
        nb = name.encode("utf-8")
        pb = _serialize_packed_matrix(payload.projections[name])
        parts.append(struct.pack("<HI", len(nb), len(pb)))
        parts.append(nb)
        parts.append(pb)
    return b"".join(parts)


def deserialize_expert_payload(
    layer_idx: int,
    expert_idx: int,
    blob: bytes | memoryview,
    *,
    unpack: bool = False,
) -> ExpertPayload:
    mv = memoryview(blob)
    pos = 0
    (n_proj,) = struct.unpack_from("<H", mv, pos)
    pos += 2
    projs: dict[str, PackedHadamardMatrix] = {}
    for _ in range(n_proj):
        n_len, p_len = struct.unpack_from("<HI", mv, pos)
        pos += 6
        name = bytes(mv[pos : pos + n_len]).decode("utf-8")
        pos += n_len
        projs[name] = _deserialize_packed_matrix(mv[pos : pos + p_len])
        pos += p_len
    unpacked = {k: dequantize_weight_hadamard(v) for k, v in projs.items()} if unpack else None
    return ExpertPayload(layer_idx=int(layer_idx), expert_idx=int(expert_idx), projections=projs, unpacked=unpacked)


def pack_expert_weights(
    layer_idx: int,
    expert_idx: int,
    weights: Mapping[str, np.ndarray],
    *,
    bits: float = 2.5,
    group_size: int = 128,
    base_seed: int = 2026,
    salient_fraction: float = 0.50,
) -> ExpertPayload:
    """Compress one MoE expert (`gate_proj`, `up_proj`, `down_proj`) into Hadamard packed form."""
    projs: dict[str, PackedHadamardMatrix] = {}
    for proj_idx, name in enumerate(_PROJ_ORDER):
        if name not in weights:
            continue
        # Share (layer, input) seed across gate_proj/up_proj so single-RHT fast path activates & LRU sign keys shrink ~384x.
        proj_seed = (base_seed ^ (int(layer_idx) * 1009)) if name in ("gate_proj", "up_proj") else (base_seed ^ (int(layer_idx) * 1009) ^ 17)
        projs[name] = quantize_weight_hadamard(
            weights[name],
            bits=bits,
            group_size=group_size,
            seed=proj_seed,
            salient_fraction=salient_fraction,
        )
    if not projs:
        raise ValueError(f"No valid projections found in expert ({layer_idx}, {expert_idx})")
    return ExpertPayload(layer_idx=int(layer_idx), expert_idx=int(expert_idx), projections=projs)


class FermatMoEWriter:
    """Write 4,096-byte page-aligned per-expert blobs into an atomic ``.fermat-moe`` archive."""

    def __init__(self, path: str | Path, *, n_layers: int, n_experts: int, align: int = _PAGE_ALIGN) -> None:
        self.path = Path(path)
        self.tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.n_layers = int(n_layers)
        self.n_experts = int(n_experts)
        self.align = int(align)
        if self.align < 512 or (self.align & (self.align - 1)) != 0:
            raise ValueError(f"align must be power of 2 >= 512, got {self.align}")
        self._records: dict[str, dict[str, int]] = {}
        self._fp = self.tmp_path.open("wb")
        self._fp.write(b"\x00" * self.align)
        self._cursor = self.align
        self._closed = False

    def write_expert_bytes(
        self,
        layer_idx: int,
        expert_idx: int,
        blob: bytes,
        *,
        packed_bytes: Optional[int] = None,
    ) -> dict[str, int]:
        if self._closed:
            raise RuntimeError("FermatMoEWriter is already closed")
        pad_rem = (-self._cursor) % self.align
        if pad_rem:
            self._fp.write(b"\x00" * pad_rem)
            self._cursor += pad_rem
        offset = self._cursor
        self._fp.write(blob)
        length = len(blob)
        crc = zlib.crc32(blob) & 0xFFFFFFFF
        self._cursor += length
        end_pad = (-self._cursor) % self.align
        if end_pad:
            self._fp.write(b"\x00" * end_pad)
            self._cursor += end_pad

        lyr_i, eid_i = int(layer_idx), int(expert_idx)
        key = f"{lyr_i}:{eid_i}"
        rec = {
            "layer": lyr_i,
            "expert": eid_i,
            "offset": int(offset),
            "length": int(length),
            "crc32": int(crc),
            "packed_bytes": int(packed_bytes if packed_bytes is not None else length),
        }
        self._records[key] = rec
        return rec

    def write_expert(self, payload: ExpertPayload) -> dict[str, int]:
        blob = serialize_expert_payload(payload)
        return self.write_expert_bytes(
            payload.layer_idx,
            payload.expert_idx,
            blob,
            packed_bytes=sum(p.nbytes for p in payload.projections.values()),
        )

    def finalize(self, *, metadata: Optional[dict[str, Any]] = None) -> Path:
        if self._closed:
            return self.path
        toc_obj = {
            "format": "fermat-moe",
            "version": _FERMAT_MOE_VERSION,
            "n_layers": self.n_layers,
            "n_experts": self.n_experts,
            "align": self.align,
            "metadata": dict(metadata or {}),
            "experts": self._records,
        }
        toc_bytes = json.dumps(toc_obj, separators=(",", ":")).encode("utf-8")
        toc_offset = self._cursor
        self._fp.write(toc_bytes)
        self._fp.flush()

        hdr_prefix = struct.pack(
            "<4sIIIIQQ",
            _FERMAT_MOE_MAGIC,
            _FERMAT_MOE_VERSION,
            self.align,
            self.n_layers,
            self.n_experts,
            toc_offset,
            len(toc_bytes),
        )
        hdr_crc = zlib.crc32(hdr_prefix) & 0xFFFFFFFF
        full_hdr = hdr_prefix + struct.pack("<I", hdr_crc)
        self._fp.seek(0)
        self._fp.write(full_hdr)
        self._fp.flush()
        os.fsync(self._fp.fileno())
        self._fp.close()
        self._closed = True
        os.replace(self.tmp_path, self.path)
        return self.path

    def __enter__(self) -> FermatMoEWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None:
            if not self._closed:
                self._fp.close()
                self._closed = True
            self.tmp_path.unlink(missing_ok=True)
            return
        self.finalize()


class FermatMoEReader:
    """Zero-swap aligned per-expert reader via macOS ``F_NOCACHE`` + ``os.pread`` or ``mmap``."""

    def __init__(
        self,
        path: str | Path,
        *,
        io_mode: str = "pread",
        verify_crc: bool = True,
        nocache: bool = True,
        decode_page_cache: bool = False,
    ) -> None:
        if io_mode not in ("pread", "mmap"):
            raise ValueError(f"Unsupported io_mode={io_mode!r}; expected 'pread' or 'mmap'")
        self.path = Path(path)
        self.io_mode = io_mode
        self.verify_crc = bool(verify_crc)
        self._fd = os.open(str(self.path), os.O_RDONLY)
        self._fd_cached = -1
        self._nocache_enabled = False
        self._mm: Optional[mmap.mmap] = None
        self._file_size = 0
        try:
            self._file_size = int(os.fstat(self._fd).st_size)
            if io_mode == "pread" and bool(nocache) and hasattr(fcntl, "F_NOCACHE"):
                try:
                    fcntl.fcntl(self._fd, fcntl.F_NOCACHE, 1)
                    self._nocache_enabled = True
                except OSError:
                    self._nocache_enabled = False
            if io_mode == "pread" and bool(decode_page_cache):
                if self._nocache_enabled:
                    try:
                        self._fd_cached = os.open(str(self.path), os.O_RDONLY)
                    except OSError:
                        self._fd_cached = -1
                else:
                    self._fd_cached = self._fd

            hdr = os.pread(self._fd, _HEADER_STRUCT.size, 0)
            if len(hdr) != _HEADER_STRUCT.size:
                raise ValueError(f"Truncated .fermat-moe header in {self.path}")
            magic, ver, align, n_layers, n_experts, toc_off, toc_len, hdr_crc = _HEADER_STRUCT.unpack(hdr)
            if magic != _FERMAT_MOE_MAGIC or ver != _FERMAT_MOE_VERSION:
                raise ValueError(f"Invalid .fermat-moe header in {self.path}")
            calc_crc = zlib.crc32(hdr[:-4]) & 0xFFFFFFFF
            if calc_crc != hdr_crc:
                raise ValueError(f"Corrupt .fermat-moe header CRC in {self.path}")
            if toc_off + toc_len > self._file_size or toc_len == 0:
                raise ValueError(f"Out-of-bounds .fermat-moe TOC in {self.path}")

            self.align = int(align)
            self.n_layers = int(n_layers)
            self.n_experts = int(n_experts)
            toc_bytes = os.pread(self._fd, toc_len, toc_off)
            if len(toc_bytes) != toc_len:
                raise IOError(f"Truncated .fermat-moe TOC in {self.path}")
            toc = json.loads(toc_bytes.decode("utf-8"))
            self.metadata: dict[str, Any] = dict(toc.get("metadata", {}))
            self._records: dict[tuple[int, int], dict[str, int]] = {
                (int(v["layer"]), int(v["expert"])): v for v in toc["experts"].values()
            }
            if io_mode == "mmap":
                self._mm = mmap.mmap(self._fd, 0, access=mmap.ACCESS_READ)
        except Exception:
            if self._mm is not None:
                self._mm.close()
                self._mm = None
            if self._fd_cached >= 0 and self._fd_cached != self._fd:
                try:
                    os.close(self._fd_cached)
                except OSError:
                    pass
                self._fd_cached = -1
            os.close(self._fd)
            self._fd = -1
            raise

        self._lock = threading.Lock()
        self.bytes_read = 0
        self.read_calls = 0

    @property
    def nocache_enabled(self) -> bool:
        return self._nocache_enabled

    def has_expert(self, layer_idx: int, expert_idx: int) -> bool:
        return (int(layer_idx), int(expert_idx)) in self._records

    def list_experts(self) -> list[tuple[int, int]]:
        return sorted(self._records)

    def read_expert_bytes(
        self,
        layer_idx: int,
        expert_idx: int,
        *,
        use_page_cache: bool = False,
    ) -> bytes:
        key = (int(layer_idx), int(expert_idx))
        rec = self._records.get(key)
        if rec is None:
            raise KeyError(f"Expert {key} not present in {self.path}")
        offset = int(rec["offset"])
        length = int(rec["length"])
        if offset < 0 or length <= 0 or offset + length > self._file_size:
            raise ValueError(f"Out-of-bounds record for expert {key} in {self.path}")

        if self._mm is not None:
            view = memoryview(self._mm)[offset : offset + length]
            raw = bytes(view)
            view.release()
            if hasattr(mmap, "MADV_DONTNEED"):
                try:
                    page_off = (offset // mmap.PAGESIZE) * mmap.PAGESIZE
                    page_len = min(self._file_size - page_off, offset - page_off + length)
                    self._mm.madvise(mmap.MADV_DONTNEED, page_off, page_len)
                except OSError:
                    pass
        else:
            fd_use = self._fd_cached if (use_page_cache and self._fd_cached >= 0) else self._fd
            raw = os.pread(fd_use, length, offset)
            if len(raw) != length:
                raise IOError(f"Short pread for expert {key}: expected {length}, got {len(raw)}")

        if self.verify_crc:
            got_crc = zlib.crc32(raw) & 0xFFFFFFFF
            if got_crc != int(rec["crc32"]):
                raise ValueError(f"CRC mismatch for expert {key} in {self.path}")

        with self._lock:
            self.bytes_read += length
            self.read_calls += 1
        return raw

    def read_expert(
        self,
        layer_idx: int,
        expert_idx: int,
        *,
        unpack: bool = False,
        use_page_cache: bool = False,
    ) -> ExpertPayload:
        lyr_i, eid_i = int(layer_idx), int(expert_idx)
        raw = self.read_expert_bytes(lyr_i, eid_i, use_page_cache=use_page_cache)
        return deserialize_expert_payload(lyr_i, eid_i, raw, unpack=unpack)

    def plan_contiguous_spans(
        self,
        layer_idx: int,
        expert_ids: Sequence[int],
        *,
        max_span_bytes: int = 24 * 1024 * 1024,
        max_gap_bytes: int = 65536,
    ) -> list[tuple[int, int, list[tuple[int, int, int, int]]]]:
        """Group requested experts for ``layer_idx`` into sorted coalesced disk spans."""
        lyr = int(layer_idx)
        recs: list[tuple[int, int, int, int]] = []
        seen: set[int] = set()
        for raw_eid in expert_ids:
            eid = int(raw_eid)
            if eid in seen:
                continue
            seen.add(eid)
            key = (lyr, eid)
            rec = self._records.get(key)
            if rec is None:
                raise KeyError(f"Expert {key} not present in {self.path}")
            offset = int(rec["offset"])
            length = int(rec["length"])
            if offset < 0 or length <= 0 or offset + length > self._file_size:
                raise ValueError(f"Out-of-bounds record for expert {key} in {self.path}")
            recs.append((offset, length, int(rec["crc32"]), eid))
        if not recs:
            return []
        recs.sort(key=lambda item: item[0])
        spans: list[list[Any]] = []
        for offset, length, crc32, eid in recs:
            end = offset + length
            if (
                not spans
                or (offset - spans[-1][1]) > max_gap_bytes
                or (end - spans[-1][0]) > max_span_bytes
            ):
                spans.append([offset, end, [(offset, length, crc32, eid)]])
            else:
                spans[-1][1] = max(spans[-1][1], end)
                spans[-1][2].append((offset, length, crc32, eid))
        return [(s[0], s[1], s[2]) for s in spans]

    def _read_span_unlocked(
        self,
        lyr: int,
        span_start: int,
        span_end: int,
        items: Sequence[tuple[int, int, int, int]],
        *,
        unpack: bool = False,
        use_page_cache: bool = False,
    ) -> tuple[list[ExpertPayload], int]:
        span_len = span_end - span_start
        payloads: list[ExpertPayload] = []
        if self._mm is not None:
            mv = memoryview(self._mm)[span_start:span_end]
            try:
                for offset, length, crc32, eid in items:
                    rel = offset - span_start
                    rec_bytes = bytes(mv[rel : rel + length])
                    if self.verify_crc and (zlib.crc32(rec_bytes) & 0xFFFFFFFF) != crc32:
                        raise ValueError(f"CRC mismatch for expert {(lyr, eid)} in {self.path}")
                    payloads.append(deserialize_expert_payload(lyr, eid, rec_bytes, unpack=unpack))
            finally:
                mv.release()
            if hasattr(mmap, "MADV_DONTNEED"):
                try:
                    page_off = (span_start // mmap.PAGESIZE) * mmap.PAGESIZE
                    page_len = min(self._file_size - page_off, span_end - page_off)
                    self._mm.madvise(mmap.MADV_DONTNEED, page_off, page_len)
                except OSError:
                    pass
        else:
            fd_use = self._fd_cached if (use_page_cache and self._fd_cached >= 0) else self._fd
            raw_span = os.pread(fd_use, span_len, span_start)
            if len(raw_span) != span_len:
                raise IOError(f"Short contiguous pread for layer {lyr}: expected {span_len}, got {len(raw_span)}")
            mv = memoryview(raw_span)
            try:
                for offset, length, crc32, eid in items:
                    rel = offset - span_start
                    rec_mv = mv[rel : rel + length]
                    if self.verify_crc and (zlib.crc32(rec_mv) & 0xFFFFFFFF) != crc32:
                        raise ValueError(f"CRC mismatch for expert {(lyr, eid)} in {self.path}")
                    payloads.append(deserialize_expert_payload(lyr, eid, rec_mv, unpack=unpack))
            finally:
                mv.release()
        return payloads, span_len

    def read_planned_span(
        self,
        layer_idx: int,
        span_start: int,
        span_end: int,
        items: Sequence[tuple[int, int, int, int]],
        *,
        unpack: bool = False,
        use_page_cache: bool = False,
    ) -> list[ExpertPayload]:
        """Read and deserialize one planned span safely from worker threads."""
        payloads, span_len = self._read_span_unlocked(
            int(layer_idx),
            int(span_start),
            int(span_end),
            items,
            unpack=unpack,
            use_page_cache=use_page_cache,
        )
        with self._lock:
            self.bytes_read += span_len
            self.read_calls += 1
        return payloads

    def read_planned_span_metal(
        self,
        layer_idx: int,
        span_start: int,
        span_end: int,
        items: Sequence[tuple[int, int, int, int]],
        *,
        unpack: bool = False,
        use_page_cache: bool = False,
    ) -> list[ExpertPayload]:
        """Read one planned span and construct compact ``MetalPackedMatrix`` buffers directly on worker threads."""
        if unpack or self._mm is not None:
            return self.read_planned_span(
                layer_idx,
                span_start,
                span_end,
                items,
                unpack=unpack,
                use_page_cache=use_page_cache,
            )
        import mlx.core as mx

        lyr = int(layer_idx)
        s0 = int(span_start)
        s1 = int(span_end)
        span_len = s1 - s0
        fd_use = self._fd_cached if (use_page_cache and self._fd_cached >= 0) else self._fd
        raw_span = os.pread(fd_use, span_len, s0)
        if len(raw_span) != span_len:
            raise IOError(f"Short contiguous pread for layer {lyr}: expected {span_len}, got {len(raw_span)}")
        z_u8, z_u32 = _get_zero_buffers()
        mv = memoryview(raw_span)
        payloads: list[ExpertPayload] = []
        try:
            for offset, length, crc32, eid in items:
                rel = int(offset) - s0
                rmv = mv[rel : rel + int(length)]
                if self.verify_crc and (zlib.crc32(rmv) & 0xFFFFFFFF) != crc32:
                    raise ValueError(f"CRC mismatch for expert {(lyr, eid)} in {self.path}")
                (n_proj,) = struct.unpack_from("<H", rmv, 0)
                pos = 2
                projs: dict[str, MetalPackedMatrix] = {}
                legacy_fallback = False
                for _ in range(n_proj):
                    nlen, plen = struct.unpack_from("<HI", rmv, pos)
                    pos += 6
                    name = bytes(rmv[pos : pos + nlen]).decode("utf-8")
                    pos += nlen
                    pmv = rmv[pos : pos + plen]
                    pos += plen
                    if len(pmv) < _PACKED_BIN_STRUCT.size or bytes(pmv[:4]) != _PACKED_BIN_MAGIC:
                        legacy_fallback = True
                        break
                    (
                        _magic,
                        out_d,
                        in_d,
                        bx10,
                        gs,
                        bdim,
                        seed_u32,
                        n_grp,
                        bm_len,
                        hi_len,
                        lo_len,
                    ) = _PACKED_BIN_STRUCT.unpack_from(pmv, 0)
                    expected_len = _PACKED_BIN_STRUCT.size + bm_len + (4 * n_grp) + hi_len + lo_len
                    if len(pmv) != expected_len:
                        legacy_fallback = True
                        break
                    ppos = _PACKED_BIN_STRUCT.size
                    hi_bitmask = bytes(pmv[ppos : ppos + bm_len]) if bm_len > 0 else b""
                    ppos += bm_len
                    scales_np = np.frombuffer(pmv[ppos : ppos + 2 * n_grp], dtype="<f2")
                    scales_mx = mx.array(scales_np)
                    ppos += 2 * n_grp
                    mins_np = np.frombuffer(pmv[ppos : ppos + 2 * n_grp], dtype="<f2")
                    mins_mx = mx.array(mins_np)
                    ppos += 2 * n_grp
                    hi_mx = (
                        mx.array(np.frombuffer(pmv[ppos : ppos + hi_len], dtype=np.uint8))
                        if hi_len > 0
                        else z_u8
                    )
                    ppos += hi_len
                    bits_val = float(bx10) / 10.0
                    if bits_val == 2.5:
                        lo_mx = (
                            mx.array(np.frombuffer(pmv[ppos : ppos + lo_len], dtype=np.uint8))
                            if lo_len > 0
                            else z_u8
                        )
                        words, prefix = _build_hi_mask_and_prefix(hi_bitmask, n_grp)
                        if words.size > 0:
                            mask_mx = mx.array(words.astype(np.uint32, copy=False))
                            pref_mx = mx.array(prefix.astype(np.uint32, copy=False))
                        else:
                            mask_mx = z_u32
                            pref_mx = z_u32
                    else:
                        lo_mx = z_u8
                        mask_mx = z_u32
                        pref_mx = z_u32
                    qmm_args = _build_qmm_args(
                        hi_mx,
                        scales_mx,
                        mins_mx,
                        (int(out_d), int(in_d)),
                        bits_val,
                        int(gs),
                        scales_np=scales_np,
                        mins_np=mins_np,
                        allow_views=False,
                    )
                    signs_mx = _get_rht_signs_mlx(in_d, seed_u32)
                    projs[name] = MetalPackedMatrix(
                        shape=(int(out_d), int(in_d)),
                        bits=bits_val,
                        group_size=int(gs),
                        block_dim=int(bdim),
                        seed=int(seed_u32),
                        n_groups_total=int(n_grp),
                        scales=scales_mx,
                        mins=mins_mx,
                        hi_packed=hi_mx,
                        lo_packed=lo_mx,
                        hi_mask_u32=mask_mx,
                        prefix_hi=pref_mx,
                        signs=signs_mx,
                        qmm_args=qmm_args,
                    )
                if legacy_fallback:
                    payloads.append(deserialize_expert_payload(lyr, int(eid), rmv, unpack=False))
                else:
                    m_exp = MetalExpertPayload(layer_idx=lyr, expert_idx=int(eid), projections=projs)
                    payloads.append(
                        ExpertPayload(
                            layer_idx=lyr,
                            expert_idx=int(eid),
                            projections={},
                            unpacked=None,
                            metal_packed=m_exp,
                        )
                    )
        finally:
            mv.release()
        with self._lock:
            self.bytes_read += span_len
            self.read_calls += 1
        return payloads

    def read_experts_contiguous(
        self,
        layer_idx: int,
        expert_ids: Sequence[int],
        *,
        unpack: bool = False,
        max_span_bytes: int = 24 * 1024 * 1024,
        max_gap_bytes: int = 65536,
        use_page_cache: bool = False,
        io_pool: Optional[ThreadPoolExecutor] = None,
    ) -> list[ExpertPayload]:
        """Coalesce nearby experts for ``layer_idx`` into contiguous ``os.pread`` spans (optionally parallel)."""
        lyr = int(layer_idx)
        spans = self.plan_contiguous_spans(
            lyr,
            expert_ids,
            max_span_bytes=max_span_bytes,
            max_gap_bytes=max_gap_bytes,
        )
        if not spans:
            return []

        payloads: list[ExpertPayload] = []
        total_bytes = 0
        total_calls = len(spans)
        if self._mm is None and io_pool is not None and len(spans) > 1:
            futs = [
                io_pool.submit(
                    self._read_span_unlocked,
                    lyr,
                    s0,
                    s1,
                    items,
                    unpack=unpack,
                    use_page_cache=use_page_cache,
                )
                for s0, s1, items in spans
            ]
            for fut in futs:
                p_list, span_len = fut.result()
                payloads.extend(p_list)
                total_bytes += span_len
        else:
            for s0, s1, items in spans:
                p_list, span_len = self._read_span_unlocked(
                    lyr,
                    s0,
                    s1,
                    items,
                    unpack=unpack,
                    use_page_cache=use_page_cache,
                )
                payloads.extend(p_list)
                total_bytes += span_len

        with self._lock:
            self.bytes_read += total_bytes
            self.read_calls += total_calls
        return payloads

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fd_cached >= 0 and self._fd_cached != self._fd:
            try:
                os.close(self._fd_cached)
            except OSError:
                pass
        self._fd_cached = -1
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> FermatMoEReader:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _fiedler_expert_order(n_experts: int, coact: Any) -> list[int]:
    """Return spectral Fiedler ordering minimizing contiguous NVMe span splits across co-activated experts."""
    n_e = int(n_experts)
    if n_e <= 2:
        return list(range(n_e))
    w = np.zeros((n_e, n_e), dtype=np.float64)
    if isinstance(coact, Mapping):
        for pair_k, val in coact.items():
            if not isinstance(pair_k, tuple) or len(pair_k) != 2:
                continue
            i, j = int(pair_k[0]), int(pair_k[1])
            if 0 <= i < n_e and 0 <= j < n_e and i != j and float(val) > 0.0:
                w[i, j] += float(val)
                w[j, i] += float(val)
    else:
        arr = np.asarray(coact, dtype=np.float64)
        if arr.shape == (n_e, n_e):
            w = np.maximum(0.0, 0.5 * (arr + arr.T))
            np.fill_diagonal(w, 0.0)
    if float(w.sum()) <= 0.0:
        return list(range(n_e))
    deg = w.sum(axis=1)
    inv_sqrt = np.where(deg > 0.0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    norm_laplacian = np.eye(n_e, dtype=np.float64) - (inv_sqrt[:, None] * w) * inv_sqrt[None, :]
    _, vecs = np.linalg.eigh(norm_laplacian)
    return [int(i) for i in np.argsort(inv_sqrt * vecs[:, 1], kind="mergesort").tolist()]


def reorder_archive_by_coactivation(
    src_archive: str | Path,
    dst_archive: str | Path,
    coactivation_by_layer: Mapping[int, Any],
    *,
    verify_crc: bool = False,
) -> dict[str, Any]:
    """Rewrite a `.fermat-moe` archive in per-layer spectral Fiedler order, copying bit-identical expert payloads."""
    src_p = Path(src_archive)
    dst_p = Path(dst_archive)
    in_place = src_p.resolve() == dst_p.resolve()
    permutations: dict[int, list[int]] = {}
    written = 0

    with FermatMoEReader(src_p, verify_crc=verify_crc) as reader:
        n_layers = int(reader.n_layers)
        n_experts = int(reader.n_experts)
        align = int(reader.align)
        meta = dict(reader.metadata)
        present_by_layer: dict[int, list[int]] = {}
        for lyr_i, eid_i in reader.list_experts():
            present_by_layer.setdefault(lyr_i, []).append(eid_i)

        target_p = dst_p if not in_place else dst_p.with_suffix(".reordered.tmp")
        with FermatMoEWriter(target_p, n_layers=n_layers, n_experts=n_experts, align=align) as writer:
            for lyr_i in range(n_layers):
                avail = set(present_by_layer.get(lyr_i, []))
                if not avail:
                    permutations[lyr_i] = []
                    continue
                coact_l = coactivation_by_layer.get(lyr_i, coactivation_by_layer.get(str(lyr_i)))  # type: ignore[arg-type]
                if coact_l is not None:
                    raw_order = _fiedler_expert_order(n_experts, coact_l)
                    order = [e for e in raw_order if e in avail] + sorted(avail - set(raw_order))
                else:
                    order = sorted(avail)
                permutations[lyr_i] = order
                for eid_i in order:
                    raw_blob = reader.read_expert_bytes(lyr_i, eid_i)
                    rec = reader._records.get((lyr_i, eid_i), {})
                    writer.write_expert_bytes(
                        lyr_i,
                        eid_i,
                        raw_blob,
                        packed_bytes=int(rec.get("packed_bytes", len(raw_blob))),
                    )
                    written += 1
            meta["layout_reordered"] = "spectral_fiedler_coactivation"
            writer.finalize(metadata=meta)
    if in_place:
        os.replace(target_p, dst_p)
    return {
        "src_path": str(src_p),
        "dst_path": str(dst_p),
        "experts_written": written,
        "n_layers": n_layers,
        "permutations": permutations,
    }


@dataclass
class _HotEntry:
    payload: ExpertPayload
    nbytes: int
    hits: int = 1
    pinned: bool = False


class HotExpertLRUCache:
    """Thread-safe byte-bounded L1 Metal/CPU LRU + optional bounded CPU-packed L2 pool."""

    def __init__(
        self,
        *,
        max_expert_cache_mb: float = 640.0,
        hot_pin_threshold: int = 0,
        resident_mode: Literal["packed", "metal"] = "packed",
        l2_cpu_cache_mb: float = 0.0,
        admission_policy: Literal["lru", "freq"] = "lru",
        on_evict: Optional[Callable[[tuple[int, int], ExpertPayload], None]] = None,
    ) -> None:
        if float(max_expert_cache_mb) <= 0.0:
            raise ValueError(f"max_expert_cache_mb must be > 0, got {max_expert_cache_mb}")
        if resident_mode not in ("packed", "metal"):
            raise ValueError(f"Unsupported resident_mode={resident_mode!r}; expected 'packed' or 'metal'")
        if admission_policy not in ("lru", "freq"):
            raise ValueError(f"Unsupported admission_policy={admission_policy!r}; expected 'lru' or 'freq'")
        self.max_bytes = int(round(float(max_expert_cache_mb) * (1024**2)))
        self.hot_pin_threshold = int(hot_pin_threshold)
        self.resident_mode = resident_mode
        self.admission_policy = admission_policy
        self._on_evict = on_evict
        self._lock = threading.RLock()
        self._entries: OrderedDict[tuple[int, int], _HotEntry] = OrderedDict()
        self._router_freq: dict[tuple[int, int], int] = {}
        self._freq_lookups = 0
        self._resident_bytes = 0
        self._peak_resident_bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._bypass_skips = 0
        self._l2_max_bytes = max(0, int(round(float(l2_cpu_cache_mb) * (1024**2))))
        self._l2_entries: OrderedDict[tuple[int, int], tuple[ExpertPayload, int]] = OrderedDict()
        self._l2_bytes = 0
        self._l2_hits = 0

    def _prepare_payload(self, payload: ExpertPayload) -> ExpertPayload:
        if self.resident_mode == "metal" and payload.metal_packed is None:
            return ExpertPayload(
                layer_idx=payload.layer_idx,
                expert_idx=payload.expert_idx,
                projections=payload.projections if self._l2_max_bytes > 0 else {},
                unpacked=None,
                metal_packed=payload.to_metal_packed(sync=False),
            )
        return payload

    def peek(self, layer_idx: int, expert_idx: int) -> Optional[ExpertPayload]:
        """Non-mutating L1 cache lookup used during hot-only speculative drafting."""
        key = (int(layer_idx), int(expert_idx))
        with self._lock:
            entry = self._entries.get(key)
            return entry.payload if entry is not None else None

    def _demote_to_l2_locked(self, key: tuple[int, int], payload: ExpertPayload) -> None:
        if self._l2_max_bytes <= 0:
            return
        cpu_pl = ExpertPayload(
            layer_idx=payload.layer_idx,
            expert_idx=payload.expert_idx,
            projections=payload.projections,
            unpacked=None,
            metal_packed=None,
        )
        nbytes = max(1, int(cpu_pl.nbytes))
        if nbytes > self._l2_max_bytes:
            return
        old = self._l2_entries.pop(key, None)
        if old is not None:
            self._l2_bytes -= old[1]
        while self._l2_bytes + nbytes > self._l2_max_bytes and self._l2_entries:
            _, (_, victim_b) = self._l2_entries.popitem(last=False)
            self._l2_bytes -= victim_b
        self._l2_entries[key] = (cpu_pl, nbytes)
        self._l2_entries.move_to_end(key, last=True)
        self._l2_bytes += nbytes

    def get(self, layer_idx: int, expert_idx: int) -> Optional[ExpertPayload]:
        key = (int(layer_idx), int(expert_idx))
        with self._lock:
            self._router_freq[key] = self._router_freq.get(key, 0) + 1
            self._freq_lookups += 1
            if self.admission_policy == "freq" and (self._freq_lookups & 4095) == 0:
                for fk in list(self._router_freq):
                    fv = self._router_freq[fk]
                    if fv > 1:
                        self._router_freq[fk] = max(1, fv >> 1)
            entry = self._entries.get(key)
            if entry is not None:
                entry.hits += 1
                if self.hot_pin_threshold > 0 and self._router_freq[key] >= self.hot_pin_threshold:
                    entry.pinned = True
                self._entries.move_to_end(key, last=True)
                self._hits += 1
                return entry.payload
            l2_hit = self._l2_entries.pop(key, None) if self._l2_max_bytes > 0 else None
            if l2_hit is not None:
                cpu_pl, l2_b = l2_hit
                self._l2_bytes -= l2_b
                self._l2_hits += 1
                prepared = self._prepare_payload(cpu_pl)
                nbytes = max(1, int(prepared.nbytes))
                if nbytes <= self.max_bytes:
                    auto_pin = bool(self.hot_pin_threshold > 0 and self._router_freq.get(key, 0) >= self.hot_pin_threshold)
                    self._evict_until_fit(needed=nbytes)
                    self._entries[key] = _HotEntry(payload=prepared, nbytes=nbytes, pinned=auto_pin)
                    self._resident_bytes += nbytes
                    if self._resident_bytes > self._peak_resident_bytes:
                        self._peak_resident_bytes = self._resident_bytes
                self._hits += 1
                return prepared
            self._misses += 1
            return None

    def record_miss(self, layer_idx: int, expert_idx: int) -> None:
        key = (int(layer_idx), int(expert_idx))
        with self._lock:
            self._router_freq[key] = self._router_freq.get(key, 0) + 1
            self._misses += 1

    def top_hot_experts(self, layer_idx: int, k: int = 8, *, min_freq: int = 1) -> list[int]:
        """Return up to ``k`` most frequently routed expert IDs observed for ``layer_idx``."""
        lyr = int(layer_idx)
        mf = max(1, int(min_freq))
        with self._lock:
            cands = [(freq, eid) for (l_i, eid), freq in self._router_freq.items() if l_i == lyr and freq >= mf]
        cands.sort(reverse=True)
        return [eid for _, eid in cands[: max(0, int(k))]]

    def record_router_freqs(self, layer_idx: int, counts: Mapping[int, int]) -> None:
        """Accumulate batch/prefill routing token counts so frequency admission reflects true skew."""
        lyr = int(layer_idx)
        with self._lock:
            for eid, cnt in counts.items():
                c = int(cnt)
                if c <= 0:
                    continue
                key = (lyr, int(eid))
                self._router_freq[key] = self._router_freq.get(key, 0) + c
                self._freq_lookups += c
            if self.admission_policy == "freq" and self._freq_lookups >= 131072:
                # Keep long-running servers responsive to topic shifts without wiping skew.
                self._freq_lookups >>= 1
                for fk in list(self._router_freq):
                    fv = self._router_freq[fk]
                    if fv > 1:
                        self._router_freq[fk] = max(1, fv >> 1)

    def export_hot_experts(self, top_k_per_layer: int = 32, *, min_freq: int = 2) -> dict[str, list[int]]:
        """Export per-layer frequency-ranked hot expert IDs for warm-start persistence."""
        k = max(1, int(top_k_per_layer))
        mf = max(1, int(min_freq))
        by_layer: dict[int, list[tuple[int, int]]] = {}
        with self._lock:
            for (l_i, eid), freq in self._router_freq.items():
                if freq >= mf:
                    by_layer.setdefault(l_i, []).append((freq, eid))
        out: dict[str, list[int]] = {}
        for l_i in sorted(by_layer):
            ranked = sorted(by_layer[l_i], reverse=True)[:k]
            out[str(l_i)] = [eid for _, eid in ranked]
        return out

    def put(self, payload: ExpertPayload, *, pinned: bool = False) -> ExpertPayload:
        prepared = self._prepare_payload(payload)
        key = (int(prepared.layer_idx), int(prepared.expert_idx))
        nbytes = max(1, int(prepared.nbytes))
        with self._lock:
            if key in self._entries:
                old = self._entries.pop(key)
                self._resident_bytes -= old.nbytes
                pinned = pinned or old.pinned
            if self._l2_max_bytes > 0:
                l2_dup = self._l2_entries.pop(key, None)
                if l2_dup is not None:
                    self._l2_bytes -= l2_dup[1]
            if nbytes > self.max_bytes:
                raise ValueError(f"Single expert ({nbytes} B) exceeds max_expert_cache_bytes ({self.max_bytes} B)")

            auto_pin = bool(self.hot_pin_threshold > 0 and self._router_freq.get(key, 0) >= self.hot_pin_threshold)
            entry = _HotEntry(payload=prepared, nbytes=nbytes, pinned=bool(pinned or auto_pin))
            self._evict_until_fit(needed=nbytes)
            self._entries[key] = entry
            self._resident_bytes += nbytes
            if self._resident_bytes > self._peak_resident_bytes:
                self._peak_resident_bytes = self._resident_bytes
            return prepared

    def put_if_absent(self, payload: ExpertPayload, *, pinned: bool = False) -> ExpertPayload:
        key = (int(payload.layer_idx), int(payload.expert_idx))
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                return existing.payload
        return self.put(payload, pinned=pinned)

    def seed_hot_priors(
        self,
        hot_experts_by_layer: Mapping[Any, Sequence[int]],
        *,
        prior_weight: int = 16,
    ) -> int:
        """Seed router frequency counters from profiled offline co-activation / routing priors."""
        seeded = 0
        w_min = max(1, int(prior_weight))
        with self._lock:
            for lyr_raw, eids in hot_experts_by_layer.items():
                lyr_i = int(lyr_raw)
                for eid_raw in eids:
                    key = (lyr_i, int(eid_raw))
                    if self._router_freq.get(key, 0) < w_min:
                        self._router_freq[key] = w_min
                        seeded += 1
        return seeded

    def admit_or_prepare(self, payload: ExpertPayload, *, pinned: bool = False) -> ExpertPayload:
        """Admit payload under L1 policy (`lru` always inserts; `freq` bypasses one-hit cold scans)."""
        if self.admission_policy != "freq":
            return self.put_if_absent(payload, pinned=pinned)
        key = (int(payload.layer_idx), int(payload.expert_idx))
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                return existing.payload
        prepared = self._prepare_payload(payload)
        nbytes = max(1, int(prepared.nbytes))
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                return existing.payload
            if nbytes > self.max_bytes:
                self._bypass_skips += 1
                return prepared
            auto_pin = bool(self.hot_pin_threshold > 0 and self._router_freq.get(key, 0) >= self.hot_pin_threshold)
            if self._resident_bytes + nbytes <= self.max_bytes:
                if self._l2_max_bytes > 0:
                    l2_dup = self._l2_entries.pop(key, None)
                    if l2_dup is not None:
                        self._l2_bytes -= l2_dup[1]
                self._entries[key] = _HotEntry(payload=prepared, nbytes=nbytes, pinned=bool(pinned or auto_pin))
                self._resident_bytes += nbytes
                if self._resident_bytes > self._peak_resident_bytes:
                    self._peak_resident_bytes = self._resident_bytes
                return prepared

            new_freq = int(self._router_freq.get(key, 1))
            cands: list[tuple[int, tuple[int, int]]] = []
            for ck, cent in self._entries.items():
                if not cent.pinned:
                    cands.append((int(self._router_freq.get(ck, 1)), ck))
                    if len(cands) >= 32:
                        break
            if not cands:
                self._bypass_skips += 1
                return prepared
            cands.sort(key=lambda item: item[0])
            if new_freq <= cands[0][0]:
                self._bypass_skips += 1
                return prepared
            for _, vkey in cands:
                if self._resident_bytes + nbytes <= self.max_bytes:
                    break
                victim = self._entries.pop(vkey, None)
                if victim is None:
                    continue
                self._resident_bytes -= victim.nbytes
                self._evictions += 1
                self._demote_to_l2_locked(vkey, victim.payload)
                if self._on_evict is not None:
                    self._on_evict(vkey, victim.payload)
            if self._resident_bytes + nbytes > self.max_bytes:
                self._evict_until_fit(needed=nbytes)
            if self._resident_bytes + nbytes <= self.max_bytes:
                if self._l2_max_bytes > 0:
                    l2_dup = self._l2_entries.pop(key, None)
                    if l2_dup is not None:
                        self._l2_bytes -= l2_dup[1]
                self._entries[key] = _HotEntry(payload=prepared, nbytes=nbytes, pinned=bool(pinned or auto_pin))
                self._resident_bytes += nbytes
                if self._resident_bytes > self._peak_resident_bytes:
                    self._peak_resident_bytes = self._resident_bytes
                return prepared
            self._bypass_skips += 1
            return prepared

    def pin(self, layer_idx: int, expert_idx: int, pinned: bool = True) -> bool:
        key = (int(layer_idx), int(expert_idx))
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return False
            entry.pinned = bool(pinned)
            return True

    def _evict_until_fit(self, *, needed: int) -> None:
        for allow_pinned in (False, True):
            if self._resident_bytes + needed <= self.max_bytes:
                return
            for victim_key in list(self._entries.keys()):
                victim = self._entries[victim_key]
                if not allow_pinned and victim.pinned:
                    continue
                self._entries.pop(victim_key)
                self._resident_bytes -= victim.nbytes
                self._evictions += 1
                self._demote_to_l2_locked(victim_key, victim.payload)
                if self._on_evict is not None:
                    self._on_evict(victim_key, victim.payload)
                if self._resident_bytes + needed <= self.max_bytes:
                    return

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._resident_bytes = 0
            self._l2_entries.clear()
            self._l2_bytes = 0
        if self.resident_mode == "metal":
            import mlx.core as mx

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            tot = self._hits + self._misses
            pinned_n = sum(1 for e in self._entries.values() if e.pinned)
            return {
                "resident_mode": self.resident_mode,
                "resident_experts": len(self._entries),
                "pinned_experts": pinned_n,
                "resident_bytes": self._resident_bytes,
                "resident_mb": round(self._resident_bytes / (1024**2), 3),
                "peak_resident_bytes": self._peak_resident_bytes,
                "peak_resident_mb": round(self._peak_resident_bytes / (1024**2), 3),
                "max_bytes": self.max_bytes,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(float(self._hits) / max(tot, 1), 4),
                "evictions": self._evictions,
                "bypass_skips": self._bypass_skips,
                "admission_policy": self.admission_policy,
                "l2_experts": len(self._l2_entries),
                "l2_resident_mb": round(self._l2_bytes / (1024**2), 3),
                "l2_hits": self._l2_hits,
            }


class ExpertPrefetcher:
    """Async single-flight layer-ahead expert prefetcher + HotExpertLRUCache coordinator."""

    def __init__(
        self,
        reader: FermatMoEReader,
        *,
        max_expert_cache_mb: float = 640.0,
        hot_pin_threshold: int = 0,
        resident_mode: Literal["packed", "metal"] = "packed",
        prefetch_workers: int = 6,
        unpack_on_read: bool = False,
        l2_cpu_cache_mb: float = 0.0,
        admission_policy: Literal["lru", "freq"] = "lru",
    ) -> None:
        self.reader = reader
        self.cache = HotExpertLRUCache(
            max_expert_cache_mb=max_expert_cache_mb,
            hot_pin_threshold=hot_pin_threshold,
            resident_mode=resident_mode,
            l2_cpu_cache_mb=l2_cpu_cache_mb,
            admission_policy=admission_policy,
        )
        self.unpack_on_read = bool(unpack_on_read)
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(prefetch_workers)), thread_name_prefix="fermat-moe-io")
        self._lock = threading.Lock()
        self._inflight: dict[tuple[int, int], Future[ExpertPayload]] = {}
        self._lookahead_layer: int = -1
        self._lookahead_by_eid: dict[int, Future[list[ExpertPayload]]] = {}
        self._lookahead_futs: list[Future[list[ExpertPayload]]] = []
        self._prefetch_submitted = 0
        self._prefetch_hits = 0
        self._prefetch_wasted = 0
        self._sync_loads = 0
        self._load_s_total = 0.0
        self._closed = False
        self.cancel_event: Optional[threading.Event] = None
        self.on_prefill_layer: Optional[Callable[[int, int, int], None]] = None
        self.last_token_logits_only: bool = False
        self.hot_only_mode: bool = False
        self.adaptive_topk_min: int = 0
        self.adaptive_topk_prob_threshold: float = 0.0

    def _load_one(self, layer_idx: int, expert_idx: int, *, use_page_cache: bool = False) -> ExpertPayload:
        t0 = time.perf_counter()
        if hasattr(self.reader, "_fd_cached"):
            payload = self.reader.read_expert(
                layer_idx,
                expert_idx,
                unpack=self.unpack_on_read,
                use_page_cache=use_page_cache,
            )
        else:
            payload = self.reader.read_expert(layer_idx, expert_idx, unpack=self.unpack_on_read)
        dt = time.perf_counter() - t0
        with self._lock:
            self._load_s_total += dt
        return payload

    def flush_stale_prefetches(self, current_layer_idx: int) -> int:
        """Discard unused speculative futures from earlier layers so ``_inflight`` stays bounded."""
        lyr = int(current_layer_idx)
        discarded = 0
        stale_la: list[Future[list[ExpertPayload]]] = []
        with self._lock:
            stale = [k for k in self._inflight if k[0] < lyr]
            for k in stale:
                fut = self._inflight.pop(k)
                fut.cancel()
                self._prefetch_wasted += 1
                discarded += 1
            if self._lookahead_layer >= 0 and (self._lookahead_layer < lyr or lyr == 0):
                stale_la = self._lookahead_futs
                self._lookahead_futs = []
                self._lookahead_by_eid = {}
                self._lookahead_layer = -1
        for lf in stale_la:
            if not lf.done():
                lf.cancel()
        return discarded

    def cancel_lookahead(self) -> None:
        """Cancel any pending lookahead span futures and clear lookahead state."""
        with self._lock:
            futs = self._lookahead_futs
            self._lookahead_futs = []
            self._lookahead_by_eid = {}
            self._lookahead_layer = -1
        for lf in futs:
            if not lf.done():
                lf.cancel()

    def _span_read_fn(self) -> Any:
        if (
            self.cache.resident_mode == "metal"
            and self.cache._l2_max_bytes == 0
            and not self.unpack_on_read
            and getattr(self.reader, "_mm", None) is None
            and hasattr(self.reader, "read_planned_span_metal")
        ):
            return self.reader.read_planned_span_metal
        return self.reader.read_planned_span

    def submit_lookahead_spans(
        self,
        layer_idx: int,
        expert_ids: Sequence[int],
        *,
        use_page_cache: bool = False,
    ) -> int:
        """Schedule coalesced background reads for next-layer lookahead cold candidates."""
        if self._closed or not hasattr(self.reader, "plan_contiguous_spans") or getattr(self.reader, "_mm", None) is not None:
            return 0
        lyr = int(layer_idx)
        self.cancel_lookahead()
        cold = [
            int(e)
            for e in dict.fromkeys(int(x) for x in expert_ids)
            if self.cache.peek(lyr, int(e)) is None and self.reader.has_expert(lyr, int(e))
        ]
        if not cold:
            return 0
        spans = self.reader.plan_contiguous_spans(lyr, cold)
        if not spans:
            return 0
        read_fn = self._span_read_fn()
        by_eid: dict[int, Future[list[ExpertPayload]]] = {}
        futs: list[Future[list[ExpertPayload]]] = []
        with self._lock:
            if self._closed:
                return 0
            for s0, s1, items in spans:
                fut = self._pool.submit(
                    read_fn,
                    lyr,
                    s0,
                    s1,
                    items,
                    unpack=self.unpack_on_read,
                    use_page_cache=use_page_cache,
                )
                futs.append(fut)
                for _, _, _, eid_i in items:
                    by_eid[int(eid_i)] = fut
            stale_futs = self._lookahead_futs
            self._lookahead_layer = lyr
            self._lookahead_by_eid = by_eid
            self._lookahead_futs = futs
            self._prefetch_submitted += len(cold)
        for sf in stale_futs:
            if not sf.done():
                sf.cancel()
        return len(cold)

    def take_lookahead_for_layer(
        self,
        layer_idx: int,
    ) -> tuple[dict[int, Future[list[ExpertPayload]]], list[Future[list[ExpertPayload]]]]:
        """Atomically take any active lookahead futures matching ``layer_idx`` (canceling stale ones)."""
        lyr = int(layer_idx)
        stale_futs: list[Future[list[ExpertPayload]]] = []
        with self._lock:
            if self._lookahead_layer == lyr:
                by_eid = self._lookahead_by_eid
                futs = self._lookahead_futs
                self._lookahead_by_eid = {}
                self._lookahead_futs = []
                self._lookahead_layer = -1
                return by_eid, futs
            if self._lookahead_futs:
                stale_futs = self._lookahead_futs
                self._lookahead_futs = []
                self._lookahead_by_eid = {}
            self._lookahead_layer = -1
        for sf in stale_futs:
            if not sf.done():
                sf.cancel()
        return {}, []

    def submit_cold_eids(
        self,
        layer_idx: int,
        missing_eids: Sequence[int],
        *,
        use_page_cache: bool = True,
    ) -> tuple[dict[int, Future[ExpertPayload]], list[Future[list[ExpertPayload]]], list[tuple[int, int]]]:
        """Dispatch already-verified cold misses onto the worker pool without re-probing L1 counters."""
        lyr = int(layer_idx)
        pending_single: dict[int, Future[ExpertPayload]] = {}
        claimed_keys: list[tuple[int, int]] = []
        span_futs: list[Future[list[ExpertPayload]]] = []
        clean_eids = list(dict.fromkeys(int(e) for e in missing_eids))
        if not clean_eids:
            return pending_single, span_futs, claimed_keys

        read_fn = self._span_read_fn()
        min_span_eids = 1 if getattr(read_fn, "__name__", "") == "read_planned_span_metal" else 2
        if len(clean_eids) >= min_span_eids and hasattr(self.reader, "plan_contiguous_spans") and getattr(self.reader, "_mm", None) is None:
            with self._lock:
                self._sync_loads += len(clean_eids)
            for s0, s1, items in self.reader.plan_contiguous_spans(lyr, clean_eids):
                span_futs.append(
                    self._pool.submit(
                        read_fn,
                        lyr,
                        s0,
                        s1,
                        items,
                        unpack=self.unpack_on_read,
                        use_page_cache=use_page_cache,
                    )
                )
        elif len(clean_eids) >= 2 and hasattr(self.reader, "read_experts_contiguous"):
            with self._lock:
                self._sync_loads += len(clean_eids)
            span_futs.append(
                self._pool.submit(
                    self.reader.read_experts_contiguous,
                    lyr,
                    clean_eids,
                    unpack=self.unpack_on_read,
                    use_page_cache=use_page_cache,
                )
            )
        else:
            for eid in clean_eids:
                key = (lyr, eid)
                with self._lock:
                    fut = self._inflight.get(key)
                    if fut is not None:
                        self._prefetch_hits += 1
                    else:
                        fut = self._pool.submit(self._load_one, lyr, eid, use_page_cache=use_page_cache)
                        self._inflight[key] = fut
                        self._sync_loads += 1
                pending_single[eid] = fut
                claimed_keys.append(key)
        return pending_single, span_futs, claimed_keys

    def _collect_cold_raw(
        self,
        pending_single: Mapping[int, Future[ExpertPayload]],
        span_futs: Sequence[Future[list[ExpertPayload]]],
        claimed_keys: Sequence[tuple[int, int]],
    ) -> dict[int, ExpertPayload]:
        raw_map: dict[int, ExpertPayload] = {}
        try:
            for eid, fut in pending_single.items():
                raw_map[int(eid)] = fut.result()
            for sfut in span_futs:
                for payload in sfut.result():
                    raw_map[int(payload.expert_idx)] = payload
        finally:
            if claimed_keys:
                with self._lock:
                    for key in claimed_keys:
                        self._inflight.pop(key, None)
        return raw_map

    def prefetch_layer(self, layer_idx: int, expert_ids: Sequence[int]) -> list[tuple[int, int]]:
        """Schedule non-blocking background reads for ``(layer_idx, eid)`` not currently hot in cache."""
        if self._closed:
            return []
        scheduled: list[tuple[int, int]] = []
        with self._lock:
            for eid in expert_ids:
                key = (int(layer_idx), int(eid))
                with self.cache._lock:
                    already_hot = key in self.cache._entries
                if already_hot or key in self._inflight or not self.reader.has_expert(*key):
                    continue
                self._inflight[key] = self._pool.submit(self._load_one, key[0], key[1])
                self._prefetch_submitted += 1
                scheduled.append(key)
        return scheduled

    def split_hot_and_submit_cold(
        self,
        layer_idx: int,
        expert_ids: Sequence[int],
        *,
        use_page_cache: bool = True,
    ) -> tuple[
        dict[int, ExpertPayload],
        dict[int, Future[ExpertPayload]],
        list[Future[list[ExpertPayload]]],
        list[tuple[int, int]],
    ]:
        """Resolve L1/L2 cached experts immediately and dispatch parallel cold spans onto ``_pool``."""
        lyr = int(layer_idx)
        hot_map: dict[int, ExpertPayload] = {}
        pending_single: dict[int, Future[ExpertPayload]] = {}
        claimed_keys: list[tuple[int, int]] = []
        missing_eids: list[int] = []
        seen: set[int] = set()

        for raw_eid in expert_ids:
            eid = int(raw_eid)
            if eid in seen:
                continue
            seen.add(eid)
            cached = self.cache.get(lyr, eid)
            if cached is not None:
                hot_map[eid] = cached
                continue
            key = (lyr, eid)
            with self._lock:
                fut = self._inflight.get(key)
                if fut is not None:
                    self._prefetch_hits += 1
                    pending_single[eid] = fut
                    claimed_keys.append(key)
                else:
                    missing_eids.append(eid)

        cold_single, span_futs, cold_claimed = self.submit_cold_eids(
            lyr,
            missing_eids,
            use_page_cache=use_page_cache,
        )
        pending_single.update(cold_single)
        claimed_keys.extend(cold_claimed)
        return hot_map, pending_single, span_futs, claimed_keys

    def finish_cold_loads(
        self,
        pending_single: Mapping[int, Future[ExpertPayload]],
        span_futs: Sequence[Future[list[ExpertPayload]]],
        claimed_keys: Sequence[tuple[int, int]],
    ) -> dict[int, ExpertPayload]:
        """Collect in-flight single/span reads, promote into L1 cache, and release inflight locks."""
        raw_map = self._collect_cold_raw(pending_single, span_futs, claimed_keys)
        return {eid: self.cache.admit_or_prepare(payload) for eid, payload in raw_map.items()}

    def get_or_load_experts(
        self,
        layer_idx: int,
        expert_ids: Sequence[int],
        *,
        use_page_cache: bool = False,
    ) -> dict[int, ExpertPayload]:
        """Return all requested experts for ``layer_idx``, coalescing multi-expert misses into parallel spans."""
        hot_map, pending_single, span_futs, claimed_keys = self.split_hot_and_submit_cold(
            layer_idx,
            expert_ids,
            use_page_cache=use_page_cache,
        )
        if not pending_single and not span_futs:
            return hot_map
        cold_map = self.finish_cold_loads(pending_single, span_futs, claimed_keys)
        hot_map.update(cold_map)
        return hot_map

    def stats(self) -> dict[str, Any]:
        c_stats = self.cache.stats()
        with self._lock:
            return {
                **c_stats,
                "prefetch_submitted": self._prefetch_submitted,
                "prefetch_hits": self._prefetch_hits,
                "prefetch_wasted": self._prefetch_wasted,
                "sync_loads": self._sync_loads,
                "io_load_ms_total": round(self._load_s_total * 1000.0, 3),
                "reader_bytes_read": self.reader.bytes_read,
                "reader_calls": self.reader.read_calls,
                "reader_nocache": self.reader.nocache_enabled,
                "io_mode": self.reader.io_mode,
            }

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.cancel_lookahead()
            with self._lock:
                for fut in self._inflight.values():
                    fut.cancel()
                self._inflight.clear()
            self._pool.shutdown(wait=True)

    def __enter__(self) -> ExpertPrefetcher:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class StreamingSwitchGLU:
    """Drop-in Metal streaming MoE FFN layer backed by ``ExpertPrefetcher`` + ``HotExpertLRUCache``."""

    def __init__(
        self,
        *,
        layer_idx: int,
        prefetcher: ExpertPrefetcher,
        top_k: int = 8,
        norm_topk_prob: bool = True,
        shared_expert: Optional[Callable[[Any], Any]] = None,
        n_layers_total: Optional[int] = None,
        prefetch_top_k: int = 8,
        num_experts: Optional[int] = None,
        prefetch_ahead: bool = True,
        next_gate: Optional[Callable[[Any], Any]] = None,
        router_lookahead: bool = True,
        gate_module: Optional[Callable[[Any], Any]] = None,
    ) -> None:
        self.layer_idx = int(layer_idx)
        self.prefetcher = prefetcher
        self.top_k = int(top_k)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.shared_expert = shared_expert
        self.n_layers_total = int(n_layers_total) if n_layers_total is not None else prefetcher.reader.n_layers
        self.prefetch_top_k = max(int(prefetch_top_k), self.top_k)
        self.num_experts = int(num_experts) if num_experts is not None else int(prefetcher.reader.n_experts)
        self.prefetch_ahead = bool(prefetch_ahead)
        self.next_gate = next_gate
        self.router_lookahead = bool(router_lookahead)
        self.gate_module = gate_module
        self.lookahead_k = min(int(os.environ.get("FERMAT_MOE_L1_LOOKAHEAD_K", "8")), int(self.num_experts))
        self._hc_lookahead_active: bool = False
        self._pending_next_idx: Optional[Any] = None

    def _select_adaptive_slots(
        self,
        flat_x: Any,
        eids_1d: Sequence[int],
        scores: Optional[Any],
    ) -> tuple[list[int], float, Optional[Any]]:
        """Keep top `min_k` slots, any L1-resident slot (zero I/O), and cold slots with prob >= threshold."""
        import mlx.core as mx

        thr = float(getattr(self.prefetcher, "adaptive_topk_prob_threshold", 0.0))
        min_k = int(getattr(self.prefetcher, "adaptive_topk_min", 0))
        if thr <= 0.0 or min_k <= 0 or min_k >= self.top_k:
            return list(range(self.top_k)), 1.0, scores
        if scores is not None:
            raw_w = scores.reshape(-1, self.top_k).astype(mx.float32)[0]
        elif self.gate_module is not None:
            try:
                g_out = self.gate_module(flat_x)
                if isinstance(g_out, tuple) and len(g_out) == 2:
                    raw_w = g_out[1].reshape(-1, self.top_k).astype(mx.float32)[0]
                else:
                    idx_mx = mx.array([list(eids_1d)], dtype=mx.int32)
                    raw_w = mx.softmax(
                        mx.take_along_axis(g_out.reshape(1, -1).astype(mx.float32), idx_mx, axis=-1),
                        axis=-1,
                    )[0]
            except Exception:
                return list(range(self.top_k)), 1.0, scores
        else:
            return list(range(self.top_k)), 1.0, scores

        w_np = np.asarray(raw_w, dtype=np.float32).reshape(-1)[: self.top_k]
        w_sum = float(w_np.sum())
        p_vec = (w_np / w_sum) if (self.norm_topk_prob and w_sum > 1e-9) else w_np
        ranked = sorted(range(self.top_k), key=lambda s: float(p_vec[s]), reverse=True)
        kept_set: set[int] = set()
        for rank, slot in enumerate(ranked):
            eid = int(eids_1d[slot])
            if rank < min_k or float(p_vec[slot]) >= thr or self.prefetcher.cache.peek(self.layer_idx, eid) is not None:
                kept_set.add(slot)
        if len(kept_set) >= self.top_k:
            return list(range(self.top_k)), 1.0, scores
        kept_slots = [s for s in range(self.top_k) if s in kept_set]
        if scores is not None:
            keep_mask = mx.array([1.0 if s in kept_set else 0.0 for s in range(self.top_k)], dtype=mx.float32)
            masked_scores = scores.reshape(-1, self.top_k).astype(mx.float32) * keep_mask
            return kept_slots, 1.0, masked_scores
        p_kept = float(sum(float(p_vec[s]) for s in kept_slots))
        renorm = (1.0 / max(p_kept, 1e-6)) if (self.norm_topk_prob and 0.0 < p_kept < 1.0) else 1.0
        return kept_slots, renorm, None

    def _next_layer_candidates(self, flat_x: Any, next_lyr: int, override: Optional[Sequence[int]]) -> list[int]:
        if override is not None:
            return [int(e) for e in override]
        if not self._hc_lookahead_active:
            hot_wide = self.prefetcher.cache.top_hot_experts(next_lyr, max(32, self.prefetch_top_k), min_freq=2)
            if len(hot_wide) >= 2:
                # Without HC lookahead, next_gate sees the wrong residual stream; prefetch only top uncached hot experts.
                uncached = [e for e in hot_wide if self.prefetcher.cache.peek(next_lyr, e) is None]
                return uncached[: min(4, len(uncached))]
            hot = hot_wide[: self.prefetch_top_k]
        else:
            hot = self.prefetcher.cache.top_hot_experts(next_lyr, self.prefetch_top_k, min_freq=2)
        if self.next_gate is None or (hot and not self.router_lookahead):
            return hot
        try:
            import mlx.core as mx

            logits = self.next_gate(flat_x[-1:])
            k_probe = min(self.top_k, int(logits.shape[-1]))
            if k_probe <= 0:
                return hot
            top_ids = mx.argpartition(-logits, kth=k_probe - 1, axis=-1)[0, :k_probe]
            mx.eval(top_ids)
            router_ids = [int(e) for e in np.asarray(top_ids, dtype=np.int64).tolist()]
        except Exception:
            router_ids = []
        merged: list[int] = []
        seen: set[int] = set()
        for eid in router_ids + hot:
            if eid not in seen:
                seen.add(eid)
                merged.append(eid)
                if len(merged) >= self.prefetch_top_k:
                    break
        return merged

    def _check_cancel(self) -> None:
        ev = getattr(self.prefetcher, "cancel_event", None)
        if ev is not None and ev.is_set():
            raise MoEStreamingCancelled("Generation cancelled during MoE streaming")

    def __call__(
        self,
        x: Any,
        indices: Any,
        scores: Optional[Any] = None,
        *,
        next_layer_candidates: Optional[Sequence[int]] = None,
    ) -> Any:
        """Compute Metal-streamed top-k MoE SwiGLU output (weighted if `scores` given, else `(..., k, D)`)."""
        mx, _ = _get_mlx_mods()

        self._check_cancel()
        orig_shape = x.shape
        hidden = int(orig_shape[-1])
        flat_x = x.reshape(-1, hidden)
        n_tok = int(flat_x.shape[0])
        is_hot_only = bool(getattr(self.prefetcher, "hot_only_mode", False))
        lookahead_eids_next: list[int] = []
        use_zs_la = bool(
            n_tok == 1
            and self.prefetch_ahead
            and self.router_lookahead
            and not self._hc_lookahead_active
            and not is_hot_only
            and self.next_gate is not None
            and (self.layer_idx + 1) < self.n_layers_total
            and self.lookahead_k > 0
        )
        if n_tok == 1 and self._pending_next_idx is not None and not is_hot_only:
            pending_n = self._pending_next_idx
            self._pending_next_idx = None
            both_np = np.asarray(
                mx.concatenate([indices.reshape(-1), pending_n.reshape(-1)], axis=0),
                dtype=np.int64,
            )
            flat_idx = both_np[: self.top_k].reshape(1, self.top_k)
            lookahead_eids_next = [int(e) for e in both_np[self.top_k :]]
        elif use_zs_la:
            self._pending_next_idx = None
            # Piggyback next_gate(flat_x) into layer L's single GPU->CPU indices sync (zero extra barrier!).
            k_la = min(int(self.lookahead_k), int(self.num_experts))
            ng_logits = self.next_gate(flat_x)
            ng_ids = mx.argpartition(-ng_logits, kth=k_la - 1, axis=-1)[0, :k_la]
            both_np = np.asarray(
                mx.concatenate(
                    [indices.reshape(-1).astype(mx.int32), ng_ids.astype(mx.int32)],
                    axis=0,
                ),
                dtype=np.int64,
            )
            flat_idx = both_np[: self.top_k].reshape(1, self.top_k)
            lookahead_eids_next = [int(e) for e in both_np[self.top_k :]]
        else:
            self._pending_next_idx = None
            if n_tok != 1 or is_hot_only:
                self.prefetcher.cancel_lookahead()
            flat_idx = np.asarray(indices, dtype=np.int64).reshape(-1, self.top_k)
        rot_cache: dict[tuple[int, int, int], Any] = {}
        metal_ok = _use_metal_kernels()
        work_dt = flat_x.dtype if flat_x.dtype in (mx.float16, mx.float32) else mx.float16

        def _shared_xrot(payload: Any, row_idx: Any = None) -> Any:
            if not metal_ok or n_tok > 16:
                return None
            m_p = getattr(payload, "metal_packed", None)
            projs = getattr(m_p, "projections", None) if m_p is not None else getattr(payload, "projections", None)
            if not projs or "gate_proj" not in projs or "up_proj" not in projs:
                return None
            gm = projs["gate_proj"]
            um = projs["up_proj"]
            if int(gm.seed) != int(um.seed) or int(gm.block_dim) != int(um.block_dim):
                return None
            rkey = (int(gm.shape[1]), int(gm.seed) & 0xFFFFFFFF, int(gm.block_dim))
            xr = rot_cache.get(rkey)
            if xr is None:
                signs = getattr(gm, "signs", None)
                if signs is None:
                    signs = _get_rht_signs_mlx(rkey[0], rkey[1])
                fx = flat_x if flat_x.dtype == work_dt else flat_x.astype(work_dt)
                xr = _apply_rht_mlx(fx, signs, rkey[2])
                rot_cache[rkey] = xr
            return xr[row_idx] if row_idx is not None else xr

        if n_tok == 1 and getattr(self.prefetcher, "hot_only_mode", False):
            eids_1d = [int(e) for e in flat_idx[0]]
            res_pls = [self.prefetcher.cache.peek(self.layer_idx, eid) for eid in eids_1d]
            slot_outs: dict[int, Any] = {
                slot: forward_swiglu_mlx(flat_x, pl, x_rot_shared=_shared_xrot(pl))[0]
                for slot, pl in enumerate(res_pls)
                if pl is not None
            }
            n_res = len(slot_outs)
            if scores is None:
                if n_res == 0:
                    y_hot = mx.zeros((*orig_shape[:-1], self.top_k, hidden), dtype=x.dtype)
                else:
                    scale_miss = min(2.5, float(self.top_k) / float(n_res)) if n_res < self.top_k else 1.0
                    zero_row = mx.zeros((hidden,), dtype=x.dtype)
                    rows_out = [
                        (
                            (slot_outs[s] * scale_miss).astype(x.dtype)
                            if (s in slot_outs and scale_miss != 1.0)
                            else slot_outs[s].astype(x.dtype)
                            if s in slot_outs
                            else zero_row
                        )
                        for s in range(self.top_k)
                    ]
                    y_hot = mx.stack(rows_out, axis=0).reshape(*orig_shape[:-1], self.top_k, hidden)
                return y_hot
            if n_res == 0:
                acc = mx.zeros((1, hidden), dtype=mx.float32)
            else:
                flat_scores = scores.reshape(-1, self.top_k).astype(mx.float32)
                keep_mask = mx.array([1.0 if s in slot_outs else 0.0 for s in range(self.top_k)], dtype=mx.float32)
                w_masked = flat_scores[0] * keep_mask
                if self.norm_topk_prob:
                    w_sum = mx.sum(w_masked, axis=-1, keepdims=True)
                    w_masked = w_masked / mx.maximum(w_sum, mx.array(1e-9, dtype=mx.float32))
                zero_f32 = mx.zeros((hidden,), dtype=mx.float32)
                ys_f32 = mx.stack(
                    [slot_outs[s].astype(mx.float32) if s in slot_outs else zero_f32 for s in range(self.top_k)],
                    axis=0,
                )
                acc = mx.sum(ys_f32 * w_masked[:, None], axis=0, keepdims=True)
            if self.shared_expert is not None:
                acc = acc + self.shared_expert(flat_x).astype(mx.float32)
            out = acc.reshape(orig_shape)
            return out.astype(x.dtype) if out.dtype != x.dtype else out

        self.prefetcher.flush_stale_prefetches(self.layer_idx)
        next_lyr = self.layer_idx + 1
        use_staged_la = bool(n_tok == 1 and self.prefetch_ahead and (self._hc_lookahead_active or use_zs_la))
        if (
            n_tok == 1
            and self.prefetch_ahead
            and not self._hc_lookahead_active
            and not use_zs_la
            and next_lyr < self.n_layers_total
        ):
            cands = self._next_layer_candidates(flat_x, next_lyr, next_layer_candidates)
            if cands:
                self.prefetcher.prefetch_layer(next_lyr, cands)

        if n_tok == 1:
            eids_1d = [int(e) for e in flat_idx[0]]
            kept_slots, renorm_scale, eff_scores = self._select_adaptive_slots(flat_x, eids_1d, scores)
            unique_eids = sorted({eids_1d[s] for s in kept_slots})
            if use_staged_la:
                la_by_eid, la_futs = self.prefetcher.take_lookahead_for_layer(self.layer_idx)
                hot_map: dict[int, ExpertPayload] = {}
                la_needed_eids: set[int] = set()
                demand_eids: list[int] = []
                la_hits_n = 0
                for eid in unique_eids:
                    cached = self.prefetcher.cache.get(self.layer_idx, eid)
                    if cached is not None:
                        hot_map[eid] = cached
                    elif eid in la_by_eid:
                        la_needed_eids.add(eid)
                        la_hits_n += 1
                    else:
                        demand_eids.append(eid)
                if la_hits_n > 0:
                    with self.prefetcher._lock:
                        self.prefetcher._prefetch_hits += la_hits_n
                needed_la_futs: dict[int, Future[list[ExpertPayload]]] = {}
                for eid in la_needed_eids:
                    lf_need = la_by_eid[eid]
                    needed_la_futs[id(lf_need)] = lf_need
                # Cancel unneeded lookahead futures BEFORE queueing demand reads so dead tasks never clog _pool.
                for lf in la_futs:
                    if id(lf) not in needed_la_futs and not lf.done():
                        lf.cancel()
                pending_single, span_futs, claimed = (
                    self.prefetcher.submit_cold_eids(self.layer_idx, demand_eids, use_page_cache=True)
                    if demand_eids
                    else ({}, [], [])
                )
                # Submit L+1 coalesced lookahead immediately after L's demand reads are queued (overlaps L's GPU).
                if use_zs_la and lookahead_eids_next and next_lyr < self.n_layers_total:
                    self.prefetcher.submit_lookahead_spans(next_lyr, lookahead_eids_next, use_page_cache=False)
                hot_outputs = {eid: forward_swiglu_mlx(flat_x, pl, x_rot_shared=_shared_xrot(pl))[0] for eid, pl in hot_map.items()}
                # Immediately include already-completed lookahead hits in the overlapped GPU async_eval batch!
                pending_la_futs: list[Future[list[ExpertPayload]]] = []
                for lf_need in needed_la_futs.values():
                    if lf_need.done():
                        for pl in lf_need.result():
                            pe = int(pl.expert_idx)
                            if pe in la_needed_eids and pe not in hot_outputs:
                                pl_ad = self.prefetcher.cache.admit_or_prepare(pl)
                                hot_outputs[pe] = forward_swiglu_mlx(flat_x, pl_ad, x_rot_shared=_shared_xrot(pl_ad))[0]
                    else:
                        pending_la_futs.append(lf_need)
                if hot_outputs and (pending_la_futs or pending_single or span_futs) and hasattr(mx, "async_eval"):
                    mx.async_eval(*hot_outputs.values())
                collected_raw: dict[int, ExpertPayload] = {}
                for lf_need in pending_la_futs:
                    for pl in lf_need.result():
                        pe = int(pl.expert_idx)
                        if pe in la_needed_eids and pe not in hot_outputs:
                            collected_raw[pe] = pl
                la_by_eid.clear()
                la_futs.clear()
                if pending_single or span_futs:
                    collected_raw.update(self.prefetcher._collect_cold_raw(pending_single, span_futs, claimed))
                if not use_zs_la and lookahead_eids_next and next_lyr < self.n_layers_total:
                    self.prefetcher.submit_lookahead_spans(next_lyr, lookahead_eids_next, use_page_cache=False)
                for eid in sorted(collected_raw):
                    pl = self.prefetcher.cache.admit_or_prepare(collected_raw[eid])
                    hot_outputs[eid] = forward_swiglu_mlx(flat_x, pl, x_rot_shared=_shared_xrot(pl))[0]
                collected_raw.clear()
            else:
                hot_map, pending_single, span_futs, claimed = self.prefetcher.split_hot_and_submit_cold(
                    self.layer_idx,
                    unique_eids,
                    use_page_cache=True,
                )
                hot_outputs = {eid: forward_swiglu_mlx(flat_x, pl, x_rot_shared=_shared_xrot(pl))[0] for eid, pl in hot_map.items()}
                if hot_outputs and (pending_single or span_futs) and hasattr(mx, "async_eval"):
                    mx.async_eval(*hot_outputs.values())
                if pending_single or span_futs:
                    all_futs = list(pending_single.values()) + list(span_futs)
                    try:
                        for fut in as_completed(all_futs):
                            res = fut.result()
                            pls = res if isinstance(res, list) else [res]
                            for raw_pl in pls:
                                pl = self.prefetcher.cache.admit_or_prepare(raw_pl)
                                eid_i = int(pl.expert_idx)
                                hot_outputs[eid_i] = forward_swiglu_mlx(flat_x, pl, x_rot_shared=_shared_xrot(pl))[0]
                    finally:
                        if claimed:
                            with self.prefetcher._lock:
                                for key in claimed:
                                    self.prefetcher._inflight.pop(key, None)
            if len(kept_slots) == self.top_k:
                ys_1d = mx.stack([hot_outputs[eid] for eid in eids_1d], axis=0)
            else:
                kept_set = set(kept_slots)
                sample_row = next(iter(hot_outputs.values()))
                zero_row = mx.zeros((hidden,), dtype=sample_row.dtype)
                ys_1d = mx.stack(
                    [
                        (hot_outputs[eid] * renorm_scale)
                        if (s in kept_set and eff_scores is None and renorm_scale != 1.0)
                        else hot_outputs[eid]
                        if s in kept_set
                        else zero_row
                        for s, eid in enumerate(eids_1d)
                    ],
                    axis=0,
                )
            if eff_scores is None:
                return ys_1d.astype(x.dtype).reshape(*orig_shape[:-1], self.top_k, hidden)
            flat_scores = eff_scores.reshape(-1, self.top_k).astype(mx.float32)
            if self.norm_topk_prob:
                flat_scores = flat_scores / mx.maximum(
                    mx.sum(flat_scores, axis=-1, keepdims=True), _get_eps_f32()
                )
            acc = mx.sum(ys_1d.astype(mx.float32) * flat_scores[0][:, None], axis=0, keepdims=True)
            if self.shared_expert is not None:
                acc = acc + self.shared_expert(flat_x).astype(mx.float32)
            out = acc.reshape(orig_shape)
            return out.astype(x.dtype) if out.dtype != x.dtype else out

        # Group `(token_row, k_slot)` per active expert so batched tokens execute in one Metal launch per expert
        eid_to_rows: dict[int, list[tuple[int, int]]] = {}
        for t in range(n_tok):
            for slot in range(self.top_k):
                eid = int(flat_idx[t, slot])
                eid_to_rows.setdefault(eid, []).append((t, slot))
        unique_eids = sorted(eid_to_rows)
        if n_tok >= 8:
            # Cap per-batch prefill weight so routing priors seed skew without freezing decode adaptation.
            self.prefetcher.cache.record_router_freqs(
                self.layer_idx,
                {eid: min(8, 1 + int(math.log2(len(pairs)))) for eid, pairs in eid_to_rows.items() if pairs},
            )

        if n_tok >= 8 and getattr(self.prefetcher, "on_prefill_layer", None) is not None:
            self.prefetcher.on_prefill_layer(self.layer_idx + 1, self.n_layers_total, n_tok)

        flat_scores = None
        if scores is not None:
            flat_scores = scores.reshape(-1, self.top_k).astype(mx.float32)
            if self.norm_topk_prob:
                flat_scores = flat_scores / mx.maximum(
                    mx.sum(flat_scores, axis=-1, keepdims=True), _get_eps_f32()
                )
            acc: Any = mx.zeros((n_tok, hidden), dtype=mx.float32)
            out_k: Any = None
        else:
            acc = None
            out_k = mx.zeros((n_tok, self.top_k, hidden), dtype=x.dtype)

        def _apply_expert_batch(
            batch_items: list[tuple[int, Any]],
            *,
            do_eval: bool = True,
        ) -> None:
            nonlocal acc, out_k
            if not batch_items:
                return
            self._check_cancel()
            tok_chunks: list[Any] = []
            slot_chunks: list[Any] = []
            y_chunks: list[Any] = []
            for eid, payload in batch_items:
                pairs = eid_to_rows.get(eid)
                if not pairs:
                    continue
                tok_arr = mx.array([p[0] for p in pairs], dtype=mx.int32)
                slot_arr = mx.array([p[1] for p in pairs], dtype=mx.int32)
                y_sub = forward_swiglu_mlx(flat_x[tok_arr], payload, x_rot_shared=_shared_xrot(payload, tok_arr))
                tok_chunks.append(tok_arr)
                if flat_scores is not None:
                    w_sub = flat_scores[tok_arr, slot_arr][:, None]
                    y_chunks.append(y_sub.astype(mx.float32) * w_sub)
                else:
                    slot_chunks.append(slot_arr)
                    y_chunks.append(y_sub.astype(x.dtype))
            if not tok_chunks:
                return
            all_tok = tok_chunks[0] if len(tok_chunks) == 1 else mx.concatenate(tok_chunks, axis=0)
            all_y = y_chunks[0] if len(y_chunks) == 1 else mx.concatenate(y_chunks, axis=0)
            if flat_scores is not None:
                acc = acc.at[all_tok].add(all_y)
                if do_eval:
                    mx.eval(acc)
            else:
                all_slot = slot_chunks[0] if len(slot_chunks) == 1 else mx.concatenate(slot_chunks, axis=0)
                out_k = out_k.at[all_tok, all_slot].add(all_y)
                if do_eval:
                    mx.eval(out_k)

        batch_size = 4 if n_tok > 4608 else (8 if n_tok > 1024 else 16)
        if n_tok <= 16:
            # Small-batch speculative verify: parallel QD=6 page-cached reads overlapped with hot Metal experts
            hot_map, pending_single, span_futs, claimed = self.prefetcher.split_hot_and_submit_cold(
                self.layer_idx,
                unique_eids,
                use_page_cache=True,
            )
            if hot_map:
                _apply_expert_batch(list(hot_map.items()), do_eval=False)
                if (pending_single or span_futs) and hasattr(mx, "async_eval"):
                    mx.async_eval(acc if flat_scores is not None else out_k)
            if pending_single or span_futs:
                cold_map = self.prefetcher.finish_cold_loads(pending_single, span_futs, claimed)
                _apply_expert_batch(list(cold_map.items()), do_eval=True)
            else:
                mx.eval(acc if flat_scores is not None else out_k)
        elif len(unique_eids) > batch_size:
            k_seed = min(12, max(1, int(self.prefetcher.cache.max_bytes // max(1, self.n_layers_total * 1_150_000))))
            seed_eids = {
                eid for eid, _ in sorted(eid_to_rows.items(), key=lambda kv: len(kv[1]), reverse=True)[:k_seed]
            }
            hot_items: list[tuple[int, Any]] = []
            cold_eids: list[int] = []
            for eid in unique_eids:
                cached = self.prefetcher.cache.get(self.layer_idx, eid)
                if cached is not None:
                    hot_items.append((eid, cached))
                else:
                    cold_eids.append(eid)

            for i in range(0, len(hot_items), batch_size):
                _apply_expert_batch(hot_items[i : i + batch_size], do_eval=True)

            recs = getattr(self.prefetcher.reader, "_records", {})
            cold_eids.sort(key=lambda eid: int(recs.get((self.layer_idx, eid), {}).get("offset", eid)))
            cold_chunks = [cold_eids[i : i + batch_size] for i in range(0, len(cold_eids), batch_size)]

            def _read_chunk(chunk_ids: list[int]) -> list[ExpertPayload]:
                if hasattr(self.prefetcher.reader, "read_experts_contiguous"):
                    return self.prefetcher.reader.read_experts_contiguous(self.layer_idx, chunk_ids)
                return [self.prefetcher.reader.read_expert(self.layer_idx, ceid) for ceid in chunk_ids]

            next_fut: Optional[Future[list[ExpertPayload]]] = (
                self.prefetcher._pool.submit(_read_chunk, cold_chunks[0]) if cold_chunks else None
            )
            try:
                for c_idx in range(len(cold_chunks)):
                    self._check_cancel()
                    assert next_fut is not None
                    chunk_payloads = next_fut.result()
                    if c_idx + 1 < len(cold_chunks):
                        next_fut = self.prefetcher._pool.submit(_read_chunk, cold_chunks[c_idx + 1])
                    else:
                        next_fut = None
                    self._check_cancel()
                    batch_items: list[tuple[int, Any]] = []
                    for pl in chunk_payloads:
                        m_exp = pl.to_metal_packed(sync=False)
                        if pl.expert_idx in seed_eids:
                            seed_pl = (
                                ExpertPayload(
                                    layer_idx=pl.layer_idx,
                                    expert_idx=pl.expert_idx,
                                    projections=pl.projections if self.prefetcher.cache._l2_max_bytes > 0 else {},
                                    metal_packed=m_exp,
                                )
                                if self.prefetcher.cache.resident_mode == "metal"
                                else pl
                            )
                            self.prefetcher.cache.put_if_absent(seed_pl)
                        batch_items.append((pl.expert_idx, m_exp))
                    _apply_expert_batch(batch_items, do_eval=True)
                    del chunk_payloads, batch_items
                    if hasattr(mx, "clear_cache") and (c_idx % 2 == 1):
                        mx.clear_cache()
            finally:
                if next_fut is not None:
                    next_fut.cancel()
        else:
            expert_map = self.prefetcher.get_or_load_experts(self.layer_idx, unique_eids)
            _apply_expert_batch([(eid, expert_map[eid]) for eid in unique_eids], do_eval=True)

        if flat_scores is not None:
            if self.shared_expert is not None:
                acc = acc + self.shared_expert(flat_x).astype(mx.float32)
            out = acc.reshape(orig_shape)
            out_final = out.astype(x.dtype) if out.dtype != x.dtype else out
        else:
            out_final = out_k.reshape(*orig_shape[:-1], self.top_k, hidden)

        if len(unique_eids) > batch_size:
            mx.eval(out_final)
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
        return out_final


# --------------------------------------------------------------------------------------------------
# Direct Binary Safetensors Parser, PLE Conv1d Normalization & Streaming .fermat-moe Conversion
# --------------------------------------------------------------------------------------------------


def normalize_ple_conv1d_weight(weight: np.ndarray, *, target_layout: str = "mlx") -> np.ndarray:
    """Normalize ``language_model.model.layers.*.ple.conv1d.weight`` between PyTorch and MLX layouts.

    In the wild, Qwen4-35B-A3B / Qwen3.5 PLE depthwise conv1d weights appear either as:
      - PyTorch channels-first ``(C, 1, K)`` (e.g., ``(8192, 1, 4)`` in ``Qwen/Qwen4-35B-A3B``)
      - MLX channels-last ``(C, K, 1)`` (e.g., ``(8192, 4, 1)`` in ``mlx-community/Qwen4-35B-A3B-4bit``)
    This helper accepts either layout idempotently and converts to ``"mlx"`` ``(C, K, 1)`` or ``"pytorch"`` ``(C, 1, K)``.
    """
    if target_layout not in ("mlx", "pytorch"):
        raise ValueError(f"Unsupported target_layout={target_layout!r}; expected 'mlx' or 'pytorch'")
    arr = np.asarray(weight)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D conv1d weight, got shape {arr.shape}")
    if target_layout == "mlx":
        if arr.shape[1] == 1 and arr.shape[2] >= 1:
            return np.ascontiguousarray(np.transpose(arr, (0, 2, 1)))
        if arr.shape[2] == 1:
            return np.ascontiguousarray(arr)
    else:
        if arr.shape[2] == 1 and arr.shape[1] >= 1:
            return np.ascontiguousarray(np.transpose(arr, (0, 2, 1)))
        if arr.shape[1] == 1:
            return np.ascontiguousarray(arr)
    raise ValueError(
        f"Unrecognized depthwise PLE conv1d weight shape {arr.shape}; expected (C, 1, K) or (C, K, 1)"
    )


def read_safetensors_header(path: str | Path) -> tuple[int, dict[str, dict[str, Any]]]:
    """Read a ``.safetensors`` file header directly via ``os.pread`` without loading tensor payloads."""
    p = Path(path)
    fd = os.open(str(p), os.O_RDONLY)
    try:
        file_size = int(os.fstat(fd).st_size)
        if file_size < 8:
            raise ValueError(f"Truncated safetensors file: {p}")
        (header_len,) = struct.unpack("<Q", os.pread(fd, 8, 0))
        if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > file_size:
            raise ValueError(f"Invalid safetensors header length {header_len} in {p}")
        raw_hdr = os.pread(fd, header_len, 8)
        if len(raw_hdr) != header_len:
            raise IOError(f"Short pread reading safetensors header in {p}")
    finally:
        os.close(fd)

    obj = json.loads(raw_hdr.decode("utf-8"))
    data_offset = 8 + int(header_len)
    tensors: dict[str, dict[str, Any]] = {}
    for key, val in obj.items():
        if key == "__metadata__" or not isinstance(val, dict):
            continue
        offsets = val.get("data_offsets") or [0, 0]
        s0, s1 = int(offsets[0]), int(offsets[1])
        if s0 < 0 or s1 < s0 or data_offset + s1 > file_size:
            raise ValueError(f"Out-of-bounds tensor offsets for {key!r} in {p}")
        tensors[str(key)] = {
            "dtype": str(val["dtype"]),
            "shape": [int(d) for d in val["shape"]],
            "data_offsets": (s0, s1),
        }
    return data_offset, tensors


def _decode_safetensors_raw(raw: bytes, dtype_tag: str, shape: tuple[int, ...]) -> np.ndarray:
    if dtype_tag not in _SAFETENSORS_DTYPE_INFO:
        raise ValueError(f"Unsupported safetensors dtype {dtype_tag!r}")
    np_dt, elem_size = _SAFETENSORS_DTYPE_INFO[dtype_tag]
    expected_bytes = int(np.prod(shape)) * elem_size
    if len(raw) != expected_bytes:
        raise IOError(f"Safetensors byte length mismatch: expected {expected_bytes}, got {len(raw)}")
    if dtype_tag == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
        return (u16.astype(np.uint32) << 16).view(np.float32)
    return np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()


def read_safetensors_tensor(
    path: str | Path,
    key: str,
    *,
    header_info: Optional[tuple[int, dict[str, dict[str, Any]]]] = None,
    slice_axis0: Optional[tuple[int, int]] = None,
    normalize_conv1d: bool = True,
    target_conv1d_layout: str = "mlx",
) -> np.ndarray:
    """Read a full tensor or contiguous axis-0 slice via ``os.pread`` directly from ``.safetensors``."""
    data_off, tensors = header_info if header_info is not None else read_safetensors_header(path)
    if key not in tensors:
        raise KeyError(f"Tensor {key!r} not found in {path}")
    meta = tensors[key]
    dtype_tag = meta["dtype"]
    shape = tuple(int(d) for d in meta["shape"])
    s0, s1 = meta["data_offsets"]
    _, elem_size = _SAFETENSORS_DTYPE_INFO[dtype_tag]

    if slice_axis0 is not None:
        if not shape:
            raise ValueError(f"Cannot slice scalar tensor {key!r}")
        a0, a1 = int(slice_axis0[0]), int(slice_axis0[1])
        if a0 < 0 or a1 <= a0 or a1 > shape[0]:
            raise IndexError(f"Invalid slice_axis0={slice_axis0} for tensor {key!r} shape {shape}")
        stride_bytes = int(np.prod(shape[1:])) * elem_size
        read_off = data_off + s0 + a0 * stride_bytes
        read_len = (a1 - a0) * stride_bytes
        read_shape = (a1 - a0, *shape[1:])
    else:
        read_off = data_off + s0
        read_len = s1 - s0
        read_shape = shape

    fd = os.open(str(path), os.O_RDONLY)
    try:
        raw = os.pread(fd, read_len, read_off)
    finally:
        os.close(fd)
    arr = _decode_safetensors_raw(raw, dtype_tag, read_shape)
    if normalize_conv1d and arr.ndim == 3 and (key.endswith(".conv1d.weight") or "ple.conv1d.weight" in key):
        return normalize_ple_conv1d_weight(arr, target_layout=target_conv1d_layout)
    return arr


def dequantize_mlx_affine_packed(
    weight_u32: np.ndarray,
    scales: np.ndarray,
    biases: Optional[np.ndarray] = None,
    *,
    group_size: int = 64,
    bits: int = 4,
) -> np.ndarray:
    """Pure-NumPy MLX affine uint32 dequantizer matching ``mx.dequantize`` cleanly."""
    if bits not in (2, 3, 4, 8):
        raise ValueError(f"Unsupported MLX affine bits={bits}; expected 2, 3, 4, or 8")
    wq = np.asarray(weight_u32, dtype=np.uint32)
    sc = np.asarray(scales, dtype=np.float32)
    bi = np.asarray(biases, dtype=np.float32) if biases is not None else None
    out_dims = wq.shape[:-1]
    in_dim = sc.shape[-1] * int(group_size)

    if bits in (2, 4, 8):
        pack_n = 32 // bits
        mask = (1 << bits) - 1
        shifts = np.arange(pack_n, dtype=np.uint32) * bits
        q_vals = ((wq[..., None] >> shifts) & mask).reshape(*out_dims, in_dim)
    else:
        triples = wq.reshape(*out_dims, -1, 3)
        q_blk = np.empty((*out_dims, triples.shape[-2], 32), dtype=np.uint32)
        for i in range(32):
            bit_pos = i * 3
            w_idx = bit_pos // 32
            b_off = bit_pos % 32
            if b_off <= 29:
                q_blk[..., i] = (triples[..., w_idx] >> b_off) & 0x7
            else:
                lo_bits = 32 - b_off
                hi_bits = 3 - lo_bits
                lo = (triples[..., w_idx] >> b_off) & ((1 << lo_bits) - 1)
                hi = (triples[..., w_idx + 1] & ((1 << hi_bits) - 1)) << lo_bits
                q_blk[..., i] = lo | hi
        q_vals = q_blk.reshape(*out_dims, in_dim)

    sc_exp = np.repeat(sc, int(group_size), axis=-1)
    out = q_vals.astype(np.float32) * sc_exp
    if bi is not None:
        out = out + np.repeat(bi, int(group_size), axis=-1)
    return out


def infer_moe_spec_from_config(cfg: Mapping[str, Any], *, name: Optional[str] = None) -> MoEArchitectureSpec:
    """Parse flat or multimodal-nested (``text_config``) HF ``config.json`` for Qwen3/Qwen3.5/Qwen4/OLMoE."""
    inner = dict(cfg.get("text_config") or cfg)
    model_type = str(inner.get("model_type") or cfg.get("model_type") or name or "unknown-moe")
    n_layers = int(inner.get("num_hidden_layers") or cfg.get("num_hidden_layers") or 0)
    n_experts = int(
        inner.get("num_experts")
        or inner.get("num_local_experts")
        or cfg.get("num_experts")
        or cfg.get("num_local_experts")
        or 0
    )
    active_k = int(inner.get("num_experts_per_tok") or cfg.get("num_experts_per_tok") or 1)
    hidden = int(inner.get("hidden_size") or cfg.get("hidden_size") or 0)
    moe_inter = int(
        inner.get("moe_intermediate_size")
        or inner.get("intermediate_size")
        or cfg.get("moe_intermediate_size")
        or 0
    )
    if n_layers < 1 or n_experts < 1 or hidden < 1 or moe_inter < 1:
        raise ValueError(f"Config missing valid MoE dims for {model_type!r}: layers={n_layers}, experts={n_experts}")
    n_kv = int(inner.get("num_key_value_heads") or cfg.get("num_key_value_heads") or 2)
    n_heads = int(inner.get("num_attention_heads") or cfg.get("num_attention_heads") or max(n_kv, 8))
    hdim = int(inner.get("head_dim") or cfg.get("head_dim") or (hidden // max(n_heads, 1)))
    return MoEArchitectureSpec(
        name=name or model_type,
        n_layers=n_layers,
        n_routed_experts=n_experts,
        n_experts_per_tok=active_k,
        hidden_size=hidden,
        moe_intermediate_size=moe_inter,
        n_kv_heads=n_kv,
        head_dim=hdim,
    )


def _discover_safetensors_weight_map(root: Path) -> tuple[dict[str, str], dict[str, tuple[int, dict[str, dict[str, Any]]]]]:
    """Build ``tensor_name -> shard_filename`` + parsed shard headers for single or sharded directories."""
    idx_path = root / "model.safetensors.index.json"
    headers: dict[str, tuple[int, dict[str, dict[str, Any]]]] = {}
    weight_map: dict[str, str] = {}

    if idx_path.exists():
        idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
        weight_map = {str(k): str(v) for k, v in (idx_obj.get("weight_map") or {}).items()}
        for shard_name in sorted(set(weight_map.values())):
            shard_p = root / shard_name
            if shard_p.exists():
                headers[shard_name] = read_safetensors_header(shard_p)
        return weight_map, headers

    for sf_path in sorted(root.glob("*.safetensors")):
        hdr = read_safetensors_header(sf_path)
        headers[sf_path.name] = hdr
        for tkey in hdr[1]:
            weight_map[tkey] = sf_path.name
    return weight_map, headers


def inspect_moe_safetensors_dir(model_dir: str | Path) -> dict[str, Any]:
    """Inspect an HF/MLX MoE directory (``config.json`` + safetensors headers) without loading weights."""
    root = Path(model_dir)
    cfg_path = root / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json in {root}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    spec = infer_moe_spec_from_config(cfg, name=root.name)

    idx_path = root / "model.safetensors.index.json"
    weight_map, headers = _discover_safetensors_weight_map(root)

    ple_conv_keys = sorted(k for k in weight_map if k.endswith(".conv1d.weight"))
    ple_shapes: dict[str, list[int]] = {}
    ple_layouts: set[str] = set()
    for k in ple_conv_keys:
        shard = weight_map[k]
        if shard in headers and k in headers[shard][1]:
            sh = headers[shard][1][k]["shape"]
            ple_shapes[k] = sh
            if len(sh) == 3:
                if sh[1] == 1:
                    ple_layouts.add("pytorch_channels_first")
                elif sh[2] == 1:
                    ple_layouts.add("mlx_channels_last")

    stacked_expert_keys = [k for k in weight_map if ".switch_mlp." in k]
    hf_fused_expert_keys = [k for k in weight_map if ".experts.gate_up_proj" in k]
    per_expert_keys = [k for k in weight_map if ".experts." in k and ".weight" in k and not k.endswith("gate_up_proj")]
    layout = (
        "stacked_switch_mlp"
        if stacked_expert_keys
        else ("hf_fused_gate_up" if hf_fused_expert_keys else ("per_expert" if per_expert_keys else "unknown"))
    )
    return {
        "model_dir": str(root),
        "model_type": str((cfg.get("text_config") or cfg).get("model_type") or cfg.get("model_type") or ""),
        "spec": spec,
        "has_index": idx_path.exists(),
        "total_mapped_tensors": len(weight_map),
        "ple_conv1d_tensors": sum(1 for k in ple_conv_keys if "ple.conv1d.weight" in k),
        "conv1d_tensors": len(ple_conv_keys),
        "conv1d_shapes": ple_shapes,
        "conv1d_layouts": sorted(ple_layouts),
        "expert_storage_layout": layout,
        "budget_2_5bit": estimate_moe_streaming_budget(spec, bits=2.5, group_size=256),
    }


def _find_layer_prefix(weight_map: Mapping[str, str], layer_idx: int) -> Optional[str]:
    for cand in (
        f"language_model.model.layers.{layer_idx}.mlp",
        f"model.language_model.layers.{layer_idx}.mlp",
        f"model.layers.{layer_idx}.mlp",
        f"layers.{layer_idx}.mlp",
        f"model.layers.{layer_idx}.feed_forward",
        f"layers.{layer_idx}.feed_forward",
        f"model.layers.{layer_idx}.block_sparse_moe",
    ):
        if any(k.startswith(cand + ".") for k in weight_map):
            return cand
    return None


def _compatible_group_size(requested_gs: int, dim_a: int, dim_b: int) -> int:
    gs = max(32, int(requested_gs))
    while gs > 32 and (int(dim_a) % gs != 0 or int(dim_b) % gs != 0):
        gs //= 2
    return gs


def convert_safetensors_moe_to_fermat_moe(
    model_dir: str | Path,
    out_path: str | Path,
    *,
    bits: float = 2.5,
    group_size: int = 256,
    max_layers: Optional[int] = None,
    max_experts: Optional[int] = None,
    base_seed: int = 2026,
    pack_workers: int = 1,
    hot_experts_by_layer: Optional[Mapping[Any, Sequence[int]]] = None,
    hot_bits: float = 3.0,
    cold_bits: float = 2.0,
    expert_order_by_layer: Optional[Mapping[Any, Sequence[int]]] = None,
    progress_callback: Optional[Callable[[dict[str, Any]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> dict[str, Any]:
    """Stream routed MoE experts shard-by-shard from ``.safetensors`` into an aligned ``.fermat-moe`` archive."""
    root = Path(model_dir)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    spec = infer_moe_spec_from_config(cfg, name=root.name)
    group_size = _compatible_group_size(group_size, spec.hidden_size, spec.moe_intermediate_size)
    qcfg = cfg.get("quantization") or cfg.get("quantization_config") or {}
    src_bits = int(qcfg.get("bits", 4))
    src_gs = int(qcfg.get("group_size", 64))

    weight_map, headers = _discover_safetensors_weight_map(root)
    n_layers = min(spec.n_layers, int(max_layers)) if max_layers is not None else spec.n_layers
    n_experts = min(spec.n_routed_experts, int(max_experts)) if max_experts is not None else spec.n_routed_experts
    eff_workers = max(1, min(int(pack_workers), 8))

    norm_hot_map: Optional[dict[str, list[int]]] = None
    if hot_experts_by_layer is not None:
        if float(hot_bits) not in _SUPPORTED_BITS or float(cold_bits) not in _SUPPORTED_BITS:
            raise ValueError(f"Unsupported hot_bits={hot_bits}/cold_bits={cold_bits}; expected {_SUPPORTED_BITS}")
        norm_hot_map = {
            str(int(k)): [int(e) for e in v if 0 <= int(e) < n_experts]
            for k, v in hot_experts_by_layer.items()
        }

    def _layer_hot_set(lyr_idx: int) -> set[int]:
        if norm_hot_map is None:
            return set()
        return set(norm_hot_map.get(str(lyr_idx), ()))

    def _layer_expert_order(lyr_idx: int) -> list[int]:
        if expert_order_by_layer is None:
            return list(range(n_experts))
        raw_ord = expert_order_by_layer.get(lyr_idx)
        if raw_ord is None:
            raw_ord = expert_order_by_layer.get(str(lyr_idx))
        if not raw_ord:
            return list(range(n_experts))
        seen_e: set[int] = set()
        ordered: list[int] = []
        for raw_e in raw_ord:
            ei = int(raw_e)
            if 0 <= ei < n_experts and ei not in seen_e:
                seen_e.add(ei)
                ordered.append(ei)
        if len(ordered) < n_experts:
            for ei in range(n_experts):
                if ei not in seen_e:
                    ordered.append(ei)
        return ordered

    def _read_slice(key: str, row_idx: Optional[int] = None) -> np.ndarray:
        shard = weight_map[key]
        return read_safetensors_tensor(
            root / shard,
            key,
            header_info=headers[shard],
            slice_axis0=(row_idx, row_idx + 1) if row_idx is not None else None,
        )

    conv1d_normalized: list[dict[str, Any]] = []
    for k in sorted(weight_map):
        if k.endswith(".conv1d.weight"):
            shard = weight_map[k]
            orig_sh = headers[shard][1][k]["shape"]
            arr_mlx = read_safetensors_tensor(root / shard, k, header_info=headers[shard], normalize_conv1d=True)
            conv1d_normalized.append({"key": k, "orig_shape": orig_sh, "mlx_shape": list(arr_mlx.shape)})

    written = 0
    total_packed_bytes = 0
    pool = ThreadPoolExecutor(max_workers=eff_workers, thread_name_prefix="fermat-moe-pack") if eff_workers > 1 else None
    batch_limit = eff_workers * 2 if eff_workers > 1 else 1
    pending_batch: list[tuple[int, int, dict[str, np.ndarray], float]] = []

    def _flush_pending(writer: FermatMoEWriter, *, force: bool = False) -> None:
        nonlocal written, total_packed_bytes
        if not pending_batch or (not force and len(pending_batch) < batch_limit):
            return
        items = list(pending_batch)
        pending_batch.clear()
        if pool is None or len(items) == 1:
            packed_list = [
                pack_expert_weights(lyr_i, eid_i, ew_i, bits=b_i, group_size=group_size, base_seed=base_seed)
                for lyr_i, eid_i, ew_i, b_i in items
            ]
        else:
            futs = [
                pool.submit(
                    pack_expert_weights,
                    lyr_i,
                    eid_i,
                    ew_i,
                    bits=b_i,
                    group_size=group_size,
                    base_seed=base_seed,
                )
                for lyr_i, eid_i, ew_i, b_i in items
            ]
            packed_list = [f.result() for f in futs]
        for packed in packed_list:
            rec = writer.write_expert(packed)
            written += 1
            total_packed_bytes += rec["packed_bytes"]

    try:
        with FermatMoEWriter(out_path, n_layers=n_layers, n_experts=n_experts, align=_PAGE_ALIGN) as writer:
            for lyr in range(n_layers):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("MoE packing cancelled")
                prefix = _find_layer_prefix(weight_map, lyr)
                if prefix is None:
                    continue
                sw_gate_w = f"{prefix}.switch_mlp.gate_proj.weight"
                hf_gu_w = f"{prefix}.experts.gate_up_proj"
                hot_set = _layer_hot_set(lyr)
                eid_order = _layer_expert_order(lyr)

                if sw_gate_w in weight_map:
                    is_quant = f"{prefix}.switch_mlp.gate_proj.scales" in weight_map
                    for eid in eid_order:
                        if cancel_event is not None and cancel_event.is_set():
                            raise InterruptedError("MoE packing cancelled")
                        e_weights: dict[str, np.ndarray] = {}
                        for proj in _PROJ_ORDER:
                            wk = f"{prefix}.switch_mlp.{proj}.weight"
                            w_sl = _read_slice(wk, eid)[0]
                            if is_quant:
                                sc_sl = _read_slice(f"{prefix}.switch_mlp.{proj}.scales", eid)[0]
                                bk = f"{prefix}.switch_mlp.{proj}.biases"
                                bi_sl = _read_slice(bk, eid)[0] if bk in weight_map else None
                                w_sl = dequantize_mlx_affine_packed(w_sl, sc_sl, bi_sl, group_size=src_gs, bits=src_bits)
                            e_weights[proj] = w_sl
                        eff_b = float(hot_bits) if eid in hot_set else (float(cold_bits) if norm_hot_map is not None else float(bits))
                        pending_batch.append((lyr, eid, e_weights, eff_b))
                        _flush_pending(writer)
                elif hf_gu_w in weight_map:
                    dn_k = f"{prefix}.experts.down_proj"
                    for eid in eid_order:
                        if cancel_event is not None and cancel_event.is_set():
                            raise InterruptedError("MoE packing cancelled")
                        gu = _read_slice(hf_gu_w, eid)[0]
                        mid = gu.shape[-2] // 2
                        dn = _read_slice(dn_k, eid)[0]
                        eff_b = float(hot_bits) if eid in hot_set else (float(cold_bits) if norm_hot_map is not None else float(bits))
                        pending_batch.append((lyr, eid, {"gate_proj": gu[:mid, :], "up_proj": gu[mid:, :], "down_proj": dn}, eff_b))
                        _flush_pending(writer)
                else:
                    alias_map = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}
                    for eid in eid_order:
                        if cancel_event is not None and cancel_event.is_set():
                            raise InterruptedError("MoE packing cancelled")
                        e_weights = {}
                        for proj in _PROJ_ORDER:
                            alt = alias_map[proj]
                            base_k = f"{prefix}.experts.{eid}.{proj}"
                            if f"{base_k}.weight" not in weight_map and f"{prefix}.experts.{eid}.{alt}.weight" in weight_map:
                                base_k = f"{prefix}.experts.{eid}.{alt}"
                            wk = f"{base_k}.weight"
                            if wk in weight_map:
                                w_arr = _read_slice(wk, None)
                                if f"{base_k}.scales" in weight_map:
                                    sc_arr = _read_slice(f"{base_k}.scales", None)
                                    bk = f"{base_k}.biases"
                                    bi_arr = _read_slice(bk, None) if bk in weight_map else None
                                    w_arr = dequantize_mlx_affine_packed(
                                        w_arr, sc_arr, bi_arr, group_size=src_gs, bits=src_bits
                                    )
                                e_weights[proj] = w_arr
                        if len(e_weights) == 3:
                            eff_b = float(hot_bits) if eid in hot_set else (float(cold_bits) if norm_hot_map is not None else float(bits))
                            pending_batch.append((lyr, eid, e_weights, eff_b))
                            _flush_pending(writer)

                _flush_pending(writer, force=True)
                if progress_callback is not None:
                    progress_callback(
                        {
                            "layer": lyr + 1,
                            "total_layers": n_layers,
                            "written": written,
                            "total_experts": n_layers * n_experts,
                            "packed_bytes": total_packed_bytes,
                        }
                    )

            _flush_pending(writer, force=True)
            eff_avg_bits = float(bits)
            toc_meta: dict[str, Any] = {
                "model_name": spec.name,
                "bits": eff_avg_bits,
                "group_size": int(group_size),
                "conv1d_normalized": conv1d_normalized,
            }
            if norm_hot_map is not None:
                toc_meta["hot_experts_by_layer"] = norm_hot_map
                toc_meta["rrd_config"] = {
                    "hot_bits": float(hot_bits),
                    "cold_bits": float(cold_bits),
                    "fiedler_ordered": bool(expert_order_by_layer is not None),
                }
            writer.finalize(metadata=toc_meta)
    except InterruptedError:
        try:
            Path(out_path).unlink(missing_ok=True)
        except OSError:
            pass
        raise
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    out_p = Path(out_path)
    return {
        "out_path": str(out_p),
        "archive_bytes": out_p.stat().st_size,
        "experts_written": written,
        "total_packed_bytes": total_packed_bytes,
        "conv1d_normalized_count": len(conv1d_normalized),
        "conv1d_normalized": conv1d_normalized,
    }


# --------------------------------------------------------------------------------------------------
# End-to-End Streaming MoE Transformer, Direct Safetensors Attachment & Generation Runner (v2.0-M2)
# --------------------------------------------------------------------------------------------------

_LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_ROUTED_EXPERT_MARKERS = (".switch_mlp.", ".experts.", ".block_sparse_moe.experts.")


@dataclass
class MoEGenerateResult:
    """Telemetry and output summary for one end-to-end streaming MoE generation run."""

    prompt_tokens: int
    generated_tokens: int
    token_ids: list[int]
    text: Optional[str] = None
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    total_ms: float = 0.0
    decode_tok_s: float = 0.0
    ttft_ms: float = 0.0
    peak_gpu_gb: float = 0.0
    expert_cache_mb: float = 0.0
    kv_cache_mb: float = 0.0
    cache_hits: int = 0
    cache_misses: int = 0
    hit_rate: float = 0.0
    prefetch_submitted: int = 0
    prefetch_hits: int = 0
    prefetch_wasted: int = 0
    sync_loads: int = 0
    evictions: int = 0
    conv1d_normalized_count: int = 0
    last_logits: Optional[Any] = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("last_logits", None)
        return d


@dataclass
class StreamingMoEHandle:
    """Live runtime handle binding a pinned backbone + ``HotExpertLRUCache`` + ``ExpertPrefetcher``."""

    model: Any
    spec: MoEArchitectureSpec
    reader: FermatMoEReader
    prefetcher: ExpertPrefetcher
    archive_path: Path
    streaming_layers: list[StreamingSwitchGLU]
    kv_cache: Optional[list[Any]] = None
    kv_report: Optional[Any] = None
    tokenizer: Any = None
    conv1d_normalized: list[dict[str, Any]] = field(default_factory=list)
    pinned_bytes: int = 0
    conversion_stats: dict[str, Any] = field(default_factory=dict)
    _owns_archive: bool = False
    _tmp_dir: Optional[str] = None
    _extra_closers: list[Any] = field(default_factory=list, repr=False)

    def stats(self) -> dict[str, Any]:
        p_stats = self.prefetcher.stats()
        return {
            **p_stats,
            "model": self.spec.name,
            "archive_path": str(self.archive_path),
            "streaming_layers": len(self.streaming_layers),
            "pinned_mb": round(self.pinned_bytes / (1024**2), 3),
            "conv1d_normalized_count": len(self.conv1d_normalized),
        }

    def set_runtime_hooks(
        self,
        *,
        cancel_event: Optional[threading.Event] = None,
        on_prefill_layer: Optional[Callable[[int, int, int], None]] = None,
        last_token_logits_only: bool = False,
        hot_only_mode: bool = False,
        adaptive_topk_min: Optional[int] = None,
        adaptive_topk_prob_threshold: Optional[float] = None,
    ) -> None:
        self.prefetcher.cancel_event = cancel_event
        self.prefetcher.on_prefill_layer = on_prefill_layer
        self.prefetcher.last_token_logits_only = bool(last_token_logits_only)
        self.prefetcher.hot_only_mode = bool(hot_only_mode)
        if adaptive_topk_min is not None:
            self.prefetcher.adaptive_topk_min = int(adaptive_topk_min)
        if adaptive_topk_prob_threshold is not None:
            self.prefetcher.adaptive_topk_prob_threshold = float(adaptive_topk_prob_threshold)

    def clear_hot_cache(self) -> None:
        self.prefetcher.cache.clear()

    def prewarm_hot_experts(
        self,
        hot_experts_by_layer: Optional[Mapping[Any, Sequence[int]]] = None,
        *,
        fill_fraction: float = 0.80,
        prior_weight: int = 16,
    ) -> int:
        """Seed hot priors and pre-warm top experts round-robin up to ``fill_fraction * max_bytes``."""
        raw_map = hot_experts_by_layer
        if raw_map is None and isinstance(getattr(self.reader, "metadata", None), Mapping):
            raw_map = self.reader.metadata.get("hot_experts_by_layer")
        if not isinstance(raw_map, Mapping) or not raw_map:
            return 0

        self.prefetcher.cache.seed_hot_priors(raw_map, prior_weight=prior_weight)
        layer_lists: list[tuple[int, list[int]]] = sorted(
            (int(k), [int(e) for e in v])
            for k, v in raw_map.items()
            if v
        )
        if not layer_lists:
            return 0

        max_rank = max(len(lst) for _, lst in layer_lists)
        budget_bytes = int(self.prefetcher.cache.max_bytes * min(0.95, max(0.05, float(fill_fraction))))
        loaded = 0
        pending_eval: list[Any] = []
        stop_warm = False
        for rank in range(max_rank):
            for lyr_i, lst in layer_lists:
                if rank >= len(lst):
                    continue
                if int(self.prefetcher.cache._resident_bytes) >= budget_bytes:
                    stop_warm = True
                    break
                eid_i = lst[rank]
                if not self.reader.has_expert(lyr_i, eid_i):
                    continue
                if self.prefetcher.cache.peek(lyr_i, eid_i) is not None:
                    continue
                pl = self.reader.read_expert(lyr_i, eid_i, unpack=self.prefetcher.unpack_on_read)
                with self.prefetcher.cache._lock:
                    cur_b = int(self.prefetcher.cache._resident_bytes)
                est_b = max(1, int(pl.nbytes))
                if cur_b + est_b > budget_bytes:
                    stop_warm = True
                    break
                stored = self.prefetcher.cache.put_if_absent(pl)
                loaded += 1
                mp = getattr(stored, "metal_packed", None)
                if mp is not None:
                    for mat in mp.projections.values():
                        pending_eval.extend((mat.scales, mat.mins, mat.hi_packed, mat.lo_packed))
            if len(pending_eval) >= 128:
                import mlx.core as mx

                mx.eval(*pending_eval)
                pending_eval.clear()
            if stop_warm:
                break

        if pending_eval:
            import mlx.core as mx

            mx.eval(*pending_eval)
            pending_eval.clear()
        if loaded > 0:
            import mlx.core as mx

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
        return loaded

    def save_hot_profile(self, path: Optional[str | Path] = None, *, top_k_per_layer: int = 32, min_lookups: int = 1000) -> Optional[Path]:
        """Atomically persist learned per-layer hot expert IDs for warm-start across sessions."""
        cache = self.prefetcher.cache
        with cache._lock:
            lookups = int(cache._freq_lookups)
        if lookups < int(min_lookups):
            return None
        hot_map = cache.export_hot_experts(top_k_per_layer=top_k_per_layer, min_freq=2)
        if not hot_map:
            return None
        target = Path(path) if path is not None else _hot_profile_cache_path(self.archive_path)
        if target is None:
            return None
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = target.with_suffix(".tmp")
            payload = {"archive": str(self.archive_path.name), "hot_experts_by_layer": hot_map}
            tmp_p.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp_p, target)
            return target
        except OSError:
            return None

    def close(self) -> None:
        if (
            not self._owns_archive
            and os.environ.get("FERMAT_TESTING", "").strip() != "1"
            and not (isinstance(getattr(self.reader, "metadata", None), Mapping) and self.reader.metadata.get("hot_experts_by_layer"))
        ):
            self.save_hot_profile()
        self.prefetcher.close()
        self.reader.close()
        for closer in list(self._extra_closers):
            try:
                if hasattr(closer, "close"):
                    closer.close()
            except Exception:
                pass
        self._extra_closers.clear()
        if self._owns_archive and self._tmp_dir:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
            self._tmp_dir = None

    def __enter__(self) -> StreamingMoEHandle:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


_UNUSED_NON_TEXT_PREFIXES = (
    "vision_tower.",
    "visual.",
    "model.visual.",
    "multi_modal_projector.",
    "mtp.",
)


def _hot_profile_cache_path(archive_path: str | Path) -> Optional[Path]:
    try:
        p = Path(archive_path).resolve()
        st = p.stat()
    except OSError:
        return None
    digest = hashlib.sha256(f"{p}:{st.st_size}".encode("utf-8")).hexdigest()[:16]
    return Path.home() / ".fermat" / "cache" / f"moe_hot_{digest}.json"


def _load_hot_profile(archive_path: str | Path) -> Optional[dict[str, list[int]]]:
    p = _hot_profile_cache_path(archive_path)
    if p is None or not p.is_file():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        hot = raw.get("hot_experts_by_layer") if isinstance(raw, Mapping) else None
        if isinstance(hot, Mapping) and hot:
            return {str(k): [int(e) for e in v] for k, v in hot.items() if isinstance(v, list) and v}
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None
    return None


def _is_routed_expert_key(key: str) -> bool:
    return any(marker in key for marker in _ROUTED_EXPERT_MARKERS)


def _is_unused_non_text_key(key: str) -> bool:
    return key.startswith(_UNUSED_NON_TEXT_PREFIXES) or ".mtp." in key


def _is_streamed_ngram_key(key: str) -> bool:
    return ".ngram_embedding." in key


def _resolve_mlx_lm_classes(cfg: Mapping[str, Any]) -> tuple[Any, Any]:
    from mlx_lm.utils import _get_classes

    try:
        return _get_classes(dict(cfg))
    except Exception as orig_exc:
        mtype = str(cfg.get("model_type") or "").lower()
        if not mtype and isinstance(cfg.get("text_config"), Mapping):
            mtype = str(cfg["text_config"].get("model_type") or "").lower()
        if mtype in ("qwen4_moe", "qwen4_moe_text", "qwen4_exp"):
            from mlx_lm.models import qwen4_exp

            return qwen4_exp.Model, qwen4_exp.ModelArgs
        raise orig_exc


def _pread_exact(fd: int, size: int, offset: int) -> bytes:
    buf = bytearray(size)
    mv = memoryview(buf)
    done = 0
    while done < size:
        chunk = os.pread(fd, size - done, offset + done)
        if not chunk:
            raise EOFError(f"Unexpected EOF during os.pread at offset={offset + done}, remaining={size - done}")
        n = len(chunk)
        mv[done : done + n] = chunk
        done += n
    return bytes(buf)


def _pread_sorted_rows(
    fd: int,
    base_off: int,
    row_bytes: int,
    sorted_row_ids: Sequence[int],
    *,
    max_gap_bytes: int = 4096,
    max_span_bytes: int = 256 * 1024,
) -> bytes:
    """Coalesce sorted row reads within ``max_gap_bytes`` into bounded ``os.pread`` spans."""
    n = len(sorted_row_ids)
    if n == 0 or row_bytes <= 0:
        return b""
    out = bytearray(n * row_bytes)
    mv_out = memoryview(out)
    i = 0
    while i < n:
        r_start = int(sorted_row_ids[i])
        r_end = r_start
        j = i + 1
        while j < n:
            r_next = int(sorted_row_ids[j])
            gap_bytes = max(0, r_next - r_end - 1) * row_bytes
            span_bytes = (r_next - r_start + 1) * row_bytes
            if gap_bytes > max_gap_bytes or span_bytes > max_span_bytes:
                break
            r_end = r_next
            j += 1
        span_len = (r_end - r_start + 1) * row_bytes
        raw_span = _pread_exact(fd, span_len, base_off + r_start * row_bytes)
        mv_span = memoryview(raw_span)
        for k in range(i, j):
            rel = (int(sorted_row_ids[k]) - r_start) * row_bytes
            dst = k * row_bytes
            mv_out[dst : dst + row_bytes] = mv_span[rel : rel + row_bytes]
        i = j
    return bytes(out)


_STREAMING_NGRAM_TABLE_CLS: Optional[Any] = None


def StreamingNGramTable(
    shard_specs: Mapping[str, Mapping[str, Any]],
    *,
    max_cache_rows: int = 4096,
    bits: int = 4,
    group_size: int = 64,
    mode: str = "affine",
    head_dim: Optional[int] = None,
    nocache: bool = True,
) -> Any:
    """On-demand ``os.pread`` safetensors lookup table for massive Qwen4 PLE N-gram tables.

    Stores zero pinned Metal arrays in ``parameters()`` and caches decoded rows in a bounded
    CPU numpy ``OrderedDict`` LRU (``uint16`` for BF16/F16) with coalesced range reads.
    """
    global _STREAMING_NGRAM_TABLE_CLS
    if _STREAMING_NGRAM_TABLE_CLS is None:
        import mlx.core as mx
        import mlx.nn as nn

        class _Impl(nn.Module):
            def __init__(
                self,
                specs: Mapping[str, Mapping[str, Any]],
                *,
                max_rows: int,
                q_bits: int,
                q_group_size: int,
                q_mode: str,
                emb_dim: Optional[int],
                no_cache: bool,
            ) -> None:
                super().__init__()
                w_spec = specs["weight"]
                w_shape = [int(v) for v in w_spec["shape"]]
                if len(w_shape) != 2:
                    raise ValueError(f"Expected 2D weight tensor for StreamingNGramTable, got {w_shape}")
                self._num_rows = int(w_shape[0])
                self._w_cols = int(w_shape[1])
                self._w_dtype_str = str(w_spec["dtype"])
                _, w_item = _SAFETENSORS_DTYPE_INFO[self._w_dtype_str]
                self._w_row_bytes = self._w_cols * int(w_item)
                self._w_base = int(w_spec["data_start"]) + int(w_spec["data_offsets"][0])
                self._w_path = str(w_spec["path"])

                self._has_scales = "scales" in specs
                self._has_biases = "biases" in specs
                self._mode = str(q_mode)
                self._max_cache_rows = max(0, int(max_rows))
                self._nocache = bool(no_cache)
                self._lock = threading.Lock()
                self._lru: OrderedDict[int, np.ndarray] = OrderedDict()
                self._fds: dict[str, int] = {}
                self.cache_hits = 0
                self.cache_misses = 0

                if self._has_scales:
                    s_spec = specs["scales"]
                    s_shape = [int(v) for v in s_spec["shape"]]
                    self._s_cols = int(s_shape[1])
                    self._s_dtype_str = str(s_spec["dtype"])
                    _, s_item = _SAFETENSORS_DTYPE_INFO[self._s_dtype_str]
                    self._s_row_bytes = self._s_cols * int(s_item)
                    self._s_base = int(s_spec["data_start"]) + int(s_spec["data_offsets"][0])
                    self._s_path = str(s_spec["path"])
                    eff_bits = int(q_bits)
                    if emb_dim and self._w_cols > 0:
                        inferred_b = (self._w_cols * 32) // max(1, int(emb_dim))
                        if inferred_b in (2, 3, 4, 5, 6, 8) and (inferred_b * int(emb_dim)) == (self._w_cols * 32):
                            eff_bits = inferred_b
                    self._bits = eff_bits
                    self._out_dim = int(emb_dim) if emb_dim else ((self._w_cols * 32) // max(1, eff_bits))
                    eff_gs = int(q_group_size)
                    if self._s_cols > 0 and self._out_dim % self._s_cols == 0:
                        inferred_gs = self._out_dim // self._s_cols
                        if inferred_gs in (32, 64, 128):
                            eff_gs = inferred_gs
                    self._group_size = eff_gs
                    self._target_dtype_str = self._s_dtype_str

                    if self._has_biases:
                        b_spec = specs["biases"]
                        b_shape = [int(v) for v in b_spec["shape"]]
                        self._b_cols = int(b_shape[1])
                        self._b_dtype_str = str(b_spec["dtype"])
                        _, b_item = _SAFETENSORS_DTYPE_INFO[self._b_dtype_str]
                        self._b_row_bytes = self._b_cols * int(b_item)
                        self._b_base = int(b_spec["data_start"]) + int(b_spec["data_offsets"][0])
                        self._b_path = str(b_spec["path"])
                else:
                    self._bits = 0
                    self._group_size = 0
                    self._out_dim = int(emb_dim) if emb_dim else self._w_cols
                    self._target_dtype_str = self._w_dtype_str

                if self._target_dtype_str == "BF16":
                    self._target_mx_dtype = mx.bfloat16
                    self._cache_np_dtype = np.dtype("<u2")
                elif self._target_dtype_str == "F16":
                    self._target_mx_dtype = mx.float16
                    self._cache_np_dtype = np.dtype("<u2")
                else:
                    self._target_mx_dtype = mx.float32
                    self._cache_np_dtype = np.dtype("<f4")

            def _get_fd(self, path_str: str) -> int:
                fd = self._fds.get(path_str)
                if fd is None:
                    fd = os.open(path_str, os.O_RDONLY)
                    if self._nocache and hasattr(fcntl, "F_NOCACHE"):
                        try:
                            fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
                        except OSError:
                            pass
                    self._fds[path_str] = fd
                return fd

            @staticmethod
            def _raw_to_mx(raw_bytes: bytes, rows: int, cols: int, dtype_str: str) -> Any:
                if dtype_str == "BF16":
                    arr = np.frombuffer(raw_bytes, dtype=np.dtype("<u2")).reshape(rows, cols).copy()
                    return mx.array(arr).view(mx.bfloat16)
                if dtype_str == "F16":
                    arr = np.frombuffer(raw_bytes, dtype=np.dtype("<f2")).reshape(rows, cols).copy()
                    return mx.array(arr).astype(mx.float16)
                arr = np.frombuffer(raw_bytes, dtype=np.dtype("<f4")).reshape(rows, cols).copy()
                return mx.array(arr).astype(mx.float32)

            def __call__(self, indices: Any) -> Any:
                orig_shape = tuple(int(d) for d in getattr(indices, "shape", ()))
                flat = np.asarray(indices, dtype=np.int64).reshape(-1)
                if flat.size == 0:
                    return mx.zeros((*orig_shape, self._out_dim), dtype=self._target_mx_dtype)
                if self._num_rows > 0:
                    flat = flat % self._num_rows
                uniq_ids, inv = np.unique(flat, return_inverse=True)
                rows_out = np.empty((len(uniq_ids), self._out_dim), dtype=self._cache_np_dtype)
                missing_pos: list[int] = []
                missing_rids: list[int] = []

                with self._lock:
                    for pos, rid_v in enumerate(uniq_ids):
                        rid = int(rid_v)
                        hit = self._lru.get(rid)
                        if hit is not None:
                            self._lru.move_to_end(rid)
                            rows_out[pos] = hit
                            self.cache_hits += 1
                        else:
                            missing_pos.append(pos)
                            missing_rids.append(rid)
                            self.cache_misses += 1

                if missing_rids:
                    m = len(missing_rids)
                    with self._lock:
                        fd_w = self._get_fd(self._w_path)
                        fd_s = self._get_fd(self._s_path) if self._has_scales else -1
                        fd_b = self._get_fd(self._b_path) if (self._has_scales and self._has_biases) else -1
                    w_raw = _pread_sorted_rows(fd_w, self._w_base, self._w_row_bytes, missing_rids)
                    if self._has_scales:
                        s_raw = _pread_sorted_rows(fd_s, self._s_base, self._s_row_bytes, missing_rids)
                        wq_np = np.frombuffer(w_raw, dtype=np.dtype("<u4")).reshape(m, self._w_cols).copy()
                        wq = mx.array(wq_np)
                        sc = self._raw_to_mx(s_raw, m, self._s_cols, self._s_dtype_str)
                        bi = None
                        if self._has_biases:
                            b_raw = _pread_sorted_rows(fd_b, self._b_base, self._b_row_bytes, missing_rids)
                            bi = self._raw_to_mx(b_raw, m, self._b_cols, self._b_dtype_str)
                        dq = mx.dequantize(
                            wq,
                            sc,
                            biases=bi,
                            group_size=self._group_size,
                            bits=self._bits,
                            mode=self._mode,
                            dtype=self._target_mx_dtype,
                        )
                        if self._target_dtype_str == "BF16":
                            dq_np = np.asarray(dq.view(mx.uint16))
                        elif self._target_dtype_str == "F16":
                            dq_np = np.asarray(dq.astype(mx.float16).view(mx.uint16))
                        else:
                            dq_np = np.asarray(dq.astype(mx.float32))
                    else:
                        dq_np = np.frombuffer(w_raw, dtype=self._cache_np_dtype).reshape(m, self._out_dim).copy()

                    rows_out[missing_pos] = dq_np
                    if self._max_cache_rows > 0:
                        with self._lock:
                            for idx_m, rid in enumerate(missing_rids):
                                self._lru[rid] = dq_np[idx_m].copy()
                                self._lru.move_to_end(rid)
                                while len(self._lru) > self._max_cache_rows:
                                    self._lru.popitem(last=False)

                gathered = rows_out[inv].reshape(*orig_shape, self._out_dim)
                if self._target_dtype_str == "BF16":
                    return mx.array(gathered).view(mx.bfloat16)
                if self._target_dtype_str == "F16":
                    return mx.array(gathered.view(np.dtype("<f2"))).astype(mx.float16)
                return mx.array(gathered).astype(mx.float32)

            def close(self) -> None:
                with self._lock:
                    for fd in self._fds.values():
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                    self._fds.clear()
                    self._lru.clear()

        _STREAMING_NGRAM_TABLE_CLS = _Impl

    return _STREAMING_NGRAM_TABLE_CLS(
        shard_specs,
        max_rows=max_cache_rows,
        q_bits=bits,
        q_group_size=group_size,
        q_mode=mode,
        emb_dim=head_dim,
        no_cache=nocache,
    )


def _wire_streaming_ngram_tables(
    model: Any,
    root: Path,
    weight_map: Mapping[str, str],
    headers: Mapping[str, tuple[int, dict[str, dict[str, Any]]]],
    *,
    cfg: Mapping[str, Any],
    max_cache_rows: int = 4096,
    nocache: bool = True,
) -> list[Any]:
    from fermat.mlx_plugin import find_decoder_layers

    qcfg = cfg.get("quantization") if isinstance(cfg.get("quantization"), Mapping) else {}
    def_bits = int(qcfg.get("bits", 4)) if qcfg else 4
    def_gs = int(qcfg.get("group_size", 64)) if qcfg else 64
    def_mode = str(qcfg.get("mode", "affine")) if qcfg else "affine"

    layers = find_decoder_layers(model)
    attached: list[Any] = []
    for lyr_idx, layer in enumerate(layers):
        ple = getattr(layer, "ple", None)
        ple_emb = getattr(ple, "ple_embedding", None) if ple is not None else None
        tables = getattr(ple_emb, "ngram_embedding", None) if ple_emb is not None else None
        if not isinstance(tables, list) or not tables:
            continue
        for h_idx, old_tbl in enumerate(tables):
            base_candidates = (
                f"model.layers.{lyr_idx}.ple.ple_embedding.ngram_embedding.{h_idx}",
                f"model.language_model.layers.{lyr_idx}.ple.ple_embedding.ngram_embedding.{h_idx}",
                f"language_model.layers.{lyr_idx}.ple.ple_embedding.ngram_embedding.{h_idx}",
                f"layers.{lyr_idx}.ple.ple_embedding.ngram_embedding.{h_idx}",
            )
            matched_base: Optional[str] = None
            for cand in base_candidates:
                if f"{cand}.weight" in weight_map:
                    matched_base = cand
                    break
            if matched_base is None:
                continue
            shard_specs: dict[str, dict[str, Any]] = {}
            for part in ("weight", "scales", "biases"):
                k = f"{matched_base}.{part}"
                shard = weight_map.get(k)
                if shard is None:
                    continue
                data_start, hdr = headers[shard]
                meta = hdr[k]
                shard_specs[part] = {
                    "path": root / shard,
                    "data_start": int(data_start),
                    "shape": list(meta["shape"]),
                    "dtype": str(meta["dtype"]),
                    "data_offsets": list(meta["data_offsets"]),
                }
            if "weight" not in shard_specs:
                continue
            old_w = getattr(old_tbl, "weight", None)
            emb_dim = int(old_w.shape[-1]) if old_w is not None and len(getattr(old_w, "shape", ())) >= 2 else None
            path_ov = None
            if isinstance(qcfg, Mapping):
                for ov_k in (
                    matched_base,
                    f"model.layers.{lyr_idx}.ple.ple_embedding.ngram_embedding.{h_idx}",
                    f"layers.{lyr_idx}.ple.ple_embedding.ngram_embedding.{h_idx}",
                ):
                    if isinstance(qcfg.get(ov_k), Mapping):
                        path_ov = qcfg[ov_k]
                        break
            t_bits = int(path_ov.get("bits", def_bits)) if path_ov else def_bits
            t_gs = int(path_ov.get("group_size", def_gs)) if path_ov else def_gs
            t_mode = str(path_ov.get("mode", def_mode)) if path_ov else def_mode
            new_tbl = StreamingNGramTable(
                shard_specs,
                max_cache_rows=max_cache_rows,
                bits=t_bits,
                group_size=t_gs,
                mode=t_mode,
                head_dim=emb_dim,
                nocache=nocache,
            )
            tables[h_idx] = new_tbl
            attached.append(new_tbl)
            del old_tbl
    return attached


def _extract_cache_states(c: Any) -> list[Any]:
    out: list[Any] = []
    if c is None:
        return out
    caches = getattr(c, "caches", None)
    if caches is not None:
        for sub in caches:
            out.extend(_extract_cache_states(sub))
        return out
    st = getattr(c, "state", None)
    if st is None:
        return out
    if isinstance(st, (list, tuple)):
        for item in st:
            if item is not None:
                out.append(item)
    else:
        out.append(st)
    return out


def _attach_layer_cache_eval_hook(layers: Sequence[Any], prefetcher: ExpertPrefetcher) -> None:
    import mlx.core as mx

    seen_classes: set[type] = set()
    for lyr in layers:
        cls = type(lyr)
        if cls in seen_classes:
            continue
        seen_classes.add(cls)
        orig_call = cls.__call__
        if getattr(orig_call, "_fermat_layer_cache_eval_wrapped", False):
            continue

        def _wrapped_call(self_lyr: Any, x: Any, *args: Any, _orig: Any = orig_call, **kwargs: Any) -> Any:
            sw = self_lyr.__dict__.get("_fermat_sw_cache")
            if sw is None or getattr(sw.prefetcher, "_closed", False):
                blk = _find_moe_block_on_layer(self_lyr)
                cand_sw = getattr(blk, "switch_mlp", None) if blk is not None else None
                if isinstance(cand_sw, StreamingSwitchGLU) and not getattr(cand_sw.prefetcher, "_closed", False):
                    sw = cand_sw
                    self_lyr.__dict__["_fermat_sw_cache"] = sw
                else:
                    sw = None
                    self_lyr.__dict__.pop("_fermat_sw_cache", None)
            is_streaming = sw is not None
            if is_streaming:
                sw._check_cancel()
            y = _orig(self_lyr, x, *args, **kwargs)
            if is_streaming and getattr(x, "ndim", 0) >= 2:
                seq_q = int(x.shape[1])
                cache_arg = kwargs.get("cache", None)
                if cache_arg is None:
                    for a in args:
                        if a is not None and not hasattr(a, "shape") and not isinstance(a, str) and (
                            hasattr(a, "state") or hasattr(a, "caches")
                        ):
                            cache_arg = a
                            break
                if 1 <= seq_q <= 8:
                    if sw.prefetch_ahead and sw._hc_lookahead_active and not sw.prefetcher.hot_only_mode:
                        if hasattr(mx, "async_eval") and hasattr(y, "shape"):
                            mx.async_eval(y)
                        if sw.layer_idx + 1 >= sw.n_layers_total:
                            sw.prefetcher.cancel_lookahead()
                    if cache_arg is not None and type(cache_arg).__name__ == "CacheList" and getattr(cache_arg, "caches", None):
                        _sub0 = cache_arg.caches[0]
                        if hasattr(_sub0, "release_transient"):
                            _sub0.release_transient()
                elif seq_q > 16:
                    to_eval: list[Any] = (
                        [y]
                        if hasattr(y, "shape")
                        else [item for item in y if hasattr(item, "shape")]
                        if isinstance(y, (tuple, list))
                        else []
                    )
                    to_eval.extend(_extract_cache_states(cache_arg))
                    if to_eval:
                        mx.eval(*to_eval)
                        if cache_arg is not None and type(cache_arg).__name__ == "CacheList" and getattr(cache_arg, "caches", None):
                            _sub0 = cache_arg.caches[0]
                            if hasattr(_sub0, "release_transient"):
                                _sub0.release_transient()
                        if hasattr(mx, "clear_cache"):
                            mx.clear_cache()
            return y

        _wrapped_call._fermat_layer_cache_eval_wrapped = True  # type: ignore[attr-defined]
        cls.__call__ = _wrapped_call  # type: ignore[method-assign]


def _extract_layer_idx_from_key(key: str) -> Optional[int]:
    m = _LAYER_INDEX_RE.search(key)
    return int(m.group(1)) if m is not None else None


def _find_moe_block_on_layer(layer: Any) -> Optional[Any]:
    for attr in ("mlp", "feed_forward", "block_sparse_moe"):
        cand = getattr(layer, attr, None)
        if cand is not None and (
            hasattr(cand, "switch_mlp")
            or hasattr(cand, "experts")
            or isinstance(cand, StreamingSwitchGLU)
        ):
            return cand
    return None


def build_offline_moe_transformer(
    *,
    vocab_size: int = 2048,
    hidden_size: int = 512,
    moe_intermediate_size: int = 512,
    n_layers: int = 4,
    n_experts: int = 16,
    top_k: int = 4,
    n_heads: Optional[int] = None,
    n_kv_heads: int = 2,
    head_dim: Optional[int] = None,
    rope_theta: float = 10000.0,
    norm_topk_prob: bool = True,
    has_shared_expert: bool = False,
    shared_intermediate_size: Optional[int] = None,
    include_ple_conv1d: bool = False,
    ple_channels: Optional[int] = None,
    ple_kernel_size: int = 4,
    ple_pytorch_layout: bool = False,
    tie_word_embeddings: bool = False,
    empty_experts: bool = False,
    model_type: str = "qwen4_moe",
    dtype: str = "float16",
    seed: int = 2026,
) -> Any:
    """Build a pure-MLX GQA + RoPE + SwiGLU Sparse-MoE transformer (with optional PLE conv1d) cleanly offline."""
    import mlx.core as mx
    import mlx.nn as nn

    eff_head_dim = int(head_dim) if head_dim is not None else (64 if int(hidden_size) < 1024 else 128)
    eff_n_heads = int(n_heads) if n_heads is not None else max(1, int(hidden_size) // eff_head_dim)
    if eff_n_heads % max(1, int(n_kv_heads)) != 0:
        eff_n_heads = max(int(n_kv_heads), (eff_n_heads // int(n_kv_heads)) * int(n_kv_heads))
    mx_dtype = getattr(mx, dtype)
    rng = np.random.default_rng(int(seed))

    def _init_w(shape: tuple[int, ...], scale: float = 0.02) -> mx.array:
        arr = rng.normal(0.0, scale, size=shape).astype(np.float32)
        return mx.array(arr, dtype=mx_dtype)

    class _MatSwitchGLU(nn.Module):
        def __init__(self, h: int, m_inter: int, e: int) -> None:
            super().__init__()
            self.num_experts = int(e)
            if not empty_experts:
                s = 1.0 / math.sqrt(max(1, h))
                self.gate_proj_w = _init_w((e, m_inter, h), scale=s * 0.5)
                self.up_proj_w = _init_w((e, m_inter, h), scale=s * 0.5)
                self.down_proj_w = _init_w((e, h, m_inter), scale=1.0 / math.sqrt(max(1, m_inter)) * 0.5)

        def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
            orig_sh = x.shape
            h_dim = int(orig_sh[-1])
            flat_x = x.reshape(-1, h_dim)
            idx_np = np.asarray(indices, dtype=np.int64).reshape(-1, indices.shape[-1])
            n_t, k_v = idx_np.shape
            flat_f = flat_x.astype(mx.float32)
            out_rows: list[mx.array] = []
            for t in range(n_t):
                xt = flat_f[t : t + 1]
                k_outs: list[mx.array] = []
                for slot in range(k_v):
                    eid = int(idx_np[t, slot])
                    gw = self.gate_proj_w[eid].astype(mx.float32)
                    uw = self.up_proj_w[eid].astype(mx.float32)
                    dw = self.down_proj_w[eid].astype(mx.float32)
                    g = xt @ gw.T
                    u = xt @ uw.T
                    act = (g * mx.sigmoid(g)) * u
                    k_outs.append((act @ dw.T)[0])
                out_rows.append(mx.stack(k_outs, axis=0))
            stacked = mx.stack(out_rows, axis=0).astype(x.dtype)
            return stacked.reshape(*orig_sh[:-1], k_v, h_dim)

    class _Conv1dHolder(nn.Module):
        def __init__(self, channels: int, k_size: int) -> None:
            super().__init__()
            raw = rng.normal(0.0, 0.01, size=(channels, 1, k_size) if ple_pytorch_layout else (channels, k_size, 1)).astype(
                np.float32
            )
            self.weight = mx.array(raw, dtype=mx_dtype)

    class _PLEBlock(nn.Module):
        def __init__(self, channels: int, k_size: int) -> None:
            super().__init__()
            self.channels = int(channels)
            self.kernel_size = int(k_size)
            self.conv1d = _Conv1dHolder(self.channels, self.kernel_size)

        def __call__(self, x: mx.array) -> mx.array:
            w = self.conv1d.weight
            w_np = np.asarray(w, dtype=np.float32)
            if w_np.ndim == 3 and w_np.shape[1] == 1 and w_np.shape[2] != 1:
                w = mx.array(normalize_ple_conv1d_weight(w_np, target_layout="mlx"), dtype=x.dtype)
            bsz, seqlen, hdim = x.shape
            c_dim = int(w.shape[0])
            if c_dim == hdim:
                x_in = x
            elif c_dim > hdim and c_dim % hdim == 0:
                x_in = mx.repeat(x, c_dim // hdim, axis=-1)
            else:
                return x
            pad = max(0, int(w.shape[1]) - 1)
            x_pad = mx.pad(x_in, [(0, 0), (pad, 0), (0, 0)]) if pad > 0 else x_in
            y = mx.conv1d(x_pad.astype(w.dtype), w, groups=c_dim).astype(x.dtype)
            if c_dim > hdim and c_dim % hdim == 0:
                y = y.reshape(bsz, seqlen, hdim, c_dim // hdim).mean(axis=-1)
            return x + y * mx.array(0.05, dtype=x.dtype)

    class _Attention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_heads = eff_n_heads
            self.n_kv_heads = int(n_kv_heads)
            self.head_dim = eff_head_dim
            self.scale = eff_head_dim ** -0.5
            s = 1.0 / math.sqrt(max(1, int(hidden_size)))
            self.q_proj = nn.Linear(hidden_size, eff_n_heads * eff_head_dim, bias=False)
            self.k_proj = nn.Linear(hidden_size, int(n_kv_heads) * eff_head_dim, bias=False)
            self.v_proj = nn.Linear(hidden_size, int(n_kv_heads) * eff_head_dim, bias=False)
            self.o_proj = nn.Linear(eff_n_heads * eff_head_dim, hidden_size, bias=False)
            self.q_proj.weight = _init_w((eff_n_heads * eff_head_dim, hidden_size), scale=s)
            self.k_proj.weight = _init_w((int(n_kv_heads) * eff_head_dim, hidden_size), scale=s)
            self.v_proj.weight = _init_w((int(n_kv_heads) * eff_head_dim, hidden_size), scale=s)
            self.o_proj.weight = _init_w((hidden_size, eff_n_heads * eff_head_dim), scale=s)
            self.rope = nn.RoPE(eff_head_dim, traditional=False, base=rope_theta)

        def __call__(self, x: mx.array, mask: Optional[Any] = None, cache: Optional[Any] = None) -> mx.array:
            B, L, _ = x.shape
            q = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            if cache is not None:
                offset = int(getattr(cache, "offset", 0))
                q = self.rope(q, offset=offset)
                k = self.rope(k, offset=offset)
                k, v = cache.update_and_fetch(k, v)
            else:
                q = self.rope(q)
                k = self.rope(k)
            eff_mask = mask if (mask is not None or L == 1) else "causal"
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=eff_mask)
            out = out.transpose(0, 2, 1, 3).reshape(B, L, self.n_heads * self.head_dim)
            return self.o_proj(out)

    class _SharedMLP(nn.Module):
        def __init__(self, h: int, inter: int) -> None:
            super().__init__()
            s = 1.0 / math.sqrt(max(1, h))
            self.gate_proj = nn.Linear(h, inter, bias=False)
            self.up_proj = nn.Linear(h, inter, bias=False)
            self.down_proj = nn.Linear(inter, h, bias=False)
            self.gate_proj.weight = _init_w((inter, h), scale=s * 0.5)
            self.up_proj.weight = _init_w((inter, h), scale=s * 0.5)
            self.down_proj.weight = _init_w((h, inter), scale=1.0 / math.sqrt(max(1, inter)) * 0.5)

        def __call__(self, x: mx.array) -> mx.array:
            return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

    class _SparseMoEBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_experts = int(n_experts)
            self.top_k = min(int(top_k), int(n_experts))
            self.norm_topk_prob = bool(norm_topk_prob)
            self.gate = nn.Linear(hidden_size, self.num_experts, bias=False)
            self.gate.weight = _init_w((self.num_experts, hidden_size), scale=0.05)
            self.switch_mlp = _MatSwitchGLU(hidden_size, moe_intermediate_size, self.num_experts)
            if has_shared_expert:
                s_inter = int(shared_intermediate_size) if shared_intermediate_size is not None else moe_intermediate_size
                self.shared_expert: Optional[nn.Module] = _SharedMLP(hidden_size, s_inter)
            else:
                self.shared_expert = None

        def __call__(self, x: mx.array) -> mx.array:
            bsz, seqlen, hdim = x.shape
            flat_x = x.reshape(-1, hdim)
            logits = self.gate(flat_x)
            probs = mx.softmax(logits, axis=-1, precise=True)
            k = self.top_k
            indices = mx.stop_gradient(mx.argpartition(-probs, kth=k - 1, axis=-1)[..., :k])
            scores = mx.take_along_axis(probs, indices, axis=-1)
            if self.norm_topk_prob:
                scores = scores / mx.maximum(mx.sum(scores, axis=-1, keepdims=True), mx.array(1e-9, dtype=scores.dtype))
            y = self.switch_mlp(flat_x, indices)
            out = (y * scores[..., None]).sum(axis=-2).astype(x.dtype)
            if self.shared_expert is not None:
                out = out + self.shared_expert(flat_x)
            return out.reshape(bsz, seqlen, hdim)

    class _DecoderLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_layernorm = nn.RMSNorm(hidden_size)
            self.self_attn = _Attention()
            self.post_attention_layernorm = nn.RMSNorm(hidden_size)
            if include_ple_conv1d:
                c_ch = int(ple_channels) if ple_channels is not None else int(hidden_size)
                self.ple: Optional[nn.Module] = _PLEBlock(c_ch, int(ple_kernel_size))
            else:
                self.ple = None
            self.mlp = _SparseMoEBlock()

        def __call__(self, x: mx.array, mask: Optional[Any] = None, cache: Optional[Any] = None) -> mx.array:
            h = x + self.self_attn(self.input_layernorm(x), mask=mask, cache=cache)
            if self.ple is not None:
                h = self.ple(h)
            return h + self.mlp(self.post_attention_layernorm(h))

    class _InnerModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
            self.embed_tokens.weight = _init_w((vocab_size, hidden_size), scale=0.02)
            self.layers = [_DecoderLayer() for _ in range(int(n_layers))]
            self.norm = nn.RMSNorm(hidden_size)

        def __call__(self, inputs: mx.array, cache: Optional[list[Any]] = None) -> mx.array:
            h = self.embed_tokens(inputs)
            L = int(inputs.shape[1])
            mask: Any = "causal" if L > 1 else None
            if cache is None:
                cache = [None] * len(self.layers)
            for lyr, c in zip(self.layers, cache):
                h = lyr(h, mask=mask, cache=c)
            return self.norm(h)

    class OfflineMoETransformer(nn.Module):
        """Compact, self-contained Option-A Sparse-MoE Transformer supporting Fermat KIVI KV + ``StreamingSwitchGLU``."""

        def __init__(self) -> None:
            super().__init__()
            self.model_type = str(model_type)
            self.args = SimpleNamespace(
                model_type=str(model_type),
                vocab_size=int(vocab_size),
                hidden_size=int(hidden_size),
                moe_intermediate_size=int(moe_intermediate_size),
                num_hidden_layers=int(n_layers),
                num_attention_heads=eff_n_heads,
                num_key_value_heads=int(n_kv_heads),
                head_dim=eff_head_dim,
                num_experts=int(n_experts),
                num_experts_per_tok=int(top_k),
                tie_word_embeddings=bool(tie_word_embeddings),
            )
            self.model = _InnerModel()
            if not tie_word_embeddings:
                self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
                self.lm_head.weight = _init_w((vocab_size, hidden_size), scale=0.02)

        def make_cache(self) -> list[Any]:
            try:
                from mlx_lm.models.cache import KVCache as _MlxLmKVCache

                return [_MlxLmKVCache() for _ in self.model.layers]
            except Exception:
                class KVCache:
                    def __init__(self) -> None:
                        self.keys: Optional[mx.array] = None
                        self.values: Optional[mx.array] = None
                        self.offset = 0

                    def update_and_fetch(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
                        if self.keys is None:
                            self.keys, self.values = k, v
                        else:
                            self.keys = mx.concatenate([self.keys, k], axis=2)
                            self.values = mx.concatenate([self.values, v], axis=2)
                        self.offset = int(self.keys.shape[2])
                        return self.keys, self.values

                    @property
                    def nbytes(self) -> int:
                        if self.keys is None or self.values is None:
                            return 0
                        return int(self.keys.nbytes + self.values.nbytes)

                return [KVCache() for _ in self.model.layers]

        def __call__(self, inputs: mx.array, cache: Optional[list[Any]] = None) -> mx.array:
            out = self.model(inputs, cache=cache)
            if self.args.tie_word_embeddings:
                return self.model.embed_tokens.as_linear(out)
            return self.lm_head(out)

    model = OfflineMoETransformer()
    model.eval()
    mx.eval(model.parameters())
    return model


def _extract_switch_expert_weights(sw: Any, expert_idx: int) -> dict[str, np.ndarray]:
    """Read one routed expert `(gate_proj, up_proj, down_proj)` cleanly from an in-memory ``SwitchGLU``."""
    import mlx.core as mx

    # Offline _MatSwitchGLU shape `(E, out, in)` arrays
    if hasattr(sw, "gate_proj_w"):
        return {
            "gate_proj": np.asarray(sw.gate_proj_w[expert_idx].astype(mx.float32)),
            "up_proj": np.asarray(sw.up_proj_w[expert_idx].astype(mx.float32)),
            "down_proj": np.asarray(sw.down_proj_w[expert_idx].astype(mx.float32)),
        }

    out: dict[str, np.ndarray] = {}
    for proj in _PROJ_ORDER:
        mod = getattr(sw, proj)
        if hasattr(mod, "scales") and getattr(mod, "scales") is not None:
            w_e = mod.weight[expert_idx]
            s_e = mod.scales[expert_idx]
            b_e = mod.biases[expert_idx] if getattr(mod, "biases", None) is not None else None
            dq = mx.dequantize(
                w_e,
                s_e,
                b_e,
                group_size=int(getattr(mod, "group_size", 64)),
                bits=int(getattr(mod, "bits", 4)),
                mode=str(getattr(mod, "mode", "affine")),
            )
            out[proj] = np.asarray(dq.astype(mx.float32))
        else:
            out[proj] = np.asarray(mod.weight[expert_idx].astype(mx.float32))
    return out


def _estimate_model_param_bytes(model: Any) -> int:
    from mlx.utils import tree_flatten

    return sum(int(arr.nbytes) for _, arr in tree_flatten(model.parameters()) if hasattr(arr, "nbytes"))


def _load_pinned_safetensors_weights(
    root: Path,
    weight_map: Mapping[str, str],
    headers: Mapping[str, tuple[int, dict[str, dict[str, Any]]]],
    *,
    max_layers: Optional[int],
    normalize_conv1d: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    import mlx.core as mx

    pinned: dict[str, Any] = {}
    conv1d_norm: list[dict[str, Any]] = []
    for key in sorted(weight_map):
        if _is_routed_expert_key(key) or _is_unused_non_text_key(key) or _is_streamed_ngram_key(key):
            continue
        if max_layers is not None:
            l_idx = _extract_layer_idx_from_key(key)
            if l_idx is not None and l_idx >= int(max_layers):
                continue
        shard = weight_map[key]
        hdr_info = headers[shard]
        meta = hdr_info[1][key]
        arr_np = read_safetensors_tensor(
            root / shard,
            key,
            header_info=hdr_info,
            normalize_conv1d=normalize_conv1d,
        )
        if key.endswith(".conv1d.weight") or key.endswith(".conv.weight"):
            orig_sh = list(meta["shape"])
            mlx_arr = normalize_ple_conv1d_weight(arr_np, target_layout="mlx") if arr_np.ndim == 3 else arr_np
            conv1d_norm.append({"key": key, "orig_shape": orig_sh, "mlx_shape": list(mlx_arr.shape)})
        arr_mx = mx.array(arr_np)
        if meta["dtype"] == "BF16":
            arr_mx = arr_mx.astype(mx.bfloat16)
        pinned[key] = arr_mx
    return pinned, conv1d_norm


def _remap_pinned_weights_to_offline(pinned: Mapping[str, Any], target_keys: set[str]) -> list[tuple[str, Any]]:
    matched: list[tuple[str, Any]] = []
    for k, v in pinned.items():
        if k in target_keys:
            matched.append((k, v))
            continue
        stripped = k
        if stripped.startswith("language_model."):
            stripped = stripped[len("language_model.") :]
        if stripped in target_keys:
            matched.append((stripped, v))
            continue
        if not stripped.startswith("model.") and f"model.{stripped}" in target_keys:
            matched.append((f"model.{stripped}", v))
    return matched


def _try_quantize_pinned_mlx_model(model: Any, cfg: Mapping[str, Any], pinned: Mapping[str, Any]) -> None:
    import mlx.nn as nn

    qcfg = cfg.get("quantization")
    if not isinstance(qcfg, Mapping) or "bits" not in qcfg or "group_size" not in qcfg:
        return

    def _class_predicate(path: str, module: Any) -> Any:
        if path in qcfg and isinstance(qcfg[path], Mapping):
            return dict(qcfg[path])
        if not hasattr(module, "to_quantized"):
            return False
        if f"{path}.scales" not in pinned:
            return False
        w_sc = pinned[f"{path}.scales"]
        w_pk = pinned.get(f"{path}.weight")
        gs = int(qcfg["group_size"])
        bits = int(qcfg["bits"])
        if w_pk is not None and w_sc is not None and int(w_pk.shape[-1]) > 0 and int(w_sc.shape[-1]) > 0:
            elems = (int(w_pk.shape[-1]) * 32) // max(1, bits)
            inferred_gs = elems // max(1, int(w_sc.shape[-1]))
            if inferred_gs in (32, 64, 128):
                gs = inferred_gs
        return {"group_size": gs, "bits": bits, "mode": str(qcfg.get("mode", "affine"))}

    nn.quantize(
        model,
        group_size=int(qcfg["group_size"]),
        bits=int(qcfg["bits"]),
        mode=str(qcfg.get("mode", "affine")),
        class_predicate=_class_predicate,
    )


_LAST_TOKEN_LM_HEAD_CLS: Optional[Any] = None


def _LastTokenLMHead(inner: Any, prefetcher: Any) -> Any:
    """Construct an MLX ``nn.Module`` wrapper slicing ``x[:, -1:, :]`` when ``last_token_logits_only`` is active."""
    global _LAST_TOKEN_LM_HEAD_CLS
    if _LAST_TOKEN_LM_HEAD_CLS is None:
        import mlx.nn as nn

        class _Impl(nn.Module):
            def __init__(self, inner_mod: Any, pref: Any) -> None:
                super().__init__()
                self.inner = inner_mod
                self._prefetcher = pref

            def __call__(self, x: Any, *args: Any, **kwargs: Any) -> Any:
                if (
                    getattr(self._prefetcher, "last_token_logits_only", False)
                    and getattr(x, "ndim", 0) == 3
                    and int(x.shape[1]) > 1
                ):
                    x = x[:, -1:, :]
                return self.inner(x, *args, **kwargs)

            def __getattr__(self, key: str) -> Any:
                try:
                    return super().__getattr__(key)
                except AttributeError:
                    wrapped = dict.get(self, "inner")
                    if wrapped is None:
                        raise
                    return getattr(wrapped, key)

        _LAST_TOKEN_LM_HEAD_CLS = _Impl
    return _LAST_TOKEN_LM_HEAD_CLS(inner, prefetcher)


def _attach_last_token_lm_head(model: Any, prefetcher: ExpertPrefetcher) -> None:
    lm = getattr(model, "language_model", None)
    if lm is not None and getattr(lm, "lm_head", None) is not None:
        head = lm.lm_head
        if not hasattr(head, "_prefetcher"):
            lm.lm_head = _LastTokenLMHead(head, prefetcher)
    elif getattr(model, "lm_head", None) is not None:
        head = model.lm_head
        if not hasattr(head, "_prefetcher"):
            model.lm_head = _LastTokenLMHead(head, prefetcher)


def _wire_streaming_layers(
    model: Any,
    prefetcher: ExpertPrefetcher,
    *,
    n_experts: int,
    top_k_default: int,
    prefetch_top_k: int,
    prefetch_ahead: bool,
    router_lookahead: bool,
    drop_materialized_experts: bool,
) -> list[StreamingSwitchGLU]:
    from fermat.mlx_plugin import find_decoder_layers

    layers = find_decoder_layers(model)
    moe_entries: list[tuple[int, Any]] = []
    for idx, layer in enumerate(layers):
        block = _find_moe_block_on_layer(layer)
        if block is not None:
            moe_entries.append((idx, block))

    attached: list[StreamingSwitchGLU] = []
    n_total = len(layers)
    has_hc_layers = any(getattr(layers[idx], "mlp_hyper_connection", None) is not None for idx, _ in moe_entries)
    lookahead_k = min(8, int(n_experts))
    seen_hc_classes: set[type] = set()
    for pos, (lyr_idx, block) in enumerate(moe_entries):
        next_gate = getattr(moe_entries[pos + 1][1], "gate", None) if (pos + 1 < len(moe_entries)) else None
        sw_old = getattr(block, "switch_mlp", None)
        eff_k = int(getattr(block, "top_k", getattr(block, "num_experts_per_tok", top_k_default)))
        eff_norm = bool(getattr(block, "norm_topk_prob", True))
        sw_new = StreamingSwitchGLU(
            layer_idx=lyr_idx,
            prefetcher=prefetcher,
            top_k=eff_k,
            norm_topk_prob=eff_norm,
            shared_expert=None,
            n_layers_total=n_total,
            prefetch_top_k=max(int(prefetch_top_k), eff_k),
            num_experts=n_experts,
            prefetch_ahead=prefetch_ahead,
            next_gate=next_gate,
            router_lookahead=router_lookahead,
            gate_module=getattr(block, "gate", None),
        )
        if has_hc_layers:
            sw_new._hc_lookahead_active = True
            if pos + 1 < len(moe_entries) and next_gate is not None and lookahead_k > 0:
                cur_hc = getattr(layers[lyr_idx], "mlp_hyper_connection", None)
                nxt_hc = getattr(layers[moe_entries[pos + 1][0]], "mlp_hyper_connection", None)
                if cur_hc is not None and nxt_hc is not None:
                    hc_cls = type(cur_hc)
                    if hc_cls not in seen_hc_classes:
                        seen_hc_classes.add(hc_cls)
                        orig_hc_call = hc_cls.__call__
                        if not getattr(orig_hc_call, "_fermat_hc_lookahead_wrapped", False):
                            def _wrapped_hc_call(self_hc: Any, hyper: Any, _orig: Any = orig_hc_call) -> Any:
                                res = _orig(self_hc, hyper)
                                rec = _HC_LOOKAHEAD_HOOKS.get(id(self_hc))
                                if (
                                    rec is not None
                                    and rec[0]() is self_hc
                                    and getattr(hyper, "ndim", 0) == 3
                                    and int(hyper.shape[1]) == 1
                                ):
                                    _hc_ref, sw_tgt, nhc, ngate, k_la = rec
                                    if sw_tgt.prefetch_ahead and not sw_tgt.prefetcher.hot_only_mode:
                                        import mlx.core as mx

                                        xm_n, _ = _orig(nhc, hyper)
                                        gn = ngate(xm_n.astype(mx.float32))
                                        sw_tgt._pending_next_idx = mx.argpartition(-gn, kth=k_la - 1, axis=-1)[..., :k_la]
                                return res

                            _wrapped_hc_call._fermat_hc_lookahead_wrapped = True  # type: ignore[attr-defined]
                            hc_cls.__call__ = _wrapped_hc_call  # type: ignore[method-assign]
                    hc_id = id(cur_hc)
                    _HC_LOOKAHEAD_HOOKS[hc_id] = (
                        weakref.ref(cur_hc, lambda _ref, _k=hc_id: _HC_LOOKAHEAD_HOOKS.pop(_k, None)),
                        sw_new,
                        nxt_hc,
                        next_gate,
                        lookahead_k,
                    )
        block.switch_mlp = sw_new
        attached.append(sw_new)
        if drop_materialized_experts:
            del sw_old
    _attach_layer_cache_eval_hook(layers, prefetcher)
    return attached


def _rebind_streaming_gates(model: Any, streaming_layers: Sequence[StreamingSwitchGLU]) -> None:
    """Rebind ``gate_module``, ``next_gate``, and HC lookahead hooks after ``nn.quantize`` replaces modules."""
    from fermat.mlx_plugin import find_decoder_layers

    layers = find_decoder_layers(model)
    moe_entries: list[tuple[int, Any]] = []
    for idx, layer in enumerate(layers):
        block = _find_moe_block_on_layer(layer)
        if block is not None:
            moe_entries.append((idx, block))
    sw_by_layer = {int(sw.layer_idx): sw for sw in streaming_layers}
    for pos, (lyr_idx, block) in enumerate(moe_entries):
        sw = sw_by_layer.get(lyr_idx)
        if sw is None:
            continue
        live_gate = getattr(block, "gate", None)
        live_next_gate = getattr(moe_entries[pos + 1][1], "gate", None) if (pos + 1 < len(moe_entries)) else None
        sw.gate_module = live_gate
        sw.next_gate = live_next_gate
        if sw._hc_lookahead_active and pos + 1 < len(moe_entries) and live_next_gate is not None:
            cur_hc = getattr(layers[lyr_idx], "mlp_hyper_connection", None)
            nxt_hc = getattr(layers[moe_entries[pos + 1][0]], "mlp_hyper_connection", None)
            if cur_hc is not None and nxt_hc is not None:
                hc_id = id(cur_hc)
                existing = _HC_LOOKAHEAD_HOOKS.get(hc_id)
                k_la = int(existing[4]) if existing is not None else min(8, int(sw.num_experts))
                _HC_LOOKAHEAD_HOOKS[hc_id] = (
                    weakref.ref(cur_hc, lambda _ref, _k=hc_id: _HC_LOOKAHEAD_HOOKS.pop(_k, None)),
                    sw,
                    nxt_hc,
                    live_next_gate,
                    k_la,
                )


def _load_local_tokenizer(root: Path, cfg: Optional[Mapping[str, Any]] = None) -> Any:
    """Load a local tokenizer offline across `mlx_lm` (0.32+ `load` / `utils.load_tokenizer`) or `transformers`."""
    has_tok = any(
        (root / fname).exists()
        for fname in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "vocab.json")
    )
    if not has_tok:
        return None

    inner = cfg.get("text_config") if isinstance(cfg, Mapping) and isinstance(cfg.get("text_config"), Mapping) else cfg
    eos_ids = inner.get("eos_token_id") if isinstance(inner, Mapping) else None

    try:
        from mlx_lm import tokenizer_utils as _tu

        if hasattr(_tu, "load"):
            return _tu.load(root, eos_token_ids=eos_ids)
        if hasattr(_tu, "load_tokenizer"):
            return _tu.load_tokenizer(root, eos_token_ids=eos_ids)
    except (ImportError, AttributeError, OSError, ValueError):
        pass

    try:
        from mlx_lm.utils import load_tokenizer as _utils_load_tok

        return _utils_load_tok(root, eos_token_ids=eos_ids)
    except (ImportError, AttributeError, OSError, ValueError):
        pass

    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(str(root), local_files_only=True)
    except (ImportError, AttributeError, OSError, ValueError):
        return None


def convert_and_attach_moe_streaming(
    model_or_dir: Any,
    *,
    archive_path: Optional[str | Path] = None,
    bits: float = 2.5,
    group_size: int = 256,
    max_expert_cache_mb: float = 512.0,
    hot_pin_threshold: int = 0,
    resident_mode: Literal["packed", "metal"] = "metal",
    prefetch_workers: int = 6,
    prefetch_top_k: int = 8,
    prefetch_ahead: bool = False,
    router_lookahead: bool = True,
    kv_preset: Optional[str] = "balanced_3_16b",
    kv_bits: Optional[int] = None,
    sink_tokens: int = 4,
    attach_fused_decode: bool = True,
    nocache: bool = True,
    decode_page_cache: bool = False,
    l2_cpu_cache_mb: float = 0.0,
    admission_policy: Literal["lru", "freq"] = "freq",
    prewarm_hot: bool = True,
    verify_crc: bool = False,
    max_layers: Optional[int] = None,
    max_experts: Optional[int] = None,
    force_reconvert: bool = False,
    base_seed: int = 2026,
    drop_materialized_experts: bool = True,
) -> StreamingMoEHandle:
    """Pack routed experts into ``.fermat-moe`` and attach ``StreamingSwitchGLU`` + Fermat KIVI KV.

    Supports both:
    - A local HuggingFace/MLX safetensors directory (streams routed experts shard-by-shard without loading
      them into Metal RAM, pins backbone/attention/gates/shared experts, and normalizes ``ple.conv1d.weight``).
    - An already-instantiated MLX Sparse-MoE ``nn.Module`` (including ``OfflineMoETransformer`` and ``mlx_lm`` MoEs).
    """
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from fermat.mlx_plugin import attach_fermat_kv, find_decoder_layers

    owns_archive = False
    tmp_dir: Optional[str] = None
    if archive_path is None:
        tmp_dir = tempfile.mkdtemp(prefix="fermat_moe_")
        eff_archive = Path(tmp_dir) / "experts.fermat-moe"
        owns_archive = True
    else:
        eff_archive = Path(archive_path)
        eff_archive.parent.mkdir(parents=True, exist_ok=True)

    conv_stats: dict[str, Any] = {}
    conv1d_normalized: list[dict[str, Any]] = []
    tokenizer: Any = None
    extra_closers: list[Any] = []

    if isinstance(model_or_dir, (str, Path)):
        root = Path(model_or_dir)
        cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        spec = infer_moe_spec_from_config(cfg, name=root.name)
        eff_layers = min(spec.n_layers, int(max_layers)) if max_layers is not None else spec.n_layers
        eff_experts = min(spec.n_routed_experts, int(max_experts)) if max_experts is not None else spec.n_routed_experts

        if force_reconvert or not eff_archive.exists():
            conv_stats = convert_safetensors_moe_to_fermat_moe(
                root,
                eff_archive,
                bits=bits,
                group_size=group_size,
                max_layers=eff_layers,
                max_experts=eff_experts,
                base_seed=base_seed,
            )

        eff_cfg = copy.deepcopy(cfg)
        if max_layers is not None:
            if "text_config" in eff_cfg and isinstance(eff_cfg["text_config"], dict):
                eff_cfg["text_config"]["num_hidden_layers"] = eff_layers
            else:
                eff_cfg["num_hidden_layers"] = eff_layers

        weight_map, headers = _discover_safetensors_weight_map(root)
        use_mlx_lm = False
        model: Any = None
        try:
            model_cls, args_cls = _resolve_mlx_lm_classes(eff_cfg)
            args_dict = dict(eff_cfg)
            if "text_config" not in args_dict and getattr(args_cls, "__module__", "").endswith("qwen4_exp.config"):
                args_dict = {
                    "model_type": str(args_dict.get("model_type", "qwen4_moe")),
                    "text_config": args_dict,
                }
            model = model_cls(args_cls.from_dict(args_dict))
            use_mlx_lm = True
        except Exception:
            use_mlx_lm = False

        if use_mlx_lm and model is not None:
            extra_closers = _wire_streaming_ngram_tables(
                model,
                root,
                weight_map,
                headers,
                cfg=eff_cfg,
                nocache=nocache,
            )

        if not use_mlx_lm:
            inner_cfg = eff_cfg.get("text_config") or eff_cfg
            ple_shapes = [
                headers[weight_map[k]][1][k]["shape"]
                for k in weight_map
                if k.endswith(".conv1d.weight")
            ]
            has_ple = len(ple_shapes) > 0
            ple_ch = int(ple_shapes[0][0]) if ple_shapes else None
            ple_k = int(max(ple_shapes[0][1], ple_shapes[0][2])) if ple_shapes and len(ple_shapes[0]) == 3 else 4
            model = build_offline_moe_transformer(
                vocab_size=int(inner_cfg.get("vocab_size", 2048)),
                hidden_size=spec.hidden_size,
                moe_intermediate_size=spec.moe_intermediate_size,
                n_layers=eff_layers,
                n_experts=spec.n_routed_experts,
                top_k=spec.n_experts_per_tok,
                n_heads=int(inner_cfg.get("num_attention_heads", max(spec.n_kv_heads, spec.hidden_size // max(1, spec.head_dim)))),
                n_kv_heads=spec.n_kv_heads,
                head_dim=spec.head_dim,
                rope_theta=float(inner_cfg.get("rope_theta", 10000.0)),
                norm_topk_prob=bool(inner_cfg.get("norm_topk_prob", True)),
                has_shared_expert=bool(inner_cfg.get("shared_expert_intermediate_size")),
                shared_intermediate_size=inner_cfg.get("shared_expert_intermediate_size"),
                include_ple_conv1d=has_ple,
                ple_channels=ple_ch,
                ple_kernel_size=ple_k,
                tie_word_embeddings=bool(inner_cfg.get("tie_word_embeddings", False)),
                empty_experts=True,
                model_type=str(inner_cfg.get("model_type", "qwen4_moe")),
                seed=base_seed,
            )

        pinned, conv1d_normalized = _load_pinned_safetensors_weights(
            root,
            weight_map,
            headers,
            max_layers=max_layers,
            normalize_conv1d=not (use_mlx_lm and hasattr(model, "sanitize")),
        )
        if use_mlx_lm and hasattr(model, "sanitize"):
            pinned = model.sanitize(pinned)
            for k, v in list(pinned.items()):
                if (k.endswith(".conv1d.weight") or k.endswith(".conv.weight")) and v.ndim == 3 and v.shape[1] == 1 and v.shape[2] != 1:
                    pinned[k] = v.transpose(0, 2, 1)

        # Strip routed experts before loading & wire streaming placeholders so switch_mlp isn't materialized
        reader = FermatMoEReader(
            eff_archive,
            io_mode="pread",
            nocache=nocache,
            verify_crc=verify_crc,
            decode_page_cache=decode_page_cache,
        )
        prefetcher = ExpertPrefetcher(
            reader,
            max_expert_cache_mb=max_expert_cache_mb,
            hot_pin_threshold=hot_pin_threshold,
            resident_mode=resident_mode,
            prefetch_workers=prefetch_workers,
            l2_cpu_cache_mb=l2_cpu_cache_mb,
            admission_policy=admission_policy,
        )
        streaming_layers = _wire_streaming_layers(
            model,
            prefetcher,
            n_experts=eff_experts,
            top_k_default=spec.n_experts_per_tok,
            prefetch_top_k=prefetch_top_k,
            prefetch_ahead=prefetch_ahead,
            router_lookahead=router_lookahead,
            drop_materialized_experts=True,
        )

        if use_mlx_lm:
            _try_quantize_pinned_mlx_model(model, eff_cfg, pinned)
            model.load_weights(list(pinned.items()), strict=False)
            _rebind_streaming_gates(model, streaming_layers)
        else:
            target_keys = {k for k, _ in tree_flatten(model.parameters())}
            matched = _remap_pinned_weights_to_offline(pinned, target_keys)
            if matched:
                model.load_weights(matched, strict=False)
            _rebind_streaming_gates(model, streaming_layers)

        pinned.clear()
        model.eval()
        mx.eval(model.parameters())
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

        tokenizer = _load_local_tokenizer(root, cfg=eff_cfg)
    else:
        model = model_or_dir
        layers = find_decoder_layers(model)
        args_obj = getattr(model, "args", None)
        text_args_obj = getattr(args_obj, "text", None) or args_obj
        moe_layers_found = [(idx, _find_moe_block_on_layer(lyr)) for idx, lyr in enumerate(layers)]
        moe_layers_found = [(idx, blk) for idx, blk in moe_layers_found if blk is not None]
        if not moe_layers_found:
            raise ValueError("No Sparse-MoE blocks with `switch_mlp` found on model")
        if max_layers is not None:
            moe_layers_found = [(idx, blk) for idx, blk in moe_layers_found if idx < int(max_layers)]

        first_blk = moe_layers_found[0][1]
        first_sw = getattr(first_blk, "switch_mlp", None)
        n_experts_model = int(
            getattr(first_blk, "num_experts", None)
            or getattr(first_sw, "num_experts", None)
            or getattr(text_args_obj, "num_experts", None)
            or (getattr(getattr(first_blk, "gate", None), "weight").shape[0] if getattr(first_blk, "gate", None) is not None else 0)
        )
        eff_experts = min(n_experts_model, int(max_experts)) if max_experts is not None else n_experts_model
        eff_layers = len(layers) if max_layers is None else min(len(layers), int(max_layers))
        top_k_val = int(getattr(first_blk, "top_k", getattr(text_args_obj, "num_experts_per_tok", 2)))
        hidden_val = int(getattr(text_args_obj, "hidden_size", 0) or getattr(getattr(first_blk, "gate", None), "weight").shape[-1])
        inter_val = int(
            getattr(text_args_obj, "moe_intermediate_size", 0)
            or (first_sw.gate_proj_w.shape[1] if hasattr(first_sw, "gate_proj_w") else 0)
        )

        # Normalize any in-memory PLE conv1d tensors into MLX (C, K, 1) layout cleanly
        for idx, lyr in enumerate(layers):
            ple = getattr(lyr, "ple", None)
            c1d = getattr(ple, "conv1d", None) if ple is not None else None
            w = getattr(c1d, "weight", None) if c1d is not None else None
            if w is not None and len(getattr(w, "shape", ())) == 3:
                orig_sh = list(w.shape)
                if orig_sh[1] == 1 and orig_sh[2] != 1:
                    w_mlx = normalize_ple_conv1d_weight(np.asarray(w, dtype=np.float32), target_layout="mlx")
                    c1d.weight = mx.array(w_mlx, dtype=w.dtype)
                    conv1d_normalized.append(
                        {"key": f"layers.{idx}.ple.conv1d.weight", "orig_shape": orig_sh, "mlx_shape": list(w_mlx.shape)}
                    )

        spec = MoEArchitectureSpec(
            name=str(getattr(args_obj, "model_type", getattr(model, "model_type", type(model).__name__))),
            n_layers=eff_layers,
            n_routed_experts=n_experts_model,
            n_experts_per_tok=top_k_val,
            hidden_size=hidden_val,
            moe_intermediate_size=max(1, inter_val),
            n_attn_layers=eff_layers,
            n_kv_heads=int(getattr(text_args_obj, "num_key_value_heads", 2)),
            head_dim=int(getattr(text_args_obj, "head_dim", 128)),
        )

        if force_reconvert or not eff_archive.exists():
            eff_gs = int(group_size)
            written = 0
            total_packed = 0
            with FermatMoEWriter(eff_archive, n_layers=eff_layers, n_experts=eff_experts, align=_PAGE_ALIGN) as writer:
                for lyr_idx, blk in moe_layers_found:
                    sw = getattr(blk, "switch_mlp", None)
                    if sw is None or isinstance(sw, StreamingSwitchGLU):
                        continue
                    for eid in range(eff_experts):
                        ew = _extract_switch_expert_weights(sw, eid)
                        if not inter_val:
                            spec.moe_intermediate_size = int(ew["gate_proj"].shape[0])
                        if written == 0:
                            eff_gs = _compatible_group_size(group_size, ew["gate_proj"].shape[1], ew["gate_proj"].shape[0])
                        rec = writer.write_expert(
                            pack_expert_weights(lyr_idx, eid, ew, bits=bits, group_size=eff_gs, base_seed=base_seed)
                        )
                        written += 1
                        total_packed += rec["packed_bytes"]
                writer.finalize(metadata={"model_name": spec.name, "bits": float(bits), "group_size": int(eff_gs)})
            conv_stats = {
                "out_path": str(eff_archive),
                "archive_bytes": eff_archive.stat().st_size,
                "experts_written": written,
                "total_packed_bytes": total_packed,
            }

        reader = FermatMoEReader(
            eff_archive,
            io_mode="pread",
            nocache=nocache,
            verify_crc=verify_crc,
            decode_page_cache=decode_page_cache,
        )
        prefetcher = ExpertPrefetcher(
            reader,
            max_expert_cache_mb=max_expert_cache_mb,
            hot_pin_threshold=hot_pin_threshold,
            resident_mode=resident_mode,
            prefetch_workers=prefetch_workers,
            l2_cpu_cache_mb=l2_cpu_cache_mb,
            admission_policy=admission_policy,
        )
        streaming_layers = _wire_streaming_layers(
            model,
            prefetcher,
            n_experts=eff_experts,
            top_k_default=top_k_val,
            prefetch_top_k=prefetch_top_k,
            prefetch_ahead=prefetch_ahead,
            router_lookahead=router_lookahead,
            drop_materialized_experts=drop_materialized_experts,
        )
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

    kv_cache: Optional[list[Any]] = None
    kv_report: Optional[Any] = None
    native_cache = model.make_cache() if hasattr(model, "make_cache") else None
    if bool(native_cache) and any(type(c).__name__ == "CacheList" for c in native_cache):
        kv_cache = list(native_cache)
        kv_report = {"mode": "native_cachelist", "layers": len(kv_cache)}
    elif kv_preset is not None or kv_bits is not None:
        kv_kwargs: dict[str, Any] = {
            "sink_tokens": int(sink_tokens),
            "attach_fused_decode": bool(attach_fused_decode),
        }
        if kv_preset is not None:
            kv_kwargs["preset"] = str(kv_preset)
        else:
            kv_kwargs["bits"] = int(kv_bits)
        kv_cache, kv_report = attach_fermat_kv(model, **kv_kwargs)
    elif native_cache is not None:
        kv_cache = native_cache

    _attach_last_token_lm_head(model, prefetcher)
    pinned_bytes = _estimate_model_param_bytes(model)
    handle = StreamingMoEHandle(
        model=model,
        spec=spec,
        reader=reader,
        prefetcher=prefetcher,
        archive_path=eff_archive,
        streaming_layers=streaming_layers,
        kv_cache=kv_cache,
        kv_report=kv_report,
        tokenizer=tokenizer,
        conv1d_normalized=conv1d_normalized,
        pinned_bytes=pinned_bytes,
        conversion_stats=conv_stats,
        _owns_archive=owns_archive,
        _tmp_dir=tmp_dir,
        _extra_closers=extra_closers,
    )
    if prewarm_hot:
        if isinstance(getattr(reader, "metadata", None), Mapping) and reader.metadata.get("hot_experts_by_layer"):
            handle.prewarm_hot_experts(fill_fraction=0.80)
        elif not owns_archive and os.environ.get("FERMAT_TESTING", "").strip() != "1":
            learned_hot = _load_hot_profile(eff_archive)
            if learned_hot:
                handle.prewarm_hot_experts(learned_hot, fill_fraction=0.80, prior_weight=4)
    if resident_mode == "metal" and float(max_expert_cache_mb) <= 768.0 and hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(128 * 1024 * 1024)
    return handle


def _resolve_prompt_tokens(prompt: str | Sequence[int] | Any, tokenizer: Any) -> list[int]:
    if isinstance(prompt, str):
        if tokenizer is None or not hasattr(tokenizer, "encode"):
            raise ValueError("String prompt requires a loaded tokenizer; pass integer token IDs instead")
        toks = tokenizer.encode(prompt)
        return [int(t) for t in toks]
    arr = np.asarray(prompt, dtype=np.int64).reshape(-1)
    if arr.size == 0:
        raise ValueError("Prompt must contain at least 1 token")
    return [int(t) for t in arr.tolist()]


def _sample_next_token(logits_row: Any, *, temperature: float, top_p: float, rng: np.random.Generator) -> int:
    import mlx.core as mx

    row = logits_row.reshape(-1).astype(mx.float32)
    if float(temperature) <= 0.0:
        tok = mx.argmax(row, axis=-1)
        mx.eval(tok)
        return int(tok.item())
    scaled = np.asarray(row, dtype=np.float64) / max(float(temperature), 1e-5)
    scaled -= np.max(scaled)
    probs = np.exp(scaled)
    probs /= np.sum(probs)
    if 0.0 < float(top_p) < 1.0:
        order = np.argsort(-probs)
        cdf = np.cumsum(probs[order])
        keep = cdf <= float(top_p)
        keep[0] = True
        mask = np.zeros_like(probs, dtype=bool)
        mask[order[keep]] = True
        probs = np.where(mask, probs, 0.0)
        probs /= np.sum(probs)
    return int(rng.choice(len(probs), p=probs))


class _L2GatherPrefetcher:
    """Double-buffered F_NOCACHE layer-(L+1) pread + GPU-LUT sorted ``mx.gather_qmm`` for medium MoE prefills.

    Scoped strictly to a single ``prefill_moe_layer_major`` call with ``64 <= macro_len <= 1536`` so peak
    Metal GPU memory stays <= ~2.06 GB on 8 GB Macs while cutting 341-1024 tok agent-turn TTFT by ~25-37%.
    Automatically returns ``None`` for CRC-checked, 2.5-bit, VQ, mmap, or non-uniform-affine layers.
    """

    def __init__(self, reader: Any, n_layers: int, n_experts: int) -> None:
        self._reader = reader
        self._n_layers = int(n_layers)
        self._n_experts = int(n_experts)
        self._fd = int(getattr(reader, "_fd", -1))
        self._plans: dict[int, tuple[int, int, list[tuple[int, int, int]]]] = {}
        self._lock = threading.Lock()
        self._futs: dict[int, Future[Optional[list[dict[str, Any]]]]] = {}
        self._pool_io: Optional[ThreadPoolExecutor] = None
        self._pool_meta: Optional[ThreadPoolExecutor] = None
        if self._fd >= 0 and hasattr(reader, "plan_contiguous_spans") and getattr(reader, "_mm", None) is None:
            eids = list(range(self._n_experts))
            for li in range(self._n_layers):
                sp = reader.plan_contiguous_spans(
                    li,
                    eids,
                    max_span_bytes=1024 * 1024 * 1024,
                    max_gap_bytes=1024 * 1024 * 1024,
                )
                if sp:
                    b0 = min(int(s[0]) for s in sp)
                    b1 = max(int(s[1]) for s in sp)
                    items = [(int(off), int(ln), int(eid)) for _s0, _s1, its in sp for (off, ln, _crc, eid) in its]
                    if items and b1 > b0:
                        self._plans[li] = (b0, b1, items)
        if self._plans:
            self._pool_io = ThreadPoolExecutor(max_workers=4, thread_name_prefix="fermat_l2_io")
            self._pool_meta = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fermat_l2_meta")

    def has_layer(self, layer_idx: int) -> bool:
        return int(layer_idx) in self._plans and self._pool_meta is not None

    def _unpack_and_upload(self, items_with_raw: list[tuple[int, memoryview]]) -> Optional[list[dict[str, Any]]]:
        import mlx.core as mx

        groups: dict[tuple[int, ...], dict[str, list[Any]]] = {}
        for eid, rmv in items_with_raw:
            (n_proj,) = struct.unpack_from("<H", rmv, 0)
            pos = 2
            parsed: dict[str, tuple[Any, ...]] = {}
            for _ in range(n_proj):
                nlen, plen = struct.unpack_from("<HI", rmv, pos)
                pos += 6
                name = bytes(rmv[pos : pos + nlen]).decode("utf-8")
                pos += nlen
                pmv = rmv[pos : pos + plen]
                pos += plen
                if len(pmv) < _PACKED_BIN_STRUCT.size or bytes(pmv[:4]) != _PACKED_BIN_MAGIC:
                    return None
                (
                    _m,
                    out_d,
                    in_d,
                    bx10,
                    gs,
                    bdim,
                    seed_u32,
                    n_grp,
                    bm_len,
                    hi_len,
                    lo_len,
                ) = _PACKED_BIN_STRUCT.unpack_from(pmv, 0)
                if bx10 not in (20, 30, 40) or gs not in (32, 64, 128) or lo_len != 0 or bm_len != 0:
                    return None
                if in_d % gs != 0 or (hi_len % 4 != 0):
                    return None
                ppos = _PACKED_BIN_STRUCT.size
                scales_np = np.frombuffer(pmv[ppos : ppos + 2 * n_grp], dtype="<f2").reshape(out_d, in_d // gs)
                ppos += 2 * n_grp
                mins_np = np.frombuffer(pmv[ppos : ppos + 2 * n_grp], dtype="<f2").reshape(out_d, in_d // gs)
                ppos += 2 * n_grp
                hi_raw = np.frombuffer(pmv[ppos : ppos + hi_len], dtype=np.uint8)
                wq_u32 = hi_raw.view("<u4").reshape(out_d, -1)
                parsed[name] = (wq_u32, scales_np, mins_np, int(bx10 // 10), int(gs), int(bdim), int(seed_u32))
            if not {"gate_proj", "up_proj", "down_proj"} <= set(parsed.keys()):
                return None
            gp, up, dp = parsed["gate_proj"], parsed["up_proj"], parsed["down_proj"]
            sig = (gp[3], up[3], dp[3], gp[4], gp[5], gp[6], up[6], dp[4], dp[5], dp[6])
            g = groups.get(sig)
            if g is None:
                g = {
                    "eids": [],
                    "gp_w": [], "gp_s": [], "gp_m": [],
                    "up_w": [], "up_s": [], "up_m": [],
                    "dp_w": [], "dp_s": [], "dp_m": [],
                }
                groups[sig] = g
            g["eids"].append(int(eid))
            g["gp_w"].append(gp[0]); g["gp_s"].append(gp[1]); g["gp_m"].append(gp[2])
            g["up_w"].append(up[0]); g["up_s"].append(up[1]); g["up_m"].append(up[2])
            g["dp_w"].append(dp[0]); g["dp_s"].append(dp[1]); g["dp_m"].append(dp[2])

        out_groups: list[dict[str, Any]] = []
        for sig, g in groups.items():
            eids = np.asarray(g["eids"], dtype=np.int32)
            lut = np.full(self._n_experts, -1, dtype=np.int32)
            lut[eids] = np.arange(len(eids), dtype=np.int32)
            out_groups.append(
                {
                    "sig": sig,
                    "lut_np": lut,
                    "gp_w": mx.array(np.stack(g["gp_w"], axis=0)),
                    "gp_s": mx.array(np.stack(g["gp_s"], axis=0)),
                    "gp_m": mx.array(np.stack(g["gp_m"], axis=0)),
                    "up_w": mx.array(np.stack(g["up_w"], axis=0)),
                    "up_s": mx.array(np.stack(g["up_s"], axis=0)),
                    "up_m": mx.array(np.stack(g["up_m"], axis=0)),
                    "dp_w": mx.array(np.stack(g["dp_w"], axis=0)),
                    "dp_s": mx.array(np.stack(g["dp_s"], axis=0)),
                    "dp_m": mx.array(np.stack(g["dp_m"], axis=0)),
                }
            )
        return out_groups

    def _read_and_upload(self, li: int) -> Optional[list[dict[str, Any]]]:
        assert self._pool_io is not None
        b0, b1, items = self._plans[li]
        total_len = b1 - b0
        arr = bytearray(total_len)
        mv = memoryview(arr)
        chunk = 32 * 1024 * 1024
        futs: list[Future[int]] = []
        for rel in range(0, total_len, chunk):
            ln = min(chunk, total_len - rel)
            off = b0 + rel

            def _do_pread(r: int = rel, length: int = ln, offset: int = off, dst: memoryview = mv) -> int:
                raw = os.pread(self._fd, length, offset)
                if len(raw) != length:
                    raise IOError(f"Short L2 contiguous pread for layer {li}: expected {length}, got {len(raw)}")
                dst[r : r + length] = raw
                return length

            futs.append(self._pool_io.submit(_do_pread))
        for f in futs:
            f.result()
        raw_items = [(eid, mv[off - b0 : off - b0 + ln]) for off, ln, eid in items]
        packed = self._unpack_and_upload(raw_items)
        mv.release()
        del arr
        with self._reader._lock:
            self._reader.bytes_read += total_len
            self._reader.read_calls += len(futs)
        return packed

    def schedule(self, layer_idx: int) -> None:
        li = int(layer_idx)
        if not self.has_layer(li):
            return
        with self._lock:
            if li not in self._futs and self._pool_meta is not None:
                self._futs[li] = self._pool_meta.submit(self._read_and_upload, li)

    def forward_layer(self, layer_idx: int, x: Any, indices: Any, scores: Any, *, top_k: int) -> Optional[Any]:
        import mlx.core as mx

        li = int(layer_idx)
        if not self.has_layer(li):
            return None
        self.schedule(li)
        if li + 1 < self._n_layers:
            self.schedule(li + 1)
        with self._lock:
            fut = self._futs.get(li)
        if fut is None:
            return None
        packed_groups = fut.result()
        with self._lock:
            self._futs.pop(li, None)
        if packed_groups is None:
            return None

        orig_shape = x.shape
        hidden = int(orig_shape[-1])
        flat_x = x.reshape(-1, hidden)
        n_tok = int(flat_x.shape[0])
        work_dt = flat_x.dtype if flat_x.dtype in (mx.float16, mx.float32) else mx.float16
        xw = flat_x if flat_x.dtype == work_dt else flat_x.astype(work_dt)
        flat_idx_np = np.asarray(indices, dtype=np.int32).reshape(-1)
        flat_w_mx = scores.reshape(-1).astype(mx.float32)
        k_val = int(top_k)
        acc = mx.zeros((n_tok, hidden), dtype=mx.float32)
        rht_cache: dict[tuple[int, int, int], Any] = {}

        for g in packed_groups:
            (bg, bu, bd, gs_gu, bdim_gu, seed_g, seed_u, gs_d, bdim_d, seed_d) = g["sig"]
            # Filter strictly to active slots belonging to this bit-width group (avoids 2x wasted gather_qmm FLOPs & RAM on R-RD archives!).
            loc_np = g["lut_np"][flat_idx_np]
            active_pos = np.nonzero(loc_np >= 0)[0]
            if active_pos.size == 0:
                continue
            loc_act = loc_np[active_pos]
            order_np = np.argsort(loc_act, kind="stable")
            sel_pos = active_pos[order_np]
            loc_clamped = mx.array(loc_act[order_np].astype(np.int32, copy=False))
            tok_s = mx.array((sel_pos // k_val).astype(np.int32, copy=False))
            pos_mx = mx.array(sel_pos.astype(np.int32, copy=False))
            w_s = mx.take(flat_w_mx, pos_mx, axis=0)[:, None]

            if seed_g == seed_u:
                rk = (hidden, seed_g, bdim_gu)
                xr = rht_cache.get(rk)
                if xr is None:
                    xr = _apply_rht_mlx(xw, _get_rht_signs_mlx(hidden, seed_g), bdim_gu)
                    rht_cache[rk] = xr
                xs_g = mx.take(xr, tok_s, axis=0)[:, None, :]
                xs_u = xs_g
            else:
                xs_g = mx.take(_apply_rht_mlx(xw, _get_rht_signs_mlx(hidden, seed_g), bdim_gu), tok_s, axis=0)[:, None, :]
                xs_u = mx.take(_apply_rht_mlx(xw, _get_rht_signs_mlx(hidden, seed_u), bdim_gu), tok_s, axis=0)[:, None, :]

            go = mx.gather_qmm(
                xs_g, g["gp_w"], g["gp_s"], g["gp_m"],
                rhs_indices=loc_clamped, transpose=True, group_size=gs_gu, bits=bg, sorted_indices=True,
            )
            uo = mx.gather_qmm(
                xs_u, g["up_w"], g["up_s"], g["up_m"],
                rhs_indices=loc_clamped, transpose=True, group_size=gs_gu, bits=bu, sorted_indices=True,
            )
            act = (go * mx.sigmoid(go)) * uo
            inter = int(act.shape[-1])
            act_rot = _apply_rht_mlx(
                act.reshape(-1, inter),
                _get_rht_signs_mlx(inter, seed_d),
                bdim_d,
            )[:, None, :]
            yo = mx.gather_qmm(
                act_rot, g["dp_w"], g["dp_s"], g["dp_m"],
                rhs_indices=loc_clamped, transpose=True, group_size=gs_d, bits=bd, sorted_indices=True,
            )
            acc = acc.at[tok_s].add(yo.reshape(-1, hidden).astype(mx.float32) * w_s)

        mx.eval(acc)
        return acc.astype(x.dtype).reshape(*orig_shape[:-1], hidden)

    def close(self) -> None:
        with self._lock:
            futs = list(self._futs.values())
            self._futs.clear()
        for f in futs:
            if not f.done():
                f.cancel()
        if self._pool_meta is not None:
            self._pool_meta.shutdown(wait=True)
            self._pool_meta = None
        if self._pool_io is not None:
            self._pool_io.shutdown(wait=True)
            self._pool_io = None

    def __enter__(self) -> _L2GatherPrefetcher:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def prefill_moe_layer_major(
    model: Any,
    prompt_ids: Sequence[int],
    prompt_cache: Any,
    *,
    attn_chunk_size: int = 512,
    macro_chunk_size: int = 8192,
    prefill_cache_cap_mb: Optional[float] = None,
    cancel_event: Optional[threading.Event] = None,
    on_progress: Optional[Callable[[dict[str, Any]], None]] = None,
) -> bool:
    """Layer-major prompt prefill that streams each expert from NVMe at most once per macro block.

    Evaluates each decoder layer's attention/PLE in bounded ``attn_chunk_size`` slices (to keep attention
    scratch small on 8 GB Macs), then feeds the entire macro-block's hidden states through ``layer.mlp``
    in one layer pass so cold experts are read from disk once instead of once per attention chunk.
    """
    import mlx.core as mx

    n_tok = len(prompt_ids)
    eff_attn_chunk = max(1, int(attn_chunk_size))
    if prompt_cache is None or n_tok <= eff_attn_chunk or n_tok == 0:
        return False

    inner = getattr(model, "model", model)
    embed_owner = getattr(inner, "language_model", inner)
    layers = list(getattr(inner, "layers", []) or getattr(embed_owner, "layers", []) or [])
    if not layers or len(prompt_cache) != len(layers) or not hasattr(embed_owner, "embed_tokens"):
        return False

    is_qwen4_hc = (
        hasattr(inner, "hyper_connection_mixer")
        and hasattr(inner, "hc")
        and hasattr(inner, "embed_tokens")
        and all(
            hasattr(lyr, "attn_hyper_connection")
            and hasattr(lyr, "mlp_hyper_connection")
            and hasattr(lyr, "mlp")
            for lyr in layers
        )
    )
    is_hybrid_linear_prenorm = (
        (not is_qwen4_hc)
        and any(hasattr(lyr, "linear_attn") for lyr in layers)
        and all(
            hasattr(lyr, "input_layernorm")
            and hasattr(lyr, "post_attention_layernorm")
            and hasattr(lyr, "mlp")
            and getattr(lyr, "ple", None) is None
            and (hasattr(lyr, "linear_attn") if bool(getattr(lyr, "is_linear", False)) else hasattr(lyr, "self_attn"))
            for lyr in layers
        )
    )
    is_standard_prenorm = (not is_qwen4_hc) and (not is_hybrid_linear_prenorm) and all(
        hasattr(lyr, "input_layernorm")
        and hasattr(lyr, "self_attn")
        and hasattr(lyr, "post_attention_layernorm")
        and hasattr(lyr, "mlp")
        and getattr(lyr, "ple", None) is None
        and not hasattr(lyr, "linear_attn")
        for lyr in layers
    )
    if not is_qwen4_hc and not is_hybrid_linear_prenorm and not is_standard_prenorm:
        return False

    try:
        from mlx_lm.layers.attention import create_attention_mask
    except ImportError:
        create_attention_mask = None  # type: ignore[assignment]

    def _check_abort() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise MoEStreamingCancelled("Generation cancelled during layer-major prefill")

    eff_macro = max(eff_attn_chunk, int(macro_chunk_size))
    ids_seq = list(prompt_ids)
    n_layers = len(layers)
    macro_total = max(1, math.ceil(n_tok / eff_macro))
    total_work = max(1, n_tok * n_layers)
    t_pf0 = time.perf_counter()

    def _emit_prog(macro_idx: int, m0_cur: int, macro_len: int, lyr_idx: int, sub_frac: float) -> None:
        if on_progress is None:
            return
        done_work = float(m0_cur * n_layers) + (float(lyr_idx) + float(sub_frac)) * float(macro_len)
        done_work = min(float(total_work), max(0.0, done_work))
        eff_tok = min(n_tok, max(0, int(round(done_work / max(1, n_layers)))))
        pct = round(min(100.0, max(0.0, 100.0 * done_work / float(total_work))), 1)
        elapsed = max(0.05, time.perf_counter() - t_pf0)
        tps = round(eff_tok / elapsed, 1)
        eta_s = round(max(0.0, (n_tok - eff_tok) / tps), 1) if tps > 0.1 else None
        on_progress(
            {
                "phase": "prefill",
                "prefill_layer": int(lyr_idx + 1),
                "prefill_total_layers": int(n_layers),
                "prefill_block": int(macro_idx + 1),
                "prefill_total_blocks": int(macro_total),
                "prefill_tokens": int(n_tok),
                "prefill_total_tokens": int(n_tok),
                "prefill_processed_tokens": int(eff_tok),
                "prefill_pct": float(pct),
                "prefill_elapsed_s": round(elapsed, 2),
                "prefill_tps": float(tps),
                "prefill_eta_s": eta_s,
            }
        )

    pf_attached: Any = None
    cache_obj: Any = None
    orig_max_bytes: Optional[int] = None
    for lyr in layers:
        mlp_mod = getattr(lyr, "mlp", None)
        sw_mod = getattr(mlp_mod, "switch_mlp", None) if mlp_mod is not None else None
        pf = getattr(sw_mod, "prefetcher", None) or getattr(mlp_mod, "prefetcher", None)
        if pf is not None:
            pf_attached = pf
            cand_cache = getattr(pf, "cache", None)
            if (
                prefill_cache_cap_mb is not None
                and cand_cache is not None
                and hasattr(cand_cache, "max_bytes")
                and hasattr(cand_cache, "_lock")
                and hasattr(cand_cache, "_evict_until_fit")
            ):
                cache_obj = cand_cache
            break

    if cache_obj is not None and prefill_cache_cap_mb is not None:
        cap_bytes = int(float(prefill_cache_cap_mb) * 1024.0 * 1024.0)
        if cap_bytes > 0:
            with cache_obj._lock:
                cur_max = int(cache_obj.max_bytes)
                if cap_bytes < cur_max:
                    orig_max_bytes = cur_max
                    cache_obj.max_bytes = cap_bytes
                    cache_obj._evict_until_fit(needed=0)
            if orig_max_bytes is not None and hasattr(mx, "clear_cache"):
                mx.clear_cache()

    orig_layer_cb: Any = None
    suppress_layer_cb = bool(on_progress is not None and pf_attached is not None and hasattr(pf_attached, "on_prefill_layer"))
    if suppress_layer_cb:
        orig_layer_cb = pf_attached.on_prefill_layer
        pf_attached.on_prefill_layer = None

    try:
        if is_qwen4_hc:
            from mlx_lm.layers.recurrent import create_ssm_mask

            try:
                from mlx_lm.models.qwen4_exp.layers import _inject as _qwen4_inject
            except ImportError:
                def _qwen4_inject(hyper: Any, x: Any, inject: Any) -> Any:
                    return hyper + (x[..., None, :] * inject[..., None]).reshape(*x.shape[:-1], -1)

            hc = int(inner.hc)
            for macro_idx, m0 in enumerate(range(0, n_tok, eff_macro)):
                m1 = min(n_tok, m0 + eff_macro)
                ids_macro = mx.array([ids_seq[m0:m1]], dtype=mx.int32)
                h = mx.tile(inner.embed_tokens(ids_macro), (1, 1, hc))
                mx.eval(h)
                macro_len = int(ids_macro.shape[1])

                for lyr_idx, (lyr, c) in enumerate(zip(layers, prompt_cache)):
                    _check_abort()
                    h_chunks: list[Any] = []
                    is_lin = getattr(lyr, "layer_type", "") == "linear_attention"
                    has_ple = getattr(lyr, "ple", None) is not None
                    for s0 in range(0, macro_len, eff_attn_chunk):
                        _check_abort()
                        s1 = min(macro_len, s0 + eff_attn_chunk)
                        h_s = h[:, s0:s1, :]
                        ids_s = ids_macro[:, s0:s1]
                        conv_mask_s = create_ssm_mask(h_s, cache=c) if (is_lin or has_ple) else None
                        if is_lin:
                            mask_s = None
                        elif create_attention_mask is not None:
                            attn_c = c[0] if c is not None else None
                            mask_s = create_attention_mask(h_s, cache=attn_c)
                        else:
                            mask_s = "causal" if (s1 - s0) > 1 else None
                        if has_ple:
                            h_s = h_s + lyr.ple(h_s, ids_s, c, mask=conv_mask_s)
                        x_a, inj_a = lyr.attn_hyper_connection(h_s)
                        x_a = lyr.linear_attn(x_a, conv_mask_s, c) if is_lin else lyr.self_attn(x_a, mask_s, c)
                        h_s = _qwen4_inject(h_s, x_a, inj_a)
                        mx.eval(h_s)
                        h_chunks.append(h_s)
                    del h
                    h_post = h_chunks[0] if len(h_chunks) == 1 else mx.concatenate(h_chunks, axis=1)
                    del h_chunks
                    if hasattr(mx, "clear_cache"):
                        mx.clear_cache()
                    _emit_prog(macro_idx, m0, macro_len, lyr_idx, 0.4)
                    _check_abort()
                    x_m, inj_m = lyr.mlp_hyper_connection(h_post)
                    mx.eval(x_m, inj_m)
                    if (
                        isinstance(getattr(lyr.mlp, "switch_mlp", None), StreamingSwitchGLU)
                        and hasattr(lyr.mlp, "gate")
                        and hasattr(lyr.mlp, "shared_expert")
                        and hasattr(lyr.mlp, "shared_expert_gate")
                    ):
                        _check_abort()
                        r_logits = lyr.mlp.gate(x_m.astype(mx.float32))
                        r_k = int(lyr.mlp.top_k)
                        r_idx = mx.stop_gradient(mx.argpartition(-r_logits, r_k - 1, axis=-1)[..., :r_k])
                        r_w = mx.softmax(mx.take_along_axis(r_logits, r_idx, axis=-1), axis=-1)
                        mx.eval(r_idx, r_w)
                        del r_logits
                        mlp_out = lyr.mlp.switch_mlp(x_m, r_idx, scores=r_w)
                        mx.eval(mlp_out)
                        del r_idx, r_w
                        sh_parts: list[Any] = []
                        sh_chunk = min(macro_len, max(eff_attn_chunk, eff_attn_chunk * 2))
                        for s0 in range(0, macro_len, sh_chunk):
                            _check_abort()
                            s1 = min(macro_len, s0 + sh_chunk)
                            xs = x_m[:, s0:s1, :]
                            sh_s = mx.sigmoid(lyr.mlp.shared_expert_gate(xs)) * lyr.mlp.shared_expert(xs)
                            mx.eval(sh_s)
                            sh_parts.append(sh_s)
                        del x_m
                        sh_out = sh_parts[0] if len(sh_parts) == 1 else mx.concatenate(sh_parts, axis=1)
                        del sh_parts
                        mlp_out = mlp_out + sh_out
                        del sh_out
                        h = _qwen4_inject(h_post, mlp_out, inj_m)
                        mx.eval(h)
                        del h_post, inj_m, mlp_out
                    else:
                        _check_abort()
                        mlp_out = lyr.mlp(x_m)
                        h = _qwen4_inject(h_post, mlp_out, inj_m)
                        mx.eval(h)
                        del h_post, x_m, inj_m, mlp_out
                    if hasattr(mx, "clear_cache"):
                        mx.clear_cache()
                    _emit_prog(macro_idx, m0, macro_len, lyr_idx, 1.0)

                del h, ids_macro
                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()
            return True

        if is_hybrid_linear_prenorm:
            from mlx_lm.layers.recurrent import create_ssm_mask

            l2_pf: Optional[_L2GatherPrefetcher] = None
            l2_env = os.environ.get("FERMAT_MOE_L2_GATHER", "1").strip() != "0"
            if (
                l2_env
                and pf_attached is not None
                and _use_metal_kernels()
                and hasattr(mx, "gather_qmm")
                and not getattr(pf_attached, "unpack_on_read", False)
                and not getattr(getattr(pf_attached, "reader", None), "verify_crc", False)
                and getattr(getattr(pf_attached, "reader", None), "_mm", None) is None
            ):
                n_exp_l2 = 0
                for lyr0 in layers:
                    sw0 = getattr(getattr(lyr0, "mlp", None), "switch_mlp", None)
                    if isinstance(sw0, StreamingSwitchGLU):
                        n_exp_l2 = int(getattr(sw0, "num_experts", 0))
                        break
                if n_exp_l2 > 0:
                    l2_pf = _L2GatherPrefetcher(pf_attached.reader, n_layers, n_exp_l2)

            try:
                for macro_idx, m0 in enumerate(range(0, n_tok, eff_macro)):
                    m1 = min(n_tok, m0 + eff_macro)
                    ids_macro = mx.array([ids_seq[m0:m1]], dtype=mx.int32)
                    h = embed_owner.embed_tokens(ids_macro)
                    mx.eval(h)
                    macro_len = int(ids_macro.shape[1])
                    use_l2_macro = bool(l2_pf is not None and 64 <= macro_len <= 1536)
                    if use_l2_macro and l2_pf is not None:
                        l2_pf.schedule(0)

                    for lyr_idx, (lyr, c) in enumerate(zip(layers, prompt_cache)):
                        _check_abort()
                        h_chunks = []
                        is_lin = bool(getattr(lyr, "is_linear", hasattr(lyr, "linear_attn") and not hasattr(lyr, "self_attn")))
                        for s0 in range(0, macro_len, eff_attn_chunk):
                            _check_abort()
                            s1 = min(macro_len, s0 + eff_attn_chunk)
                            h_s = h[:, s0:s1, :]
                            norm_s = lyr.input_layernorm(h_s)
                            if is_lin:
                                mask_s = create_ssm_mask(norm_s, cache=c)
                                r_s = lyr.linear_attn(norm_s, mask_s, c)
                            else:
                                if create_attention_mask is not None:
                                    mask_s = create_attention_mask(norm_s, cache=c)
                                else:
                                    mask_s = "causal" if (s1 - s0) > 1 else None
                                r_s = lyr.self_attn(norm_s, mask_s, c)
                            h_s = h_s + r_s
                            mx.eval(h_s)
                            h_chunks.append(h_s)
                        del h
                        h_post = h_chunks[0] if len(h_chunks) == 1 else mx.concatenate(h_chunks, axis=1)
                        del h_chunks
                        if hasattr(mx, "clear_cache"):
                            mx.clear_cache()
                        _emit_prog(macro_idx, m0, macro_len, lyr_idx, 0.4)
                        _check_abort()
                        x_m = lyr.post_attention_layernorm(h_post)
                        mx.eval(x_m)
                        if (
                            isinstance(getattr(lyr.mlp, "switch_mlp", None), StreamingSwitchGLU)
                            and hasattr(lyr.mlp, "gate")
                            and hasattr(lyr.mlp, "shared_expert")
                            and hasattr(lyr.mlp, "shared_expert_gate")
                        ):
                            _check_abort()
                            gates = mx.softmax(lyr.mlp.gate(x_m), axis=-1, precise=True)
                            r_k = int(lyr.mlp.top_k)
                            r_idx = mx.stop_gradient(mx.argpartition(gates, kth=-r_k, axis=-1)[..., -r_k:])
                            r_w = mx.take_along_axis(gates, r_idx, axis=-1)
                            if bool(getattr(lyr.mlp, "norm_topk_prob", False)):
                                r_w = r_w / mx.sum(r_w, axis=-1, keepdims=True)
                            mlp_out = None
                            if use_l2_macro and l2_pf is not None and l2_pf.has_layer(lyr_idx):
                                del gates
                                mlp_out = l2_pf.forward_layer(lyr_idx, x_m, r_idx, r_w, top_k=r_k)
                            else:
                                mx.eval(r_idx, r_w)
                                del gates
                            if mlp_out is None:
                                mx.eval(r_idx, r_w)
                                mlp_out = lyr.mlp.switch_mlp(x_m, r_idx, scores=r_w)
                                mx.eval(mlp_out)
                            del r_idx, r_w
                            sh_parts = []
                            sh_chunk = min(macro_len, max(eff_attn_chunk, eff_attn_chunk * 2))
                            for s0 in range(0, macro_len, sh_chunk):
                                _check_abort()
                                s1 = min(macro_len, s0 + sh_chunk)
                                xs = x_m[:, s0:s1, :]
                                sh_s = mx.sigmoid(lyr.mlp.shared_expert_gate(xs)) * lyr.mlp.shared_expert(xs)
                                mx.eval(sh_s)
                                sh_parts.append(sh_s)
                            del x_m
                            sh_out = sh_parts[0] if len(sh_parts) == 1 else mx.concatenate(sh_parts, axis=1)
                            del sh_parts
                            mlp_out = mlp_out + sh_out
                            del sh_out
                            h = h_post + mlp_out
                            mx.eval(h)
                            del h_post, mlp_out
                        else:
                            _check_abort()
                            mlp_out = lyr.mlp(x_m)
                            h = h_post + mlp_out
                            mx.eval(h)
                            del h_post, x_m, mlp_out
                        if hasattr(mx, "clear_cache") and not use_l2_macro:
                            mx.clear_cache()
                        _emit_prog(macro_idx, m0, macro_len, lyr_idx, 1.0)

                    del h, ids_macro
                    if hasattr(mx, "clear_cache"):
                        mx.clear_cache()
                return True
            finally:
                if l2_pf is not None:
                    l2_pf.close()

        for macro_idx, m0 in enumerate(range(0, n_tok, eff_macro)):
            m1 = min(n_tok, m0 + eff_macro)
            ids_macro = mx.array([ids_seq[m0:m1]], dtype=mx.int32)
            h = embed_owner.embed_tokens(ids_macro)
            mx.eval(h)
            macro_len = int(ids_macro.shape[1])

            for lyr_idx, (lyr, c) in enumerate(zip(layers, prompt_cache)):
                _check_abort()
                h_chunks = []
                for s0 in range(0, macro_len, eff_attn_chunk):
                    _check_abort()
                    s1 = min(macro_len, s0 + eff_attn_chunk)
                    h_s = h[:, s0:s1, :]
                    if create_attention_mask is not None:
                        mask_s = create_attention_mask(h_s, cache=c)
                    else:
                        mask_s = "causal" if (s1 - s0) > 1 else None
                    h_s = h_s + lyr.self_attn(lyr.input_layernorm(h_s), mask_s, c)
                    mx.eval(h_s)
                    h_chunks.append(h_s)
                h_post = h_chunks[0] if len(h_chunks) == 1 else mx.concatenate(h_chunks, axis=1)
                del h_chunks
                _emit_prog(macro_idx, m0, macro_len, lyr_idx, 0.4)
                _check_abort()
                h = h_post + lyr.mlp(lyr.post_attention_layernorm(h_post))
                mx.eval(h)
                del h_post
                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()
                _emit_prog(macro_idx, m0, macro_len, lyr_idx, 1.0)

            del h, ids_macro
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
        return True
    finally:
        if suppress_layer_cb:
            pf_attached.on_prefill_layer = orig_layer_cb
        if cache_obj is not None and orig_max_bytes is not None:
            with cache_obj._lock:
                cache_obj.max_bytes = orig_max_bytes


def generate_moe_streaming(
    handle_or_model: StreamingMoEHandle | Any,
    prompt: str | Sequence[int] | Any,
    *,
    max_tokens: int = 32,
    temperature: float = 0.0,
    top_p: float = 1.0,
    chunk_size: int = 256,
    flush_residual: bool = True,
    kv_cache: Optional[list[Any]] = None,
    kv_preset: Optional[str] = "auto",
    sink_tokens: int = 4,
    attach_fused_decode: bool = True,
    stop_tokens: Sequence[int] = (),
    clear_cache_every: int = 16,
    seed: Optional[int] = 2026,
    return_logits: bool = False,
) -> MoEGenerateResult:
    """Run bounded-chunk prefill + decode on a ``StreamingMoEHandle`` (or plain ``nn.Module``) with Metal telemetry."""
    import mlx.core as mx

    from fermat.kv_quant import chunked_prefill_with_cache
    from fermat.mlx_plugin import attach_fermat_kv, kv_cache_nbytes

    is_handle = isinstance(handle_or_model, StreamingMoEHandle)
    model = handle_or_model.model if is_handle else handle_or_model
    tokenizer = handle_or_model.tokenizer if is_handle else None
    prompt_ids = _resolve_prompt_tokens(prompt, tokenizer)

    eff_preset = kv_preset
    if eff_preset == "auto":
        if is_handle and handle_or_model.kv_report is None and handle_or_model.kv_cache is not None:
            eff_preset = None
        elif is_handle and handle_or_model.kv_report is not None:
            eff_preset = handle_or_model.kv_report.kv_config.get("preset", "balanced_3_16b")
        else:
            eff_preset = "balanced_3_16b"

    if kv_cache is not None:
        cache = kv_cache
    elif eff_preset is not None:
        cache, _ = attach_fermat_kv(
            model,
            preset=eff_preset,
            sink_tokens=sink_tokens,
            attach_fused_decode=attach_fused_decode,
        )
    elif hasattr(model, "make_cache"):
        cache = model.make_cache()
    else:
        cache = None

    n_gen = max(0, int(max_tokens))
    stop_set = {int(t) for t in stop_tokens}
    rng = np.random.default_rng(int(seed) if seed is not None else 2026)

    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    t_start = time.perf_counter()

    prompt_arr = mx.array([prompt_ids], dtype=mx.int32)
    logits, cache = chunked_prefill_with_cache(
        model,
        prompt_arr,
        cache=cache,
        chunk_size=int(chunk_size),
    )
    if flush_residual and cache is not None:
        for entry in cache:
            if hasattr(entry, "flush_residual"):
                entry.flush_residual()
    last_logits = logits[:, -1, :]
    mx.eval(last_logits)
    prefill_end = time.perf_counter()

    generated: list[int] = []
    ttft_end = prefill_end
    decode_start = prefill_end
    if n_gen >= 1:
        tok0 = _sample_next_token(last_logits[0], temperature=temperature, top_p=top_p, rng=rng)
        ttft_end = time.perf_counter()
        decode_start = ttft_end
        generated.append(tok0)
        if tok0 not in stop_set and n_gen > 1:
            cur_id = tok0
            for step in range(1, n_gen):
                step_in = mx.array([[cur_id]], dtype=mx.int32)
                step_logits = model(step_in, cache=cache)[:, -1, :]
                last_logits = step_logits
                tok_id = _sample_next_token(step_logits[0], temperature=temperature, top_p=top_p, rng=rng)
                generated.append(tok_id)
                cur_id = tok_id
                if clear_cache_every > 0 and (step % int(clear_cache_every) == 0) and hasattr(mx, "clear_cache"):
                    mx.clear_cache()
                if tok_id in stop_set:
                    break
        decode_end = time.perf_counter()
    else:
        ttft_end = prefill_end
        decode_end = prefill_end

    if hasattr(mx, "clear_cache"):
        mx.clear_cache()

    prefill_ms = (prefill_end - t_start) * 1000.0
    ttft_ms = (ttft_end - t_start) * 1000.0
    decode_ms = max(0.0, (decode_end - decode_start) * 1000.0)
    total_ms = (decode_end - t_start) * 1000.0
    decode_steps = max(0, len(generated) - (1 if generated else 0))
    decode_tok_s = (decode_steps / max(decode_ms / 1000.0, 1e-6)) if decode_steps > 0 else 0.0
    peak_gpu_gb = float(mx.get_peak_memory()) / (1024**3) if hasattr(mx, "get_peak_memory") else 0.0
    kv_mb = float(kv_cache_nbytes(cache)["total"]) / (1024**2) if cache is not None else 0.0

    st = handle_or_model.stats() if is_handle else {}
    text_out: Optional[str] = None
    if tokenizer is not None and hasattr(tokenizer, "decode") and generated:
        try:
            text_out = str(tokenizer.decode(generated))
        except Exception:
            text_out = None

    return MoEGenerateResult(
        prompt_tokens=len(prompt_ids),
        generated_tokens=len(generated),
        token_ids=generated,
        text=text_out,
        prefill_ms=round(prefill_ms, 3),
        decode_ms=round(decode_ms, 3),
        total_ms=round(total_ms, 3),
        decode_tok_s=round(decode_tok_s, 3),
        ttft_ms=round(ttft_ms, 3),
        peak_gpu_gb=round(peak_gpu_gb, 4),
        expert_cache_mb=float(st.get("resident_mb", 0.0)),
        kv_cache_mb=round(kv_mb, 3),
        cache_hits=int(st.get("hits", 0)),
        cache_misses=int(st.get("misses", 0)),
        hit_rate=float(st.get("hit_rate", 0.0)),
        prefetch_submitted=int(st.get("prefetch_submitted", 0)),
        prefetch_hits=int(st.get("prefetch_hits", 0)),
        prefetch_wasted=int(st.get("prefetch_wasted", 0)),
        sync_loads=int(st.get("sync_loads", 0)),
        evictions=int(st.get("evictions", 0)),
        conv1d_normalized_count=len(handle_or_model.conv1d_normalized) if is_handle else 0,
        last_logits=np.asarray(last_logits[0].astype(mx.float32)) if return_logits else None,
    )


class OfflineMoETransformer:
    """Lazy factory returning a pure-MLX GQA + RoPE + SwiGLU Sparse-MoE ``nn.Module`` without importing MLX on module import."""

    def __new__(cls, **kwargs: Any) -> Any:
        return build_offline_moe_transformer(**kwargs)


__all__ = [
    "ExpertPayload",
    "ExpertPrefetcher",
    "FermatMoEReader",
    "FermatMoEWriter",
    "HotExpertLRUCache",
    "KNOWN_MOE_SPECS",
    "MetalExpertPayload",
    "MetalPackedMatrix",
    "MoEArchitectureSpec",
    "MoEGenerateResult",
    "MoEStreamingCancelled",
    "OfflineMoETransformer",
    "PackedHadamardMatrix",
    "StreamingMoEHandle",
    "StreamingNGramTable",
    "StreamingSwitchGLU",
    "build_offline_moe_transformer",
    "convert_and_attach_moe_streaming",
    "convert_safetensors_moe_to_fermat_moe",
    "dequantize_mlx_affine_packed",
    "dequantize_weight_hadamard",
    "dequantize_weight_hadamard_mlx",
    "deserialize_expert_payload",
    "estimate_moe_mac_profiles",
    "estimate_moe_streaming_budget",
    "forward_hadamard_linear_mlx",
    "forward_swiglu_mlx",
    "generate_moe_streaming",
    "infer_moe_spec_from_config",
    "inspect_moe_safetensors_dir",
    "normalize_ple_conv1d_weight",
    "pack_expert_weights",
    "prefill_moe_layer_major",
    "quantize_weight_hadamard",
    "read_safetensors_header",
    "read_safetensors_tensor",
    "reorder_archive_by_coactivation",
    "serialize_expert_payload",
]
