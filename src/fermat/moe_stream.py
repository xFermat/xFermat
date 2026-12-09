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
from concurrent.futures import Future, ThreadPoolExecutor
import copy
from dataclasses import asdict, dataclass, field
import fcntl
import gc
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
import zlib

import numpy as np

_FERMAT_MOE_MAGIC = b"FMTE"
_FERMAT_MOE_VERSION = 1
_HEADER_STRUCT = struct.Struct("<4sIIIIQQI")  # magic, ver, align, n_layers, n_experts, toc_off, toc_len, hdr_crc
_PAGE_ALIGN = 4096
_SUPPORTED_BITS = (2.5, 3.0, 4.0)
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

_METAL_SIGN_CACHE: dict[tuple[int, int], Any] = {}
_METAL_SHAPE3_CACHE: dict[tuple[int, int, int], Any] = {}
_METAL_GEMV_KERNEL_CACHE: dict[tuple[int, int, int], Any] = {}
_METAL_DEQUANT_KERNEL_CACHE: dict[tuple[int, int], Any] = {}
_METAL_ZERO_U8_CACHE: Optional[Any] = None
_METAL_ZERO_U32_CACHE: Optional[Any] = None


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
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(int(dim),))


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


def _serialize_packed_matrix(p: PackedHadamardMatrix) -> bytes:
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
        hi_bitmask = bytes(mv[pos : pos + bm_len])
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
    hi_packed = bytes(mv[pos : pos + hi_len])
    pos += hi_len
    lo_packed = bytes(mv[pos : pos + lo_len])

    return PackedHadamardMatrix(
        shape=(int(meta["shape"][0]), int(meta["shape"][1])),
        bits=float(meta["bits"]),
        group_size=int(meta["group_size"]),
        block_dim=int(meta["block_dim"]),
        seed=int(meta["seed"]),
        n_groups_total=n_grp,
        hi_bitmask=hi_bitmask,
        scales=scales,
        mins=mins,
        hi_packed=hi_packed,
        lo_packed=lo_packed,
    )


# --------------------------------------------------------------------------------------------------
# Metal GPU Packed Residency & Hadamard 2.5/3/4-bit Kernels
# --------------------------------------------------------------------------------------------------


def _use_metal_kernels() -> bool:
    import mlx.core as mx  # lazy import keeps CPU tests free of Metal allocations

    return bool(getattr(mx.metal, "is_available", lambda: False)()) and mx.default_device() == mx.gpu


def _get_rht_signs_mlx(dim: int, seed: int) -> Any:
    import mlx.core as mx

    key = (int(dim), int(seed) & 0xFFFFFFFF)
    arr = _METAL_SIGN_CACHE.get(key)
    if arr is None:
        arr = mx.array(_rademacher_signs(key[0], key[1]))
        mx.eval(arr)
        if len(_METAL_SIGN_CACHE) >= 256:
            _METAL_SIGN_CACHE.clear()
        _METAL_SIGN_CACHE[key] = arr
    return arr


def _get_metal_shape3(m_rows: int, out_dim: int, in_dim: int) -> Any:
    import mlx.core as mx

    key = (int(m_rows), int(out_dim), int(in_dim))
    arr = _METAL_SHAPE3_CACHE.get(key)
    if arr is None:
        arr = mx.array([key[0], key[1], key[2]], dtype=mx.uint32)
        mx.eval(arr)
        if len(_METAL_SHAPE3_CACHE) >= 256:
            _METAL_SHAPE3_CACHE.clear()
        _METAL_SHAPE3_CACHE[key] = arr
    return arr


def _get_zero_buffers() -> tuple[Any, Any]:
    import mlx.core as mx

    global _METAL_ZERO_U8_CACHE, _METAL_ZERO_U32_CACHE
    if _METAL_ZERO_U8_CACHE is None:
        _METAL_ZERO_U8_CACHE = mx.zeros((1,), dtype=mx.uint8)
        mx.eval(_METAL_ZERO_U8_CACHE)
    if _METAL_ZERO_U32_CACHE is None:
        _METAL_ZERO_U32_CACHE = mx.zeros((1,), dtype=mx.uint32)
        mx.eval(_METAL_ZERO_U32_CACHE)
    return _METAL_ZERO_U8_CACHE, _METAL_ZERO_U32_CACHE


def _metal_unpack_8_snippet(bits_mode: int, group_size: int) -> str:
    if bits_mode == 40:
        return f"""
            uint off = g * ({group_size}u >> 1) + (chunk_in_g << 2);
            uint b0 = (uint)hi_packed[off];
            uint b1 = (uint)hi_packed[off + 1u];
            uint b2 = (uint)hi_packed[off + 2u];
            uint b3 = (uint)hi_packed[off + 3u];
            float w0 = fma((float)(b0 & 0xFu), sc, mn);
            float w1 = fma((float)(b0 >> 4), sc, mn);
            float w2 = fma((float)(b1 & 0xFu), sc, mn);
            float w3 = fma((float)(b1 >> 4), sc, mn);
            float w4 = fma((float)(b2 & 0xFu), sc, mn);
            float w5 = fma((float)(b2 >> 4), sc, mn);
            float w6 = fma((float)(b3 & 0xFu), sc, mn);
            float w7 = fma((float)(b3 >> 4), sc, mn);
        """
    if bits_mode == 30:
        stride_3b = (3 * int(group_size)) // 8
        return f"""
            uint off = g * {stride_3b}u + chunk_in_g * 3u;
            uint word = (uint)hi_packed[off] | ((uint)hi_packed[off + 1u] << 8) | ((uint)hi_packed[off + 2u] << 16);
            float w0 = fma((float)(word & 0x7u), sc, mn);
            float w1 = fma((float)((word >> 3) & 0x7u), sc, mn);
            float w2 = fma((float)((word >> 6) & 0x7u), sc, mn);
            float w3 = fma((float)((word >> 9) & 0x7u), sc, mn);
            float w4 = fma((float)((word >> 12) & 0x7u), sc, mn);
            float w5 = fma((float)((word >> 15) & 0x7u), sc, mn);
            float w6 = fma((float)((word >> 18) & 0x7u), sc, mn);
            float w7 = fma((float)((word >> 21) & 0x7u), sc, mn);
        """
    stride_3b = (3 * int(group_size)) // 8
    stride_2b = int(group_size) // 4
    return f"""
        uint widx = g >> 5;
        uint bidx = g & 31u;
        uint mw = hi_mask_u32[widx];
        uint lo_mask = (bidx == 0u) ? 0u : (0xFFFFFFFFu >> (32u - bidx));
        uint r_hi = prefix_hi[widx] + metal::popcount(mw & lo_mask);
        float w0, w1, w2, w3, w4, w5, w6, w7;
        if (((mw >> bidx) & 1u) != 0u) {{
            uint off = r_hi * {stride_3b}u + chunk_in_g * 3u;
            uint word = (uint)hi_packed[off] | ((uint)hi_packed[off + 1u] << 8) | ((uint)hi_packed[off + 2u] << 16);
            w0 = fma((float)(word & 0x7u), sc, mn);
            w1 = fma((float)((word >> 3) & 0x7u), sc, mn);
            w2 = fma((float)((word >> 6) & 0x7u), sc, mn);
            w3 = fma((float)((word >> 9) & 0x7u), sc, mn);
            w4 = fma((float)((word >> 12) & 0x7u), sc, mn);
            w5 = fma((float)((word >> 15) & 0x7u), sc, mn);
            w6 = fma((float)((word >> 18) & 0x7u), sc, mn);
            w7 = fma((float)((word >> 21) & 0x7u), sc, mn);
        }} else {{
            uint r_lo = g - r_hi;
            uint off = r_lo * {stride_2b}u + (chunk_in_g << 1);
            uint b0 = (uint)lo_packed[off];
            uint b1 = (uint)lo_packed[off + 1u];
            w0 = fma((float)(b0 & 3u), sc, mn);
            w1 = fma((float)((b0 >> 2) & 3u), sc, mn);
            w2 = fma((float)((b0 >> 4) & 3u), sc, mn);
            w3 = fma((float)((b0 >> 6) & 3u), sc, mn);
            w4 = fma((float)(b1 & 3u), sc, mn);
            w5 = fma((float)((b1 >> 2) & 3u), sc, mn);
            w6 = fma((float)((b1 >> 4) & 3u), sc, mn);
            w7 = fma((float)((b1 >> 6) & 3u), sc, mn);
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

    @property
    def nbytes(self) -> int:
        # Mirror exact payload size (excluding shared cached sign vector)
        total = int(self.scales.nbytes) + int(self.mins.nbytes) + int(self.hi_packed.nbytes)
        if self.bits == 2.5:
            total += int(self.lo_packed.nbytes) + int(self.hi_mask_u32.nbytes) + int(self.prefix_hi.nbytes)
        return total

    @classmethod
    def from_packed(cls, p: PackedHadamardMatrix) -> MetalPackedMatrix:
        import mlx.core as mx

        z_u8, z_u32 = _get_zero_buffers()
        scales_mx = mx.array(p.scales.astype(np.float16, copy=False))
        mins_mx = mx.array(p.mins.astype(np.float16, copy=False))
        hi_np = np.frombuffer(p.hi_packed, dtype=np.uint8)
        hi_mx = mx.array(hi_np) if hi_np.size > 0 else z_u8

        if p.bits == 2.5:
            lo_np = np.frombuffer(p.lo_packed, dtype=np.uint8)
            lo_mx = mx.array(lo_np) if lo_np.size > 0 else z_u8
            is_hi = _unpack_group_bitmask(p.hi_bitmask, p.n_groups_total)
            n_words = (p.n_groups_total + 31) // 32
            padded = np.zeros(n_words * 32, dtype=np.uint8)
            padded[: p.n_groups_total] = is_hi.astype(np.uint8)
            words = np.packbits(padded.reshape(n_words, 32), axis=1, bitorder="little").view("<u4").reshape(-1)
            counts = padded.reshape(n_words, 32).sum(axis=1, dtype=np.uint32)
            prefix = np.zeros(n_words, dtype=np.uint32)
            if n_words > 1:
                prefix[1:] = np.cumsum(counts[:-1], dtype=np.uint32)
            mask_mx = mx.array(words.astype(np.uint32, copy=False))
            pref_mx = mx.array(prefix)
        else:
            lo_mx = z_u8
            mask_mx = z_u32
            pref_mx = z_u32

        signs_mx = _get_rht_signs_mlx(p.shape[1], p.seed)
        mx.eval(scales_mx, mins_mx, hi_mx, lo_mx, mask_mx, pref_mx)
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

    if _use_metal_kernels() and 1 <= m_rows <= 8:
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


def forward_swiglu_mlx(x: Any, payload: ExpertPayload | MetalExpertPayload) -> Any:
    """Execute ``down(silu(gate(x)) * up(x))`` directly on Metal GPU from compact 2.5-3-bit buffers."""
    import mlx.core as mx
    import mlx.nn as nn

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

    if gate_m.seed == up_m.seed and gate_m.block_dim == up_m.block_dim:
        x_rot = _apply_rht_mlx(x_flat, gate_m.signs, gate_m.block_dim)
        gate_out = forward_hadamard_linear_mlx(x_rot, gate_m, x_is_rotated=True)
        up_out = forward_hadamard_linear_mlx(x_rot, up_m, x_is_rotated=True)
    else:
        gate_out = forward_hadamard_linear_mlx(x_flat, gate_m, x_is_rotated=False)
        up_out = forward_hadamard_linear_mlx(x_flat, up_m, x_is_rotated=False)

    if _use_metal_kernels() and down_m.block_dim in (32, 64, 128, 256, 512) and int(gate_out.shape[-1]) % down_m.block_dim == 0:
        from fermat.structured import fused_swiglu_rht

        act_rot = fused_swiglu_rht(gate_out, up_out, seed=down_m.signs, block_size=down_m.block_dim)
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

    def to_metal_packed(self) -> MetalExpertPayload:
        """Materialize compact 2.5-3-bit Metal GPU buffers (without FP16 weight expansion)."""
        if self.metal_packed is not None:
            return self.metal_packed
        return MetalExpertPayload(
            layer_idx=self.layer_idx,
            expert_idx=self.expert_idx,
            projections={name: MetalPackedMatrix.from_packed(mat) for name, mat in self.projections.items()},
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
        proj_seed = base_seed ^ (int(layer_idx) * 10007) ^ (int(expert_idx) * 313) ^ (proj_idx * 17)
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

    def write_expert(self, payload: ExpertPayload) -> dict[str, int]:
        if self._closed:
            raise RuntimeError("FermatMoEWriter is already closed")
        blob = serialize_expert_payload(payload)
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

        key = f"{payload.layer_idx}:{payload.expert_idx}"
        rec = {
            "layer": int(payload.layer_idx),
            "expert": int(payload.expert_idx),
            "offset": int(offset),
            "length": int(length),
            "crc32": int(crc),
            "packed_bytes": int(sum(p.nbytes for p in payload.projections.values())),
        }
        self._records[key] = rec
        return rec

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
    ) -> None:
        if io_mode not in ("pread", "mmap"):
            raise ValueError(f"Unsupported io_mode={io_mode!r}; expected 'pread' or 'mmap'")
        self.path = Path(path)
        self.io_mode = io_mode
        self.verify_crc = bool(verify_crc)
        self._fd = os.open(str(self.path), os.O_RDONLY)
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

    def read_expert(self, layer_idx: int, expert_idx: int, *, unpack: bool = False) -> ExpertPayload:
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
            raw = os.pread(self._fd, length, offset)
            if len(raw) != length:
                raise IOError(f"Short pread for expert {key}: expected {length}, got {len(raw)}")

        if self.verify_crc:
            got_crc = zlib.crc32(raw) & 0xFFFFFFFF
            if got_crc != int(rec["crc32"]):
                raise ValueError(f"CRC mismatch for expert {key} in {self.path}")

        with self._lock:
            self.bytes_read += length
            self.read_calls += 1
        return deserialize_expert_payload(key[0], key[1], raw, unpack=unpack)

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> FermatMoEReader:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


@dataclass
class _HotEntry:
    payload: ExpertPayload
    nbytes: int
    hits: int = 1
    pinned: bool = False


class HotExpertLRUCache:
    """Thread-safe byte-bounded LRU expert residency pool (CPU packed or compact Metal GPU pool)."""

    def __init__(
        self,
        *,
        max_expert_cache_mb: float = 640.0,
        hot_pin_threshold: int = 0,
        resident_mode: Literal["packed", "metal"] = "packed",
        on_evict: Optional[Callable[[tuple[int, int], ExpertPayload], None]] = None,
    ) -> None:
        if float(max_expert_cache_mb) <= 0.0:
            raise ValueError(f"max_expert_cache_mb must be > 0, got {max_expert_cache_mb}")
        if resident_mode not in ("packed", "metal"):
            raise ValueError(f"Unsupported resident_mode={resident_mode!r}; expected 'packed' or 'metal'")
        self.max_bytes = int(round(float(max_expert_cache_mb) * (1024**2)))
        self.hot_pin_threshold = int(hot_pin_threshold)
        self.resident_mode = resident_mode
        self._on_evict = on_evict
        self._lock = threading.RLock()
        self._entries: OrderedDict[tuple[int, int], _HotEntry] = OrderedDict()
        self._router_freq: dict[tuple[int, int], int] = {}
        self._resident_bytes = 0
        self._peak_resident_bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def _prepare_payload(self, payload: ExpertPayload) -> ExpertPayload:
        if self.resident_mode == "metal" and payload.metal_packed is None:
            return ExpertPayload(
                layer_idx=payload.layer_idx,
                expert_idx=payload.expert_idx,
                projections=payload.projections,
                unpacked=None,
                metal_packed=payload.to_metal_packed(),
            )
        return payload

    def get(self, layer_idx: int, expert_idx: int) -> Optional[ExpertPayload]:
        key = (int(layer_idx), int(expert_idx))
        with self._lock:
            self._router_freq[key] = self._router_freq.get(key, 0) + 1
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None
            entry.hits += 1
            if self.hot_pin_threshold > 0 and self._router_freq[key] >= self.hot_pin_threshold:
                entry.pinned = True
            self._entries.move_to_end(key, last=True)
            self._hits += 1
            return entry.payload

    def record_miss(self, layer_idx: int, expert_idx: int) -> None:
        key = (int(layer_idx), int(expert_idx))
        with self._lock:
            self._router_freq[key] = self._router_freq.get(key, 0) + 1
            self._misses += 1

    def top_hot_experts(self, layer_idx: int, k: int = 8) -> list[int]:
        """Return up to ``k`` most frequently routed expert IDs observed for ``layer_idx``."""
        lyr = int(layer_idx)
        with self._lock:
            cands = [(freq, eid) for (l_i, eid), freq in self._router_freq.items() if l_i == lyr]
        cands.sort(reverse=True)
        return [eid for _, eid in cands[: max(0, int(k))]]

    def put(self, payload: ExpertPayload, *, pinned: bool = False) -> ExpertPayload:
        prepared = self._prepare_payload(payload)
        key = (int(prepared.layer_idx), int(prepared.expert_idx))
        nbytes = max(1, int(prepared.nbytes))
        with self._lock:
            if key in self._entries:
                old = self._entries.pop(key)
                self._resident_bytes -= old.nbytes
                pinned = pinned or old.pinned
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
                if self._on_evict is not None:
                    self._on_evict(victim_key, victim.payload)
                if self._resident_bytes + needed <= self.max_bytes:
                    return

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._resident_bytes = 0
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
        prefetch_workers: int = 2,
        unpack_on_read: bool = False,
    ) -> None:
        self.reader = reader
        self.cache = HotExpertLRUCache(
            max_expert_cache_mb=max_expert_cache_mb,
            hot_pin_threshold=hot_pin_threshold,
            resident_mode=resident_mode,
        )
        self.unpack_on_read = bool(unpack_on_read)
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(prefetch_workers)), thread_name_prefix="fermat-moe-io")
        self._lock = threading.Lock()
        self._inflight: dict[tuple[int, int], Future[ExpertPayload]] = {}
        self._prefetch_submitted = 0
        self._prefetch_hits = 0
        self._prefetch_wasted = 0
        self._sync_loads = 0
        self._load_s_total = 0.0
        self._closed = False

    def _load_one(self, layer_idx: int, expert_idx: int) -> ExpertPayload:
        t0 = time.perf_counter()
        payload = self.reader.read_expert(layer_idx, expert_idx, unpack=self.unpack_on_read)
        dt = time.perf_counter() - t0
        with self._lock:
            self._load_s_total += dt
        return payload

    def flush_stale_prefetches(self, current_layer_idx: int) -> int:
        """Discard unused speculative futures from earlier layers so ``_inflight`` stays bounded."""
        discarded = 0
        with self._lock:
            stale = [k for k in self._inflight if k[0] < int(current_layer_idx)]
            for k in stale:
                fut = self._inflight.pop(k)
                fut.cancel()
                self._prefetch_wasted += 1
                discarded += 1
        return discarded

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

    def get_or_load_experts(self, layer_idx: int, expert_ids: Sequence[int]) -> dict[int, ExpertPayload]:
        """Return all requested experts for ``layer_idx``, consuming prefetch futures & filling cache."""
        out: dict[int, ExpertPayload] = {}
        pending_futs: dict[int, Future[ExpertPayload]] = {}
        claimed_keys: list[tuple[int, int]] = []

        for raw_eid in expert_ids:
            eid = int(raw_eid)
            if eid in out or eid in pending_futs:
                continue
            cached = self.cache.get(layer_idx, eid)
            if cached is not None:
                out[eid] = cached
                continue

            key = (int(layer_idx), eid)
            with self._lock:
                fut = self._inflight.get(key)
                if fut is not None:
                    self._prefetch_hits += 1
                else:
                    fut = self._pool.submit(self._load_one, key[0], key[1])
                    self._inflight[key] = fut
                    self._sync_loads += 1
            pending_futs[eid] = fut
            claimed_keys.append(key)

        for eid, fut in pending_futs.items():
            payload = fut.result()
            out[eid] = self.cache.put_if_absent(payload)
        with self._lock:
            for key in claimed_keys:
                self._inflight.pop(key, None)
        return out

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

    def _next_layer_candidates(self, flat_x: Any, next_lyr: int, override: Optional[Sequence[int]]) -> list[int]:
        if override is not None:
            return [int(e) for e in override]
        hot = self.prefetcher.cache.top_hot_experts(next_lyr, self.prefetch_top_k)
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

    def __call__(
        self,
        x: Any,
        indices: Any,
        scores: Optional[Any] = None,
        *,
        next_layer_candidates: Optional[Sequence[int]] = None,
    ) -> Any:
        """Compute Metal-streamed top-k MoE SwiGLU output (weighted if `scores` given, else `(..., k, D)`)."""
        import mlx.core as mx

        orig_shape = x.shape
        hidden = int(orig_shape[-1])
        flat_x = x.reshape(-1, hidden)
        flat_idx = np.asarray(indices, dtype=np.int64).reshape(-1, self.top_k)
        n_tok = int(flat_x.shape[0])

        self.prefetcher.flush_stale_prefetches(self.layer_idx)
        next_lyr = self.layer_idx + 1
        if self.prefetch_ahead and next_lyr < self.n_layers_total:
            cands = self._next_layer_candidates(flat_x, next_lyr, next_layer_candidates)
            if cands:
                self.prefetcher.prefetch_layer(next_lyr, cands)

        unique_eids = sorted({int(e) for e in flat_idx.reshape(-1)})
        expert_map = self.prefetcher.get_or_load_experts(self.layer_idx, unique_eids)

        if n_tok == 1:
            eids_1d = [int(e) for e in flat_idx[0]]
            ys_1d = mx.stack([forward_swiglu_mlx(flat_x, expert_map[eid])[0] for eid in eids_1d], axis=0)
            if scores is None:
                return ys_1d.astype(x.dtype).reshape(*orig_shape[:-1], self.top_k, hidden)
            flat_scores = scores.reshape(-1, self.top_k).astype(mx.float32)
            if self.norm_topk_prob:
                flat_scores = flat_scores / mx.maximum(
                    mx.sum(flat_scores, axis=-1, keepdims=True), mx.array(1e-9, dtype=mx.float32)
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

        if scores is not None:
            flat_scores = scores.reshape(-1, self.top_k).astype(mx.float32)
            if self.norm_topk_prob:
                flat_scores = flat_scores / mx.maximum(
                    mx.sum(flat_scores, axis=-1, keepdims=True), mx.array(1e-9, dtype=mx.float32)
                )
            acc = mx.zeros((n_tok, hidden), dtype=mx.float32)
            for eid, pairs in eid_to_rows.items():
                payload = expert_map[eid]
                tok_arr = mx.array([p[0] for p in pairs], dtype=mx.int32)
                slot_arr = mx.array([p[1] for p in pairs], dtype=mx.int32)
                y_sub = forward_swiglu_mlx(flat_x[tok_arr], payload).astype(mx.float32)
                w_sub = flat_scores[tok_arr, slot_arr][:, None]
                acc = acc.at[tok_arr].add(y_sub * w_sub)
            if self.shared_expert is not None:
                acc = acc + self.shared_expert(flat_x).astype(mx.float32)
            out = acc.reshape(orig_shape)
            return out.astype(x.dtype) if out.dtype != x.dtype else out

        out_k = mx.zeros((n_tok, self.top_k, hidden), dtype=x.dtype)
        for eid, pairs in eid_to_rows.items():
            payload = expert_map[eid]
            tok_arr = mx.array([p[0] for p in pairs], dtype=mx.int32)
            slot_arr = mx.array([p[1] for p in pairs], dtype=mx.int32)
            y_sub = forward_swiglu_mlx(flat_x[tok_arr], payload).astype(x.dtype)
            out_k = out_k.at[tok_arr, slot_arr].add(y_sub)
        return out_k.reshape(*orig_shape[:-1], self.top_k, hidden)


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
    pending_batch: list[tuple[int, int, dict[str, np.ndarray]]] = []

    def _flush_pending(writer: FermatMoEWriter, *, force: bool = False) -> None:
        nonlocal written, total_packed_bytes
        if not pending_batch or (not force and len(pending_batch) < batch_limit):
            return
        items = list(pending_batch)
        pending_batch.clear()
        if pool is None or len(items) == 1:
            packed_list = [
                pack_expert_weights(lyr_i, eid_i, ew_i, bits=bits, group_size=group_size, base_seed=base_seed)
                for lyr_i, eid_i, ew_i in items
            ]
        else:
            futs = [
                pool.submit(
                    pack_expert_weights,
                    lyr_i,
                    eid_i,
                    ew_i,
                    bits=bits,
                    group_size=group_size,
                    base_seed=base_seed,
                )
                for lyr_i, eid_i, ew_i in items
            ]
            packed_list = [f.result() for f in futs]
        for packed in packed_list:
            rec = writer.write_expert(packed)
            written += 1
            total_packed_bytes += rec["packed_bytes"]

    try:
        with FermatMoEWriter(out_path, n_layers=n_layers, n_experts=n_experts, align=_PAGE_ALIGN) as writer:
            for lyr in range(n_layers):
                prefix = _find_layer_prefix(weight_map, lyr)
                if prefix is None:
                    continue
                sw_gate_w = f"{prefix}.switch_mlp.gate_proj.weight"
                hf_gu_w = f"{prefix}.experts.gate_up_proj"

                if sw_gate_w in weight_map:
                    is_quant = f"{prefix}.switch_mlp.gate_proj.scales" in weight_map
                    for eid in range(n_experts):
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
                        pending_batch.append((lyr, eid, e_weights))
                        _flush_pending(writer)
                elif hf_gu_w in weight_map:
                    dn_k = f"{prefix}.experts.down_proj"
                    for eid in range(n_experts):
                        gu = _read_slice(hf_gu_w, eid)[0]
                        mid = gu.shape[-2] // 2
                        dn = _read_slice(dn_k, eid)[0]
                        pending_batch.append((lyr, eid, {"gate_proj": gu[:mid, :], "up_proj": gu[mid:, :], "down_proj": dn}))
                        _flush_pending(writer)
                else:
                    alias_map = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}
                    for eid in range(n_experts):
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
                            pending_batch.append((lyr, eid, e_weights))
                            _flush_pending(writer)

            _flush_pending(writer, force=True)
            writer.finalize(
                metadata={
                    "model_name": spec.name,
                    "bits": float(bits),
                    "group_size": int(group_size),
                    "conv1d_normalized": conv1d_normalized,
                }
            )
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

    def clear_hot_cache(self) -> None:
        self.prefetcher.cache.clear()

    def close(self) -> None:
        self.prefetcher.close()
        self.reader.close()
        if self._owns_archive and self._tmp_dir:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
            self._tmp_dir = None

    def __enter__(self) -> StreamingMoEHandle:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _is_routed_expert_key(key: str) -> bool:
    return any(marker in key for marker in _ROUTED_EXPERT_MARKERS)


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
        if _is_routed_expert_key(key):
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
        )
        block.switch_mlp = sw_new
        attached.append(sw_new)
        if drop_materialized_experts:
            del sw_old
    return attached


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
    max_expert_cache_mb: float = 640.0,
    hot_pin_threshold: int = 4,
    resident_mode: Literal["packed", "metal"] = "metal",
    prefetch_workers: int = 2,
    prefetch_top_k: int = 8,
    prefetch_ahead: bool = True,
    router_lookahead: bool = True,
    kv_preset: Optional[str] = "balanced_3_16b",
    kv_bits: Optional[int] = None,
    sink_tokens: int = 4,
    attach_fused_decode: bool = True,
    nocache: bool = True,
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
            from mlx_lm.utils import _get_classes

            model_cls, args_cls = _get_classes(eff_cfg)
            model = model_cls(args_cls.from_dict(eff_cfg))
            use_mlx_lm = True
        except Exception:
            use_mlx_lm = False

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
        reader = FermatMoEReader(eff_archive, io_mode="pread", nocache=nocache)
        prefetcher = ExpertPrefetcher(
            reader,
            max_expert_cache_mb=max_expert_cache_mb,
            hot_pin_threshold=hot_pin_threshold,
            resident_mode=resident_mode,
            prefetch_workers=prefetch_workers,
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
        else:
            target_keys = {k for k, _ in tree_flatten(model.parameters())}
            matched = _remap_pinned_weights_to_offline(pinned, target_keys)
            if matched:
                model.load_weights(matched, strict=False)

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
        moe_layers_found = [(idx, _find_moe_block_on_layer(lyr)) for idx, lyr in enumerate(layers)]
        moe_layers_found = [(idx, blk) for idx, blk in moe_layers_found if blk is not None]
        if not moe_layers_found:
            raise ValueError("No Sparse-MoE blocks with `switch_mlp` found on model")
        if max_layers is not None:
            moe_layers_found = [(idx, blk) for idx, blk in moe_layers_found if idx < int(max_layers)]

        first_blk = moe_layers_found[0][1]
        n_experts_model = int(
            getattr(first_blk, "num_experts", None)
            or getattr(getattr(first_blk, "switch_mlp", None), "num_experts", None)
            or getattr(args_obj, "num_experts", 0)
        )
        eff_experts = min(n_experts_model, int(max_experts)) if max_experts is not None else n_experts_model
        eff_layers = len(layers) if max_layers is None else min(len(layers), int(max_layers))
        top_k_val = int(getattr(first_blk, "top_k", getattr(args_obj, "num_experts_per_tok", 2)))
        hidden_val = int(getattr(args_obj, "hidden_size", 0) or getattr(getattr(first_blk, "gate", None), "weight").shape[-1])
        first_sw = getattr(first_blk, "switch_mlp", None)
        inter_val = int(
            getattr(args_obj, "moe_intermediate_size", 0)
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
            n_kv_heads=int(getattr(args_obj, "num_key_value_heads", 2)),
            head_dim=int(getattr(args_obj, "head_dim", 128)),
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

        reader = FermatMoEReader(eff_archive, io_mode="pread", nocache=nocache)
        prefetcher = ExpertPrefetcher(
            reader,
            max_expert_cache_mb=max_expert_cache_mb,
            hot_pin_threshold=hot_pin_threshold,
            resident_mode=resident_mode,
            prefetch_workers=prefetch_workers,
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
    if kv_preset is not None or kv_bits is not None:
        kv_kwargs: dict[str, Any] = {
            "sink_tokens": int(sink_tokens),
            "attach_fused_decode": bool(attach_fused_decode),
        }
        if kv_preset is not None:
            kv_kwargs["preset"] = str(kv_preset)
        else:
            kv_kwargs["bits"] = int(kv_bits)
        kv_cache, kv_report = attach_fermat_kv(model, **kv_kwargs)
    elif hasattr(model, "make_cache"):
        kv_cache = model.make_cache()

    pinned_bytes = _estimate_model_param_bytes(model)
    return StreamingMoEHandle(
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
    )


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
    "OfflineMoETransformer",
    "PackedHadamardMatrix",
    "StreamingMoEHandle",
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
    "quantize_weight_hadamard",
    "read_safetensors_header",
    "read_safetensors_tensor",
    "serialize_expert_payload",
]
