"""FermatModel: Unified Pure-Math GPU Neural & Scientific Architecture (v0.3).

Combines all five pure-math GPU pillars into one end-to-end trainable and
QuaRot/SpinQuant-style / QuIP# / GPTQ / Ozaki-quantizable MLX Metal architecture:
1. Spatial / Patch Stem (Pillar 4): Winograd F(2x2, 3x3) polynomial-CRT convolution.
2. Sequence Mixing (Pillar 5 + Pillar 4 + Pillar 3): Hybrid 3:1 Mamba-2 Structured
   State Space Duality (custom Metal O(L) SSD forward & reverse-scan VJP) + hardware
   simdgroup_float8x8 / mixed-precision simdgroup_half8x8 FlashAttention (O(L) HBM),
   both backed by O(D sqrt(D)) Monarch projections.
3. QuaRot/SpinQuant-style Shared-Rotation & GPTQ Hessian Low-Bit Inference (Pillar 3): Shares one
   custom Metal Fast Walsh-Hadamard transform across parallel Q/K/V and Gate/Up
   projections with two_sided=False, plus Hessian Cholesky compensation.
4. Exact & Sub-Cubic Readout (Pillar 1 + Pillar 2): All-GPU 120-bit Ozaki Scheme II CRT
   FP64 readout (forward_exact_fp64) and Winograd-Strassen readout (forward_bilinear).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Optional, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from fermat.kv_quant import QuantizedKVCache

from fermat.bilinear import winograd_strassen_matmul
from fermat.io_algebra import WinogradConv2d, flash_tiled_attention
from fermat.rns_ozaki import CRTModularGEMM
from fermat.ssd_mamba import SSDLayer
from fermat.structured import HadamardQuantLinear, MonarchLinear, next_pow2

__all__ = [
    "FermatAttention",
    "FermatBlock",
    "FermatConfig",
    "FermatFFN",
    "FermatModel",
    "PreallocatedKVCache",
]


@dataclass
class FermatConfig:
    """Configuration for the unified FermatModel."""

    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 512
    out_dim: int = 64
    vocab_size: Optional[int] = None
    in_channels: int = 4
    causal: bool = True
    projection_type: Literal["monarch", "dense"] = "monarch"
    mixer_type: Literal["hybrid_ssd_flash", "flash", "ssd"] = "hybrid_ssd_flash"
    ssd_state_dim: int = 16
    ssd_chunk_size: int = 64
    quant_bits: int = 4
    quant_group_size: int = 64
    ssd_d_conv: int = 0
    attn_backend: Literal["metal", "sdpa", "auto"] = "auto"
    use_rope: bool = False


class PreallocatedKVCache:
    """Preallocated O(1)-step KV cache avoiding O(L) concatenation per decode token."""

    def __init__(self, step: int = 256) -> None:
        if step <= 0:
            raise ValueError("step must be a positive integer")
        self.step = int(step)
        self.keys: Optional[mx.array] = None
        self.values: Optional[mx.array] = None
        self.offset: int = 0

    @property
    def keys_view(self) -> Optional[mx.array]:
        """Active key prefix ``(B, H_kv, offset, D)``, or ``None`` if empty."""
        return None if self.keys is None else self.keys[..., : self.offset, :]

    @property
    def values_view(self) -> Optional[mx.array]:
        """Active value prefix ``(B, H_kv, offset, D)``, or ``None`` if empty."""
        return None if self.values is None else self.values[..., : self.offset, :]

    @property
    def nbytes_allocated(self) -> int:
        """Total bytes allocated across capacity buffers."""
        if self.keys is None or self.values is None:
            return 0
        return int(self.keys.nbytes + self.values.nbytes)

    @property
    def nbytes_used(self) -> int:
        """Bytes currently holding active ``offset`` tokens."""
        if self.keys is None or self.values is None or self.offset == 0:
            return 0
        B, H_kv, _, D = self.keys.shape
        return int(B * H_kv * self.offset * D * (self.keys.dtype.size + self.values.dtype.size))

    def is_trimmable(self) -> bool:
        """Return ``True`` because trailing tokens can be trimmed in O(1)."""
        return True

    def trim(self, n: int) -> int:
        """Roll back ``n`` trailing cached tokens in O(1) without reallocation."""
        n_req = int(n)
        if n_req < 0:
            raise ValueError(f"trim count must be non-negative, got {n}")
        n_trim = min(self.offset, n_req)
        self.offset -= n_trim
        return n_trim

    def rewind(self, n: int) -> int:
        """Alias for :meth:`trim`."""
        return self.trim(n)

    def truncate(self, n: int) -> int:
        """Alias for :meth:`trim`."""
        return self.trim(n)

    def update_and_fetch(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
        """Append ``(k, v)`` via in-place slice assignment, growing capacity in multiples of ``step``."""
        prev = self.offset
        num_new = k.shape[2]
        new_offset = prev + num_new
        if self.keys is None or self.values is None or new_offset > self.keys.shape[2]:
            B, H_kv, _, D = k.shape
            new_cap = ((new_offset + self.step - 1) // self.step) * self.step
            if self.keys is None or self.values is None:
                self.keys = mx.zeros((B, H_kv, new_cap, D), dtype=k.dtype)
                self.values = mx.zeros((B, H_kv, new_cap, D), dtype=v.dtype)
            else:
                pad_cap = new_cap - self.keys.shape[2]
                self.keys = mx.concatenate([self.keys, mx.zeros((B, H_kv, pad_cap, D), dtype=k.dtype)], axis=2)
                self.values = mx.concatenate([self.values, mx.zeros((B, H_kv, pad_cap, D), dtype=v.dtype)], axis=2)
        self.offset = new_offset
        self.keys[..., prev : self.offset, :] = k
        self.values[..., prev : self.offset, :] = v
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]


def _extract_cache_arrays(cache: list[Any]) -> list[mx.array]:
    """Collect underlying MLX arrays from hybrid SSD states, KV tuples, and PreallocatedKVCache."""
    from mlx.utils import tree_flatten

    arrays: list[mx.array] = []
    for item in cache:
        if isinstance(item, QuantizedKVCache):
            arrays.extend(item.arrays())
        elif isinstance(item, PreallocatedKVCache):
            if item.keys is not None:
                arrays.append(item.keys)
            if item.values is not None:
                arrays.append(item.values)
        elif item is not None:
            arrays.extend(v for _, v in tree_flatten(item) if isinstance(v, mx.array))
    return arrays


def _make_proj(in_f: int, out_f: int, proj_type: str, bias: bool = False) -> nn.Module:
    if proj_type == "monarch":
        return MonarchLinear(in_f, out_f, bias=bias)
    if proj_type == "dense":
        return nn.Linear(in_f, out_f, bias=bias)
    raise ValueError(f"Unknown projection_type: {proj_type}")


def _to_hadamard_quant(
    layer: nn.Module,
    bits: int,
    group_size: int,
    seed: int,
    two_sided: bool = False,
    pre_rotated_input: bool = False,
    sign_in: Optional[mx.array] = None,
) -> HadamardQuantLinear:
    if isinstance(layer, HadamardQuantLinear):
        return layer
    if isinstance(layer, MonarchLinear):
        w = layer.to_dense_matrix().T
        b = layer.bias
    elif isinstance(layer, nn.Linear):
        w = layer.weight
        b = getattr(layer, "bias", None)
    else:
        raise TypeError(f"Cannot Hadamard-quantize layer of type {type(layer)}")
    return HadamardQuantLinear.from_linear(
        w,
        bias=b,
        bits=bits,
        group_size=group_size,
        seed=seed,
        two_sided=two_sided,
        pre_rotated_input=pre_rotated_input,
        sign_in=sign_in,
    )


class FermatAttention(nn.Module):
    """Multi-head attention pairing Monarch/QuaRot projections with FlashAttention / SDPA."""

    def __init__(
        self,
        cfg: FermatConfig,
        backend: Optional[Literal["metal", "sdpa", "auto"]] = None,
    ) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.causal = cfg.causal
        self.backend: Literal["metal", "sdpa", "auto"] = (
            cfg.attn_backend if backend is None else backend
        )
        self.use_rope: bool = bool(getattr(cfg, "use_rope", False))
        self.rope: Optional[nn.RoPE] = nn.RoPE(self.head_dim) if self.use_rope else None

        self.q_proj = _make_proj(cfg.d_model, cfg.d_model, cfg.projection_type, bias=False)
        self.k_proj = _make_proj(cfg.d_model, cfg.d_model, cfg.projection_type, bias=False)
        self.v_proj = _make_proj(cfg.d_model, cfg.d_model, cfg.projection_type, bias=False)
        self.o_proj = _make_proj(cfg.d_model, cfg.d_model, cfg.projection_type, bias=False)

    def quantize_hadamard(self, bits: int = 4, group_size: int = 64, seed: int = 0) -> None:
        # Shared input rotation: ONE Metal FWHT feeds Q, K, and V simultaneously
        rng = np.random.default_rng(seed)
        shared_sign = mx.array(rng.choice([-1.0, 1.0], size=(next_pow2(self.d_model),)).astype(np.float32))
        self.q_proj = _to_hadamard_quant(
            self.q_proj, bits, group_size, seed + 1, two_sided=False, pre_rotated_input=True, sign_in=shared_sign
        )
        self.k_proj = _to_hadamard_quant(
            self.k_proj, bits, group_size, seed + 2, two_sided=False, pre_rotated_input=True, sign_in=shared_sign
        )
        self.v_proj = _to_hadamard_quant(
            self.v_proj, bits, group_size, seed + 3, two_sided=False, pre_rotated_input=True, sign_in=shared_sign
        )
        self.o_proj = _to_hadamard_quant(
            self.o_proj, bits, group_size, seed + 4, two_sided=False, pre_rotated_input=False
        )

    def _project_qkv(self, x: mx.array, offset: int = 0) -> tuple[mx.array, mx.array, mx.array]:
        B, L, _ = x.shape
        x_qkv = (
            self.q_proj.rotate_input(x)
            if isinstance(self.q_proj, HadamardQuantLinear) and self.q_proj.pre_rotated_input
            else x
        )
        q = self.q_proj(x_qkv).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x_qkv).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x_qkv).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        if self.rope is not None:
            q = self.rope(q, offset=offset)
            k = self.rope(k, offset=offset)
        return q, k, v

    def forward_with_cache(
        self,
        x: mx.array,
        cache: Optional[Union[PreallocatedKVCache, QuantizedKVCache, tuple[mx.array, mx.array]]] = None,
    ) -> tuple[mx.array, Union[PreallocatedKVCache, QuantizedKVCache, tuple[mx.array, mx.array]]]:
        """Prefill via FlashAttention/SDPA or incremental decode against PreallocatedKVCache, QuantizedKVCache, or (K, V)."""
        B, L, D = x.shape
        attn: Optional[mx.array] = None
        next_cache: Union[PreallocatedKVCache, QuantizedKVCache, tuple[mx.array, mx.array]]
        if isinstance(cache, QuantizedKVCache):
            prev_len = cache.offset
            q, k_new, v_new = self._project_qkv(x, offset=prev_len)
            next_cache = cache
            if prev_len == 0 and not (L > 1 and self.causal and self.head_dim in (64, 128)):
                cache.update(k_new, v_new)
                attn = flash_tiled_attention(q, k_new, v_new, causal=self.causal, backend=self.backend)
            elif L == 1 or (self.causal and self.head_dim in (64, 128)):
                attn = cache.decode_attention(
                    q, k_new, v_new, scale=1.0 / math.sqrt(self.head_dim), backend=self.backend
                )
            else:
                k, v = cache.update_and_fetch(k_new, v_new)
        elif isinstance(cache, PreallocatedKVCache):
            prev_len = cache.offset
            q, k_new, v_new = self._project_qkv(x, offset=prev_len)
            k, v = cache.update_and_fetch(k_new, v_new)
            next_cache = cache
        elif cache is not None:
            k_prev, v_prev = cache
            prev_len = k_prev.shape[2]
            q, k_new, v_new = self._project_qkv(x, offset=prev_len)
            k = mx.concatenate([k_prev, k_new], axis=2)
            v = mx.concatenate([v_prev, v_new], axis=2)
            next_cache = (k, v)
        else:
            prev_len = 0
            q, k_new, v_new = self._project_qkv(x, offset=0)
            k, v = k_new, v_new
            next_cache = (k, v)

        if attn is None:
            if prev_len == 0:
                attn = flash_tiled_attention(q, k, v, causal=self.causal, backend=self.backend)
            elif L == 1:
                # Single-token decode attends to all cached past keys
                attn = flash_tiled_attention(q, k, v, causal=False, backend=self.backend)
            else:
                scale = 1.0 / math.sqrt(self.head_dim)
                if (
                    self.backend in ("sdpa", "auto")
                    and hasattr(mx.fast, "scaled_dot_product_attention")
                ):
                    attn = mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=scale, mask="causal" if self.causal else None
                    )
                elif not self.causal:
                    attn = flash_tiled_attention(q, k, v, causal=False, scale=scale, backend=self.backend)
                else:
                    k_len = k.shape[2]
                    scores = mx.matmul(q, k.swapaxes(-1, -2)) * scale
                    q_pos = mx.arange(k_len - L, k_len)[:, None]
                    k_pos = mx.arange(k_len)[None, :]
                    mask = q_pos >= k_pos
                    scores = mx.where(mask[None, None, :, :], scores, mx.array(-1e9, dtype=scores.dtype))
                    probs = mx.softmax(scores.astype(mx.float32), axis=-1).astype(q.dtype)
                    attn = mx.matmul(probs, v)

        merged = attn.transpose(0, 2, 1, 3).reshape(B, L, D)
        return self.o_proj(merged), next_cache

    def __call__(self, x: mx.array) -> mx.array:
        B, L, D = x.shape
        q, k, v = self._project_qkv(x)
        attn = flash_tiled_attention(q, k, v, causal=self.causal, backend=self.backend)
        merged = attn.transpose(0, 2, 1, 3).reshape(B, L, D)
        return self.o_proj(merged)


class FermatFFN(nn.Module):
    """SwiGLU Feed-Forward block using Monarch factorization & shared-input Hadamard quantization."""

    def __init__(self, cfg: FermatConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.w_gate = _make_proj(cfg.d_model, cfg.d_ff, cfg.projection_type, bias=False)
        self.w_up = _make_proj(cfg.d_model, cfg.d_ff, cfg.projection_type, bias=False)
        self.w_down = _make_proj(cfg.d_ff, cfg.d_model, cfg.projection_type, bias=False)

    def quantize_hadamard(self, bits: int = 4, group_size: int = 64, seed: int = 0) -> None:
        rng = np.random.default_rng(seed + 10)
        shared_sign = mx.array(rng.choice([-1.0, 1.0], size=(next_pow2(self.d_model),)).astype(np.float32))
        self.w_gate = _to_hadamard_quant(
            self.w_gate, bits, group_size, seed + 10, two_sided=False, pre_rotated_input=True, sign_in=shared_sign
        )
        self.w_up = _to_hadamard_quant(
            self.w_up, bits, group_size, seed + 11, two_sided=False, pre_rotated_input=True, sign_in=shared_sign
        )
        self.w_down = _to_hadamard_quant(
            self.w_down, bits, group_size, seed + 12, two_sided=False, pre_rotated_input=False
        )

    def __call__(self, x: mx.array) -> mx.array:
        if isinstance(self.w_gate, HadamardQuantLinear) and self.w_gate.pre_rotated_input:
            x_in = self.w_gate.rotate_input(x)
        else:
            x_in = x
        return self.w_down(nn.silu(self.w_gate(x_in)) * self.w_up(x_in))


class FermatBlock(nn.Module):
    """Pre-norm pure-math block supporting either Mamba-2 SSD or simdgroup FlashAttention."""

    def __init__(self, cfg: FermatConfig, use_ssd: bool = False) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.d_model)
        if use_ssd:
            self.mixer: nn.Module = SSDLayer(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                state_dim=cfg.ssd_state_dim,
                chunk_size=cfg.ssd_chunk_size,
                projection_type=cfg.projection_type,
                d_conv=cfg.ssd_d_conv,
            )
        else:
            self.mixer = FermatAttention(cfg, backend=cfg.attn_backend)
        self.norm2 = nn.RMSNorm(cfg.d_model)
        self.ffn = FermatFFN(cfg)

    def quantize_hadamard(self, bits: int = 4, group_size: int = 64, seed: int = 0) -> None:
        self.mixer.quantize_hadamard(bits=bits, group_size=group_size, seed=seed)
        self.ffn.quantize_hadamard(bits=bits, group_size=group_size, seed=seed)

    def forward_with_cache(self, x: mx.array, cache: Any = None) -> tuple[mx.array, Any]:
        """Execute one hybrid block carrying either an O(1) SSD state or sparse KV cache."""
        mixed, next_cache = self.mixer.forward_with_cache(self.norm1(x), cache)
        x = x + mixed
        x = x + self.ffn(self.norm2(x))
        return x, next_cache

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.mixer(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class FermatModel(nn.Module):
    """Unified Pure-Math GPU Model integrating CRT-Ozaki, Bilinear Tensors, Monarch/QuaRot, Flash & SSD."""

    def __init__(self, cfg: FermatConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.spatial_stem = WinogradConv2d(cfg.in_channels, cfg.d_model, padding=1, bias=True)
        self.token_embed = (
            nn.Embedding(cfg.vocab_size, cfg.d_model) if cfg.vocab_size is not None else None
        )
        self.in_proj = _make_proj(cfg.d_model, cfg.d_model, cfg.projection_type, bias=True)

        blocks: list[FermatBlock] = []
        for idx in range(cfg.n_layers):
            if cfg.mixer_type == "ssd":
                use_ssd = True
            elif cfg.mixer_type == "flash":
                use_ssd = False
            else:
                # 3:1 Hybrid schedule (Jamba/Zamba): every 4th layer (or final layer if < 4) is FlashAttention
                is_attn = ((idx + 1) % 4 == 0) or (cfg.n_layers < 4 and idx == cfg.n_layers - 1)
                use_ssd = not is_attn
            blocks.append(FermatBlock(cfg, use_ssd=use_ssd))
        self.blocks = blocks

        self.final_norm = nn.RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.out_dim, bias=True)
        self._crt_gemm: Optional[CRTModularGEMM] = None

    def _embed_inputs(self, x: mx.array, *, allow_4d: bool = True) -> mx.array:
        if x.ndim == 2:
            if self.token_embed is None:
                raise ValueError("2D token IDs require cfg.vocab_size to be set")
            return self.in_proj(self.token_embed(x))
        if x.ndim == 4 and allow_4d:
            s = nn.silu(self.spatial_stem(x))
            B, H, W, D = s.shape
            return self.in_proj(s.reshape(B, H * W, D))
        if x.ndim == 3:
            if x.shape[-1] != self.cfg.d_model:
                raise ValueError(f"Expected last dim {self.cfg.d_model}, got {x.shape[-1]}")
            return self.in_proj(x)
        expected = "2D, 3D, or 4D" if allow_4d else "2D token IDs or 3D sequence"
        raise ValueError(f"Unsupported input rank {x.ndim}; expected {expected}")

    def encode_features(self, x: mx.array) -> mx.array:
        """Encode 2D token IDs (B, L), 3D sequences (B, L, D), or 4D images (B, H, W, C) -> (B, L, D)."""
        h = self._embed_inputs(x, allow_4d=True)
        for blk in self.blocks:
            h = blk(h)
        return self.final_norm(h)

    def __call__(self, x: mx.array) -> mx.array:
        return self.head(self.encode_features(x))

    def forward_with_cache(
        self,
        x: mx.array,
        cache: Optional[list[Any]] = None,
        preallocate_cache: bool = False,
        kv_bits: Optional[int] = None,
    ) -> tuple[mx.array, list[Any]]:
        """Forward 2D token IDs or 3D embeddings carrying per-layer hybrid SSD/KV cache."""
        h = self._embed_inputs(x, allow_4d=False)
        if cache is None and preallocate_cache:
            cache = [
                None
                if isinstance(blk.mixer, SSDLayer)
                else (QuantizedKVCache(bits=kv_bits) if kv_bits is not None else PreallocatedKVCache())
                for blk in self.blocks
            ]
        next_cache: list[Any] = []
        for idx, blk in enumerate(self.blocks):
            layer_c = None if cache is None else cache[idx]
            h, nc = blk.forward_with_cache(h, layer_c)
            next_cache.append(nc)
        return self.head(self.final_norm(h)), next_cache

    def generate(
        self,
        prompt_tokens: mx.array,
        max_new_tokens: int = 32,
        greedy: bool = True,
        kv_bits: Optional[int] = None,
        prefill_chunk_size: int = 512,
    ) -> mx.array:
        """Autoregressive decoding using constant O(1) SSD state on 3/4 layers and KV/KIVI cache on 1/4."""
        if max_new_tokens <= 0:
            return prompt_tokens

        seq_len = int(prompt_tokens.shape[1]) if prompt_tokens.ndim >= 2 else int(prompt_tokens.shape[0])
        if prefill_chunk_size > 0 and seq_len > prefill_chunk_size:
            from fermat.kv_quant import chunked_prefill_with_cache

            cache = [
                None
                if isinstance(blk.mixer, SSDLayer)
                else (QuantizedKVCache(bits=kv_bits) if kv_bits is not None else PreallocatedKVCache())
                for blk in self.blocks
            ]
            logits, cache = chunked_prefill_with_cache(
                self, prompt_tokens, cache=cache, chunk_size=prefill_chunk_size
            )
        else:
            logits, cache = self.forward_with_cache(prompt_tokens, preallocate_cache=True, kv_bits=kv_bits)
        last = logits[:, -1, :]
        next_tok = mx.argmax(last, axis=-1) if greedy else mx.random.categorical(last)
        mx.eval(next_tok, *_extract_cache_arrays(cache))
        generated = [next_tok[:, None]]

        for _ in range(max_new_tokens - 1):
            logits, cache = self.forward_with_cache(
                next_tok[:, None], cache, preallocate_cache=True, kv_bits=kv_bits
            )
            last = logits[:, -1, :]
            next_tok = mx.argmax(last, axis=-1) if greedy else mx.random.categorical(last)
            mx.eval(next_tok, *_extract_cache_arrays(cache))
            generated.append(next_tok[:, None])

        return mx.concatenate([prompt_tokens, *generated], axis=1)

    def forward_bilinear(self, x: mx.array, strassen_cutoff: int = 256) -> mx.array:
        """Execute forward pass using sub-cubic Winograd-Strassen GEMM at the dense readout."""
        h = self.encode_features(x)
        B, L, D = h.shape
        logits = winograd_strassen_matmul(h.reshape(B * L, D), self.head.weight.T, cutoff=strassen_cutoff)
        if getattr(self.head, "bias", None) is not None:
            logits = logits + self.head.bias
        return logits.reshape(B, L, self.cfg.out_dim)

    def forward_exact_fp64(self, x: mx.array) -> np.ndarray:
        """Execute readout projection in exact IEEE-754 FP64 via all-GPU 120-bit Ozaki II CRT."""
        if self._crt_gemm is None:
            self._crt_gemm = CRTModularGEMM(backend="gpu_120bit")
        h = self.encode_features(x)
        mx.eval(h, self.head.weight)
        B, L, D = h.shape
        h_np = np.array(h.reshape(B * L, D), dtype=np.float64)
        w_np = np.array(self.head.weight.T, dtype=np.float64)
        out = self._crt_gemm.matmul(h_np, w_np, scheme="ozaki2")
        if getattr(self.head, "bias", None) is not None:
            mx.eval(self.head.bias)
            out = out + np.array(self.head.bias, dtype=np.float64)[None, :]
        return out.reshape(B, L, self.cfg.out_dim)

    def quantize_hadamard(self, bits: Optional[int] = None, group_size: Optional[int] = None) -> "FermatModel":
        """Convert model projections & FFN layers to QuaRot/SpinQuant-style shared low-bit Hadamard layers."""
        b = self.cfg.quant_bits if bits is None else bits
        g = self.cfg.quant_group_size if group_size is None else group_size
        self.spatial_stem.freeze_filters()
        self.in_proj = _to_hadamard_quant(self.in_proj, b, g, seed=7, two_sided=False)
        for idx, blk in enumerate(self.blocks):
            blk.quantize_hadamard(bits=b, group_size=g, seed=100 * (idx + 1))
        return self

    def count_parameters(self) -> int:
        """Return exact total scalar parameter count across all submodules."""
        from mlx.utils import tree_flatten
        return sum(int(v.size) for _, v in tree_flatten(self.parameters()))
