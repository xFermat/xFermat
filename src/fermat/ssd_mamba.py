"""Pillar 5: Linear-Time O(L) Structured State Space Duality (Mamba-2 SSD).

Implements:
- Dao & Gu (2024), "Transformers are SSMs: Generalized Models and Efficient Algorithms
  Through Structured State Space Duality" (ICML 2024, arXiv:2405.21060).

Computes exact 1-semiseparable state-space sequence mixing in O(L) time and memory
by splitting the sequence into hardware-friendly chunks of size Q_c = 64 and casting
intra-chunk recurrence as batched GPU matmuls + a tiny (L / Q_c)-step inter-chunk scan.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Optional

import mlx.core as mx
import mlx.nn as nn

from fermat.structured import HadamardQuantLinear, MonarchLinear

_SSD_SCAN_FWD_KERNEL: Optional[object] = None
_SSD_SCAN_BWD_KERNEL: Optional[object] = None


def _get_ssd_scan_fwd_kernel():
    """Compile custom Metal fused forward inter-chunk state scan kernel."""
    global _SSD_SCAN_FWD_KERNEL
    if _SSD_SCAN_FWD_KERNEL is None:
        _SSD_SCAN_FWD_KERNEL = mx.fast.metal_kernel(
            name="fermat_ssd_state_scan",
            input_names=["S_chunks", "chunk_decay", "shape_info"],
            output_names=["H_prev"],
            source="""
                uint np_idx = thread_position_in_grid.x;
                uint bh = thread_position_in_grid.y;
                uint C = shape_info[0];
                uint NP = shape_info[1];
                if (np_idx >= NP) return;

                uint base = bh * C * NP + np_idx;
                uint decay_base = bh * C;
                float h = 0.0f;
                for (uint c = 0; c < C; ++c) {
                    H_prev[base + c * NP] = (T)h;
                    float gamma = (float)chunk_decay[decay_base + c];
                    float s = (float)S_chunks[base + c * NP];
                    h = gamma * h + s;
                }
            """,
        )
    return _SSD_SCAN_FWD_KERNEL


def _get_ssd_scan_bwd_kernel():
    """Compile custom Metal fused reverse-scan VJP kernel for SSD inter-chunk recurrence."""
    global _SSD_SCAN_BWD_KERNEL
    if _SSD_SCAN_BWD_KERNEL is None:
        _SSD_SCAN_BWD_KERNEL = mx.fast.metal_kernel(
            name="fermat_ssd_state_scan_bwd",
            input_names=["S_chunks", "chunk_decay", "dH_prev", "H_prev", "shape_info"],
            output_names=["dS_chunks", "d_gamma_partial"],
            source="""
                uint np_idx = thread_position_in_grid.x;
                uint bh = thread_position_in_grid.y;
                uint C = shape_info[0];
                uint NP = shape_info[1];
                if (np_idx >= NP) return;

                uint base = bh * C * NP + np_idx;
                uint decay_base = bh * C;
                float g_next = 0.0f;
                for (int c = (int)C - 1; c >= 0; --c) {
                    uint uc = (uint)c;
                    uint idx = base + uc * NP;
                    dS_chunks[idx] = (T)g_next;
                    d_gamma_partial[idx] = g_next * (float)H_prev[idx];
                    float gamma = (float)chunk_decay[decay_base + uc];
                    g_next = gamma * g_next + (float)dH_prev[idx];
                }
            """,
        )
    return _SSD_SCAN_BWD_KERNEL


@mx.custom_function
def _ssd_interchunk_scan(S_chunks: mx.array, chunk_decay: mx.array) -> mx.array:
    """Fused Metal inter-chunk linear recurrence H_prev[c] = gamma[c-1]*H_prev[c-1] + S[c-1]."""
    orig_shape = S_chunks.shape
    if S_chunks.ndim == 3:
        BH, C, NP = S_chunks.shape
    else:
        BH = math.prod(S_chunks.shape[:-3])
        C, N, P = S_chunks.shape[-3:]
        NP = N * P

    S_flat = S_chunks.reshape(BH, C, NP)
    decay_flat = chunk_decay.reshape(BH, C)
    tpg = min(256, max(32, ((NP + 31) // 32) * 32))
    gx = ((NP + tpg - 1) // tpg) * tpg

    kernel = _get_ssd_scan_fwd_kernel()
    H_prev_flat = kernel(
        inputs=[S_flat, decay_flat, mx.array([C, NP], dtype=mx.uint32)],
        template=[("T", S_chunks.dtype)],
        grid=(gx, BH, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(BH, C, NP)],
        output_dtypes=[S_chunks.dtype],
    )[0]
    return H_prev_flat.reshape(orig_shape)


@_ssd_interchunk_scan.vjp
def _ssd_interchunk_scan_vjp(primals, cotangent, output):
    S_chunks, chunk_decay = primals
    if S_chunks.ndim == 3:
        BH, C, NP = S_chunks.shape
    else:
        BH = math.prod(S_chunks.shape[:-3])
        C, N, P = S_chunks.shape[-3:]
        NP = N * P

    S_flat = S_chunks.reshape(BH, C, NP)
    decay_flat = chunk_decay.reshape(BH, C)
    dH_flat = cotangent.reshape(BH, C, NP)
    H_flat = output.reshape(BH, C, NP)
    tpg = min(256, max(32, ((NP + 31) // 32) * 32))
    gx = ((NP + tpg - 1) // tpg) * tpg

    bwd_kernel = _get_ssd_scan_bwd_kernel()
    dS_flat, d_gamma_partial = bwd_kernel(
        inputs=[S_flat, decay_flat, dH_flat, H_flat, mx.array([C, NP], dtype=mx.uint32)],
        template=[("T", S_chunks.dtype)],
        grid=(gx, BH, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(BH, C, NP), (BH, C, NP)],
        output_dtypes=[S_chunks.dtype, mx.float32],
    )
    d_gamma = mx.sum(d_gamma_partial, axis=-1).astype(chunk_decay.dtype)
    return dS_flat.reshape(S_chunks.shape), d_gamma.reshape(chunk_decay.shape)


def ssd_chunked_scan(
    x: mx.array,
    dt: mx.array,
    A: mx.array,
    B_ssm: mx.array,
    C_ssm: mx.array,
    chunk_size: int = 64,
    initial_state: Optional[mx.array] = None,
    return_state: bool = False,
) -> mx.array | tuple[mx.array, mx.array]:
    """Exact linear-time O(L) chunked Structured State Space Duality (SSD) scan.

    Mathematically identical to the full O(L^2) 1-semiseparable matrix form:
        h_t = exp(dt_t * A) * h_{t-1} + dt_t * (B_t (x) x_t),   y_t = C_t^T h_t.

    Args:
        x: Value tensor of shape ``(B, L, H, P)``.
        dt: Positive step sizes of shape ``(B, L, H)``.
        A: Negative decay rates per head of shape ``(H,)``.
        B_ssm: Key-like state input projections of shape ``(B, L, H, N)``.
        C_ssm: Query-like state output projections of shape ``(B, L, H, N)``.
        chunk_size: Block size Q_c for intra-chunk batched matmuls (default 64).
        initial_state: Optional carry state ``(B, H, N, P)`` for chunked continuation.
        return_state: If True, returns ``(Y, final_state)`` where ``final_state`` is ``(B, H, N, P)``.
    """
    B, L, H, P = x.shape
    N = B_ssm.shape[-1]
    pad_len = (-L) % chunk_size
    if pad_len:
        x = mx.pad(x, [(0, 0), (0, pad_len), (0, 0), (0, 0)])
        dt = mx.pad(dt, [(0, 0), (0, pad_len), (0, 0)])
        B_ssm = mx.pad(B_ssm, [(0, 0), (0, pad_len), (0, 0), (0, 0)])
        C_ssm = mx.pad(C_ssm, [(0, 0), (0, pad_len), (0, 0), (0, 0)])

    L_pad = x.shape[1]
    n_chunks = L_pad // chunk_size
    Qc = chunk_size

    # Absorb dt into x for state inputs, and compute per-step log-decay dA = dt * A <= 0
    x_scaled = x * dt[..., None]
    dA = dt * A[None, None, :]  # (B, L_pad, H)

    # Reshape to (B, H, n_chunks, Qc, ...)
    Xc = x_scaled.transpose(0, 2, 1, 3).reshape(B, H, n_chunks, Qc, P)
    Bc = B_ssm.transpose(0, 2, 1, 3).reshape(B, H, n_chunks, Qc, N)
    Cc = C_ssm.transpose(0, 2, 1, 3).reshape(B, H, n_chunks, Qc, N)
    dAc = dA.transpose(0, 2, 1).reshape(B, H, n_chunks, Qc)

    L_cum = mx.cumsum(dAc, axis=-1)  # (B, H, n_chunks, Qc)

    # 1. Intra-chunk diagonal block: (M_decay * (C B^T)) X
    tril_mask = mx.arange(Qc)[:, None] >= mx.arange(Qc)[None, :]
    L_diff = L_cum[..., :, None] - L_cum[..., None, :]
    L_diff_safe = mx.where(tril_mask, L_diff, mx.array(-1e9, dtype=L_diff.dtype))
    decay_diag = mx.where(tril_mask, mx.exp(L_diff_safe), mx.array(0.0, dtype=L_diff.dtype))

    CB = mx.matmul(Cc, Bc.swapaxes(-1, -2))
    Y_diag = mx.matmul(CB * decay_diag, Xc)  # (B, H, n_chunks, Qc, P)

    # 2. Chunk end states S_c: (B, H, n_chunks, N, P)
    decay_to_end = mx.exp(L_cum[..., -1:] - L_cum)
    S_chunks = mx.matmul(Bc.swapaxes(-1, -2), Xc * decay_to_end[..., None])

    # 3. Inter-chunk linear state recurrence over n_chunks via fused Metal scan kernel
    chunk_decay = mx.exp(L_cum[..., -1])  # (B, H, n_chunks)
    if initial_state is not None:
        s0 = S_chunks[:, :, 0] + chunk_decay[:, :, 0, None, None] * initial_state
        S_scan_in = mx.concatenate([s0[:, :, None, :, :], S_chunks[:, :, 1:, :, :]], axis=2) if n_chunks > 1 else s0[:, :, None, :, :]
        H_prev = _ssd_interchunk_scan(
            S_scan_in.reshape(B * H, n_chunks, N * P),
            chunk_decay.reshape(B * H, n_chunks),
        ).reshape(B, H, n_chunks, N, P)
        H_prev = (
            mx.concatenate([initial_state[:, :, None, :, :], H_prev[:, :, 1:, :, :]], axis=2)
            if n_chunks > 1
            else initial_state[:, :, None, :, :]
        )
    else:
        H_prev = _ssd_interchunk_scan(
            S_chunks.reshape(B * H, n_chunks, N * P),
            chunk_decay.reshape(B * H, n_chunks),
        ).reshape(B, H, n_chunks, N, P)

    # 4. Off-diagonal incoming state contribution
    decay_from_start = mx.exp(L_cum)[..., None]  # (B, H, n_chunks, Qc, 1)
    Y_off = mx.matmul(Cc, H_prev) * decay_from_start

    Y = (Y_diag + Y_off).reshape(B, H, L_pad, P).transpose(0, 2, 1, 3)[:, :L, :, :]
    if return_state:
        final_state = chunk_decay[:, :, -1, None, None] * H_prev[:, :, -1] + S_chunks[:, :, -1]
        return Y, final_state
    return Y


class SSDLayer(nn.Module):
    """Mamba-2 Structured State Space Duality sequence mixer with Monarch/Hadamard projections."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        state_dim: int = 16,
        chunk_size: int = 64,
        projection_type: Literal["monarch", "dense"] = "monarch",
        d_conv: int = 0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if d_conv < 0:
            raise ValueError("d_conv must be >= 0")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.state_dim = state_dim
        self.chunk_size = chunk_size
        self.d_conv = int(d_conv)
        self.conv_dim = d_model + 2 * n_heads * state_dim

        # Project into (z_gate: D, x: D, B: H*N, C: H*N, dt: H)
        self.proj_dim = d_model + self.conv_dim + n_heads
        if projection_type == "monarch":
            # MonarchLinear handles any (d_model, proj_dim) via _factor_near_sqrt!
            self.in_proj: nn.Module = MonarchLinear(d_model, self.proj_dim, bias=False)
            self.out_proj: nn.Module = MonarchLinear(d_model, d_model, bias=False)
        else:
            self.in_proj = nn.Linear(d_model, self.proj_dim, bias=False)
            self.out_proj = nn.Linear(d_model, d_model, bias=False)

        if self.d_conv > 1:
            conv_scale = math.sqrt(1.0 / self.d_conv)
            self.conv_weight = mx.random.normal((self.conv_dim, self.d_conv), dtype=mx.float32) * conv_scale
            self.conv_bias = mx.zeros((self.conv_dim,), dtype=mx.float32)

        self.A_log = mx.log(mx.ones((n_heads,), dtype=mx.float32) * 0.5)
        self.D_skip = mx.ones((n_heads,), dtype=mx.float32)
        self.dt_bias = mx.zeros((n_heads,), dtype=mx.float32) - 1.5
        self.out_norm = nn.RMSNorm(d_model)

    def _apply_short_conv(
        self,
        xbc: mx.array,
        conv_state: Optional[mx.array] = None,
    ) -> tuple[mx.array, Optional[mx.array]]:
        """Apply causal left-padded depthwise Conv1d + SiLU over concatenated (x, B, C)."""
        if self.d_conv <= 1:
            return xbc, None
        B, L, C = xbc.shape
        pad_len = self.d_conv - 1
        w = self.conv_weight.astype(xbc.dtype)
        b = self.conv_bias.astype(xbc.dtype)
        prefix = mx.zeros((B, pad_len, C), dtype=xbc.dtype) if conv_state is None else conv_state.astype(xbc.dtype)
        xbc_win = mx.concatenate([prefix, xbc], axis=1)
        next_conv_state = xbc_win[:, -pad_len:, :]

        if L == 1:
            conv_out = mx.sum(xbc_win * w.T[None, :, :], axis=1, keepdims=True) + b
        else:
            conv_out = mx.conv1d(xbc_win, w[:, :, None], stride=1, padding=0, groups=C) + b
        return nn.silu(conv_out), next_conv_state

    def _split_projections(
        self,
        u: mx.array,
        conv_state: Optional[mx.array] = None,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, Optional[mx.array]]:
        """Project input and apply optional causal depthwise Conv1d + SiLU on (x, B, C)."""
        D = u.shape[-1]
        d_b = self.n_heads * self.state_dim
        proj = self.in_proj(u)
        z, xbc, dt_raw = mx.split(proj, [D, D + self.conv_dim], axis=-1)
        xbc, next_conv_state = self._apply_short_conv(xbc, conv_state=conv_state)
        x, b_flat, c_flat = mx.split(xbc, [D, D + d_b], axis=-1)
        dt = nn.softplus(dt_raw + self.dt_bias.astype(dt_raw.dtype))
        return z, x, b_flat, c_flat, dt, next_conv_state

    def quantize_hadamard(self, bits: int = 4, group_size: int = 64, seed: int = 0) -> None:
        """Convert SSD input/output projections to QuaRot/SpinQuant-style 1-sided Hadamard quantized layers."""
        for attr, off in (("in_proj", 1), ("out_proj", 2)):
            layer = getattr(self, attr)
            if isinstance(layer, HadamardQuantLinear):
                continue
            w = layer.to_dense_matrix().T if isinstance(layer, MonarchLinear) else layer.weight
            b = getattr(layer, "bias", None)
            setattr(
                self,
                attr,
                HadamardQuantLinear.from_linear(
                    w, bias=b, bits=bits, group_size=group_size, seed=seed + off, two_sided=False
                ),
            )

    def forward_with_state(
        self,
        u: mx.array,
        state: Optional[Any] = None,
    ) -> tuple[mx.array, Any]:
        """Run SSD over ``u`` (B, L, D) or (B, D) carrying O(1) state ``(B, H, N, P)`` or ``(ssm_state, conv_state)``."""
        squeeze_t = u.ndim == 2
        if squeeze_t:
            u = u[:, None, :]
        B, L, D = u.shape

        if self.d_conv > 1:
            ssm_state, conv_state = (None, None) if state is None else state
        else:
            ssm_state, conv_state = state, None

        z, x, b_flat, c_flat, dt, next_conv_state = self._split_projections(u, conv_state=conv_state)
        A = -mx.exp(self.A_log)

        if L == 1:
            # Constant O(1) autoregressive single-token recurrence
            x_h = x[:, 0].reshape(B, self.n_heads, self.head_dim)
            b_h = b_flat[:, 0].reshape(B, self.n_heads, self.state_dim)
            c_h = c_flat[:, 0].reshape(B, self.n_heads, self.state_dim)
            dt_t = dt[:, 0]  # (B, H)
            decay = mx.exp(dt_t * A[None, :].astype(dt_t.dtype))
            dt_bx = dt_t[:, :, None, None] * (b_h[:, :, :, None] * x_h[:, :, None, :])
            next_ssm_state = dt_bx if ssm_state is None else (decay[:, :, None, None] * ssm_state + dt_bx)
            y_h = mx.matmul(c_h[:, :, None, :], next_ssm_state).squeeze(2)  # (B, H, P)
            y_h = y_h + x_h * self.D_skip[None, :, None].astype(x_h.dtype)
            y_flat = self.out_norm(y_h.reshape(B, 1, D)) * nn.silu(z)
            out = self.out_proj(y_flat)
        else:
            x_h = x.reshape(B, L, self.n_heads, self.head_dim)
            b_h = b_flat.reshape(B, L, self.n_heads, self.state_dim)
            c_h = c_flat.reshape(B, L, self.n_heads, self.state_dim)
            y, next_ssm_state = ssd_chunked_scan(
                x_h, dt, A, b_h, c_h, chunk_size=self.chunk_size, initial_state=ssm_state, return_state=True
            )
            y = y + x_h * self.D_skip[None, None, :, None].astype(x_h.dtype)
            y_flat = self.out_norm(y.reshape(B, L, D)) * nn.silu(z)
            out = self.out_proj(y_flat)

        next_state: Any = (next_ssm_state, next_conv_state) if self.d_conv > 1 else next_ssm_state
        return (out[:, 0, :] if squeeze_t else out), next_state

    def forward_with_cache(self, u: mx.array, state: Optional[Any] = None) -> tuple[mx.array, Any]:
        """Polymorphic stateful forward interface shared with FermatAttention."""
        return self.forward_with_state(u, state)

    def __call__(self, u: mx.array) -> mx.array:
        B, L, D = u.shape
        z, x, b_flat, c_flat, dt, _ = self._split_projections(u, conv_state=None)
        x_h = x.reshape(B, L, self.n_heads, self.head_dim)
        b_h = b_flat.reshape(B, L, self.n_heads, self.state_dim)
        c_h = c_flat.reshape(B, L, self.n_heads, self.state_dim)
        A = -mx.exp(self.A_log)

        y = ssd_chunked_scan(x_h, dt, A, b_h, c_h, chunk_size=self.chunk_size)
        y = y + x_h * self.D_skip[None, None, :, None].astype(x_h.dtype)
        y_flat = self.out_norm(y.reshape(B, L, D)) * nn.silu(z)
        return self.out_proj(y_flat)
