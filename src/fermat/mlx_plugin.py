"""Drop-in ``mlx-lm`` adapter: compressed Fermat KV caches & Fermat linear dispatch for stock models.

Open Inference Runtime module (Apache-2.0). Pure inference plumbing only: this module never trains,
distills, or calibrates weights, and it never imports the proprietary offline compiler
(``surgery`` / ``codebook`` / ``distill`` / ``speculative``).

What it does
------------
- :func:`inspect_mlx_model` classifies every decoder layer of an ``mlx-lm`` model (dense Transformer,
  sparse MoE with ``SwitchGLU`` / ``switch_mlp`` expert stacks, or hybrid recurrent / sliding-window
  stacks) and returns a structured :class:`FermatPluginReport` without touching any weights.
- :func:`attach_fermat_kv` builds a per-layer prompt cache in which **only full-attention KV caches**
  are replaced by :class:`fermat.kv_quant.FermatKIVICache` (block-grouped KIVI storage backed by
  :class:`fermat.kv_quant.QuantizedKVCache`). Sliding-window ``RotatingKVCache`` layers, recurrent
  state caches (``ArraysCache`` / ``MambaCache`` for linear attention, Gated DeltaNet, Mamba/SSD),
  chunked caches, MLA latent caches and anything unknown are left untouched.
- :func:`wrap_linear_with_fermat` swaps dense projections for Fermat runtime linears
  (``FermatRegisterQuantLinear`` dispatch for already-quantized ``nn.QuantizedLinear`` layers, or
  round-to-nearest ``HadamardQuantLinear`` for dense ``nn.Linear``), never touching MoE expert stacks,
  router gates, embeddings or the LM head.

Usage::

    from mlx_lm import load, generate
    from fermat.mlx_plugin import attach_fermat_kv

    model, tokenizer = load("mlx-community/Qwen3-4B-4bit")
    cache, report = attach_fermat_kv(model, bits=4)
    print(report.summary())
    text = generate(model, tokenizer, prompt, prompt_cache=cache, max_tokens=256)

Heavy dependencies (``mlx``, ``fermat.kv_quant``, ``fermat.structured``) are imported lazily, so model
inspection works on synthetic module trees and this file can be imported for introspection cheaply.
"""

from __future__ import annotations

import inspect
import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterator, Literal, Mapping, Optional, Sequence

__all__ = [
    "FermatPluginReport",
    "LayerPlan",
    "LinearWrapStats",
    "attach_fermat_kv",
    "classify_cache_entry",
    "find_decoder_layers",
    "inspect_mlx_model",
    "kv_cache_nbytes",
    "wrap_linear_with_fermat",
]

_LOG = logging.getLogger("fermat.mlx_plugin")

# --------------------------------------------------------------------------------------------------
# Class-name vocabularies (duck-typed so we never need to import mlx-lm to classify a model)
# --------------------------------------------------------------------------------------------------

#: Cache class name -> attention kind for mlx-lm cache objects.
_CACHE_KIND_BY_CLASS: Mapping[str, str] = {
    "KVCache": "full",
    "ConcatenateKVCache": "full",
    "RotatingKVCache": "sliding",
    "ChunkedKVCache": "chunked",
    "ArraysCache": "recurrent",
    "MambaCache": "recurrent",
    "CacheList": "composite",
    "QuantizedKVCache": "quantized",
    "BatchKVCache": "batched",
    "BatchRotatingKVCache": "batched",
    "FermatKIVICache": "fermat",
    "PreallocatedKVCache": "fermat",
}

#: ``layer_types`` vocabulary used by mlx-lm configs (gpt-oss, gemma, qwen3-next, lfm2, granite-hybrid ...).
_LAYER_TYPE_KIND: Mapping[str, str] = {
    "full_attention": "full",
    "attention": "full",
    "global": "full",
    "global_attention": "full",
    "sliding_attention": "sliding",
    "sliding_window": "sliding",
    "local": "sliding",
    "local_attention": "sliding",
    "chunked_attention": "chunked",
    "linear_attention": "recurrent",
    "linear": "recurrent",
    "attention_linear": "recurrent",
    "mamba": "recurrent",
    "mamba2": "recurrent",
    "ssm": "recurrent",
    "conv": "recurrent",
    "short_conv": "recurrent",
    "recurrent": "recurrent",
    "deltanet": "recurrent",
    "gated_deltanet": "recurrent",
    "kda": "recurrent",
    "kimi_delta": "recurrent",
    "gla": "recurrent",
}

_MOE_CLASS_NAMES = frozenset({"SwitchGLU", "SwitchMLP", "SwitchLinear", "QuantizedSwitchLinear"})
_EXPERT_STACK_CLASS_NAMES = frozenset({"SwitchLinear", "QuantizedSwitchLinear"})
_MOE_ATTR_NAMES = ("switch_mlp", "experts")
_ATTENTION_ATTRS = ("self_attn", "attention", "attn")
_RECURRENT_ATTRS = (
    "linear_attn",
    "gated_deltanet",
    "mixer",
    "mamba",
    "ssm",
    "conv",
    "recurrent",
    "deltanet",
    "temporal_block",
    "gla",
)
_RECURRENT_CLASS_TOKENS = (
    "linearattention",
    "gatedlinear",
    "deltanet",
    "mamba",
    "shortconv",
    "ssm",
    "gla",
)
_TOPK_ATTRS = ("num_experts_per_tok", "experts_per_token", "top_k", "n_activated_experts", "num_activated_experts")
_NEXPERT_ATTRS = ("num_experts", "n_routed_experts", "num_local_experts", "n_experts")
_MOE_BLOCK_NAMES = frozenset(
    {"mlp", "moe", "block_sparse_moe", "sparse_moe_block", "feed_forward", "ffn"}
)

#: Linear sub-paths never wrapped (precision-critical or tied to vocab).
DEFAULT_LINEAR_SKIP_PATTERNS: tuple[str, ...] = ("lm_head", "embed_tokens", "embed", "wte", "wpe", "router", "output_layer")

#: Keyword arguments accepted by :class:`fermat.kv_quant.FermatKIVICache` (kept 1:1 with kv_quant).
_FERMAT_KV_KWARGS = (
    "bits",
    "group_size",
    "residual_len",
    "block_step",
    "k_group_size",
    "k_outlier_ratio",
    "sink_tokens",
    "k_salient_metric",
    "k_hi_crest_limit",
    "v_group_size",
    "v_bits",
    "v_quant_mode",
)

_KVTUNER_PRESETS = ("balanced_3_16b", "ultra_1_85b", "ultra_1_81b", "high_3_48b")


# --------------------------------------------------------------------------------------------------
# Report dataclasses
# --------------------------------------------------------------------------------------------------


@dataclass
class LayerPlan:
    """Per-layer classification & KV policy decision."""

    index: int
    attention: str  # full | sliding | chunked | recurrent | composite | quantized | fermat | batched | none | unknown
    cache_type: str  # class name of the original cache entry ("" when no reference cache exists)
    action: str = "keep"  # "fermat_kv" | "keep"
    reason: str = ""
    is_moe: bool = False
    n_experts: Optional[int] = None
    experts_per_token: Optional[int] = None
    quantized_experts: bool = False
    head_dim: Optional[int] = None
    fused_decode: bool = False


@dataclass
class LinearWrapStats:
    """Counters for :func:`wrap_linear_with_fermat`."""

    mode: str = ""
    wrapped: int = 0
    already_fermat: int = 0
    skipped_moe_experts: int = 0
    skipped_router: int = 0
    skipped_pattern: int = 0
    skipped_filter: int = 0
    failed: int = 0
    wrapped_paths: list[str] = field(default_factory=list)


@dataclass
class FermatPluginReport:
    """Structured inspection / attachment report for an ``mlx-lm`` model."""

    model_type: str
    architecture: str  # dense | moe | hybrid | hybrid-moe | empty
    n_layers: int
    layers: list[LayerPlan] = field(default_factory=list)
    kv_config: dict[str, Any] = field(default_factory=dict)
    linear: Optional[LinearWrapStats] = None
    warnings: list[str] = field(default_factory=list)

    # ---- derived counters -------------------------------------------------------------------------
    def _count(self, attention: str) -> int:
        return sum(1 for lp in self.layers if lp.attention == attention)

    @property
    def n_full_attention(self) -> int:
        return self._count("full")

    @property
    def n_sliding(self) -> int:
        return self._count("sliding")

    @property
    def n_recurrent(self) -> int:
        return self._count("recurrent")

    @property
    def n_fermat_kv(self) -> int:
        return sum(1 for lp in self.layers if lp.action == "fermat_kv")

    @property
    def n_moe_layers(self) -> int:
        return sum(1 for lp in self.layers if lp.is_moe)

    @property
    def is_moe(self) -> bool:
        return self.n_moe_layers > 0

    @property
    def is_hybrid(self) -> bool:
        return any(lp.attention not in ("full", "fermat", "none", "unknown") for lp in self.layers)

    @property
    def compressible_layers(self) -> list[int]:
        return [lp.index for lp in self.layers if lp.action == "fermat_kv"]

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out.update(
            n_full_attention=self.n_full_attention,
            n_sliding=self.n_sliding,
            n_recurrent=self.n_recurrent,
            n_fermat_kv=self.n_fermat_kv,
            n_moe_layers=self.n_moe_layers,
            is_moe=self.is_moe,
            is_hybrid=self.is_hybrid,
        )
        return out

    def summary(self) -> str:
        parts = [
            f"{self.model_type or 'model'} [{self.architecture}] {self.n_layers} layers:",
            f"{self.n_full_attention} full-attn",
        ]
        if self.n_sliding:
            parts.append(f"{self.n_sliding} sliding")
        if self.n_recurrent:
            parts.append(f"{self.n_recurrent} recurrent")
        if self.n_moe_layers:
            parts.append(f"{self.n_moe_layers} MoE")
        parts.append(f"-> {self.n_fermat_kv} Fermat KV caches")
        if self.linear is not None:
            parts.append(f"| linear[{self.linear.mode}] wrapped={self.linear.wrapped}")
        if self.warnings:
            parts.append(f"| {len(self.warnings)} warning(s)")
        return " ".join(parts)


# --------------------------------------------------------------------------------------------------
# Generic module-tree helpers (work for mlx.nn.Module dict-trees and plain Python objects)
# --------------------------------------------------------------------------------------------------


def _class_names(obj: Any) -> set[str]:
    return {c.__name__ for c in type(obj).__mro__}


def _is_leaf_value(v: Any) -> bool:
    return (
        v is None
        or isinstance(v, (str, bytes, bytearray, int, float, bool, complex, type))
        or inspect.isroutine(v)
        or inspect.ismodule(v)
    )


def _is_array_like(v: Any) -> bool:
    mod = type(v).__module__ or ""
    return mod.startswith("mlx.core") or mod.startswith("numpy") or type(v).__name__ in ("array", "ndarray")


def _named_children(obj: Any) -> Iterator[tuple[str, Any, Callable[[Any], None]]]:
    """Yield ``(name, child, setter)`` for module-like children of ``obj``.

    ``mlx.nn.Module`` subclasses ``dict`` and stores submodules as items; plain Python objects keep them
    in ``__dict__``. Lists / tuples of modules (``model.layers``) are expanded with integer names.
    """
    if isinstance(obj, dict):
        items = list(obj.items())

        def _mk_setter(key: str) -> Callable[[Any], None]:
            def _set(new: Any) -> None:
                try:
                    setattr(obj, key, new)
                except Exception:
                    obj[key] = new

            return _set

    else:
        d = getattr(obj, "__dict__", None)
        if not isinstance(d, dict):
            return
        items = [(k, v) for k, v in d.items() if not k.startswith("__")]

        def _mk_setter(key: str) -> Callable[[Any], None]:
            def _set(new: Any) -> None:
                setattr(obj, key, new)

            return _set

    for key, val in items:
        if not isinstance(key, str) or _is_leaf_value(val) or _is_array_like(val):
            continue
        if isinstance(val, (list, tuple)):
            for idx, item in enumerate(val):
                if _is_leaf_value(item) or _is_array_like(item):
                    continue

                def _set_item(new: Any, _seq: Any = val, _i: int = idx, _key: str = key) -> None:
                    if isinstance(_seq, list):
                        _seq[_i] = new
                    else:  # tuple: rebuild and reassign on the parent
                        rebuilt = list(_seq)
                        rebuilt[_i] = new
                        _mk_setter(_key)(type(_seq)(rebuilt))

                yield f"{key}.{idx}", item, _set_item
        else:
            yield key, val, _mk_setter(key)


def _iter_modules(root: Any, prefix: str = "", max_depth: int = 64) -> Iterator[tuple[str, Any]]:
    seen: set[int] = set()
    stack: list[tuple[str, Any, int]] = [(prefix, root, 0)]
    while stack:
        path, node, depth = stack.pop()
        if id(node) in seen or depth > max_depth:
            continue
        seen.add(id(node))
        yield path, node
        children = list(_named_children(node))
        for name, child, _ in reversed(children):
            stack.append((f"{path}.{name}" if path else name, child, depth + 1))


def _get(obj: Any, name: str, default: Any = None) -> Any:
    try:
        return getattr(obj, name)
    except Exception:
        if isinstance(obj, dict):
            return obj.get(name, default)
        return default


def find_decoder_layers(model: Any) -> list[Any]:
    """Return the decoder layer list of an ``mlx-lm`` model (``[]`` when none can be located)."""
    candidates = (
        ("layers",),
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("backbone", "layers"),
        ("model", "decoder", "layers"),
        ("transformer", "h"),
        ("transformer", "layers"),
    )
    for path in candidates:
        node = model
        for attr in path:
            node = _get(node, attr)
            if node is None:
                break
        if isinstance(node, (list, tuple)) and len(node) > 0:
            return list(node)
    return []


def _model_type(model: Any) -> str:
    for holder in (model, _get(model, "args"), _get(model, "config"), _get(model, "model")):
        if holder is None:
            continue
        val = _get(holder, "model_type")
        if isinstance(val, str) and val:
            return val
    return type(model).__name__


def _layer_types(model: Any) -> Optional[list[str]]:
    lm = _get(model, "language_model")
    inner = _get(model, "model")
    lm_inner = _get(lm, "model") if lm is not None else None
    args = _get(model, "args")
    cfg = _get(model, "config")
    holders = (
        model,
        inner,
        lm,
        lm_inner,
        args,
        cfg,
        _get(inner, "args"),
        _get(lm, "args"),
        _get(lm_inner, "args"),
        _get(args, "text_config") if isinstance(_get(args, "text_config"), dict) else None,
        _get(cfg, "text_config") if isinstance(_get(cfg, "text_config"), dict) else None,
    )
    for holder in holders:
        if holder is None:
            continue
        lt = _get(holder, "layer_types")
        if isinstance(lt, (list, tuple)) and lt and all(isinstance(x, str) for x in lt):
            return [str(x) for x in lt]
    for holder in holders:
        if holder is None:
            continue
        fa_idxs = _get(holder, "full_attn_idxs")
        n_hid = _get(holder, "num_hidden_layers")
        if isinstance(fa_idxs, (list, tuple, set)) and isinstance(n_hid, int) and n_hid > 0:
            fa_set = {int(x) for x in fa_idxs}
            return ["full_attention" if idx in fa_set else "conv" for idx in range(int(n_hid))]
    return None


def classify_cache_entry(entry: Any) -> str:
    """Map an mlx-lm / Fermat cache object to an attention kind (``full``, ``sliding``, ``recurrent`` ...)."""
    if entry is None:
        return "none"
    names = _class_names(entry)
    # Fermat KIVI adapter (exposes ``kivi_bits`` and wraps ``_kivi``)
    if "FermatKIVICache" in names or (hasattr(entry, "kivi_bits") and hasattr(entry, "_kivi")):
        return "fermat"
    for cls_name in (type(entry).__name__, *[c.__name__ for c in type(entry).__mro__[1:]]):
        kind = _CACHE_KIND_BY_CLASS.get(cls_name)
        if kind is not None:
            if kind == "quantized" and hasattr(entry, "residual_len") and hasattr(entry, "n_blocks"):
                return "fermat"  # raw fermat.kv_quant.QuantizedKVCache
            return kind
    if isinstance(entry, (tuple, list)):
        return "composite"
    return "unknown"


def _find_attention(layer: Any) -> Optional[Any]:
    for attr in _ATTENTION_ATTRS:
        mod = _get(layer, attr)
        if mod is not None and not _is_leaf_value(mod):
            return mod
    return None


def _find_recurrent(layer: Any) -> Optional[Any]:
    for attr in _RECURRENT_ATTRS:
        mod = _get(layer, attr)
        if mod is not None and not _is_leaf_value(mod) and not _is_array_like(mod):
            return mod
    return None


def _int_attr(obj: Any, names: Sequence[str]) -> Optional[int]:
    for n in names:
        v = _get(obj, n)
        if isinstance(v, bool):
            continue
        if isinstance(v, int) and v > 0:
            return int(v)
    return None


def _shape0(arr: Any) -> Optional[int]:
    shape = getattr(arr, "shape", None)
    if shape is None:
        return None
    try:
        return int(shape[0])
    except Exception:
        return None


def _attention_head_dim(attn: Any) -> Optional[int]:
    hd = _int_attr(attn, ("head_dim", "kv_head_dim", "k_head_dim"))
    if hd is not None:
        return hd
    n_kv = _int_attr(attn, ("n_kv_heads", "num_key_value_heads", "num_kv_heads", "n_kv_head"))
    k_proj = _get(attn, "k_proj")
    if n_kv and k_proj is not None:
        out = _shape0(_get(k_proj, "weight"))
        if out and out % n_kv == 0:
            return out // n_kv
    return None


def _is_mla(attn: Any) -> bool:
    """Multi-head Latent Attention (DeepSeek-V2/V3, Kimi) stores compressed latents, not K/V heads."""
    return any(_get(attn, a) is not None for a in ("kv_a_proj_with_mqa", "kv_lora_rank", "kv_b_proj")) and _get(
        attn, "v_proj"
    ) is None


def _is_recurrent_module(mod: Any) -> bool:
    if mod is None:
        return False
    cname = type(mod).__name__.lower()
    return any(tok in cname for tok in _RECURRENT_CLASS_TOKENS)


def _is_sliding_attention(layer: Any, attn: Optional[Any]) -> bool:
    for holder in (layer, attn):
        if holder is None:
            continue
        if _get(holder, "use_sliding") is True or _get(holder, "is_sliding") is True:
            return True
        if _get(holder, "is_global") is False and attn is not None and _find_recurrent(layer) is None:
            return True
    if attn is not None:
        for a in ("sliding_window", "window_size"):
            v = _get(attn, a)
            if isinstance(v, int) and not isinstance(v, bool) and v > 0:
                return True
    return False


def _moe_info(layer: Any) -> tuple[bool, Optional[int], Optional[int], bool]:
    """Return ``(is_moe, n_experts, experts_per_token, quantized_experts)`` for one decoder layer."""
    is_moe = False
    n_experts: Optional[int] = None
    top_k: Optional[int] = None
    quantized = False
    expert_list_idx: set[str] = set()
    for path, mod in _iter_modules(layer, max_depth=4):
        names = _class_names(mod)
        segs = path.split(".")
        leaf = segs[-1]
        in_expert_list = len(segs) >= 2 and segs[-2] in _MOE_ATTR_NAMES and leaf.isdigit()
        if in_expert_list:
            expert_list_idx.add(".".join(segs[:-1]) + ":" + leaf)
        attr_hit = leaf in _MOE_ATTR_NAMES or in_expert_list
        moe_node = bool(names & _MOE_CLASS_NAMES) or attr_hit
        if moe_node:
            is_moe = True
        if names & _EXPERT_STACK_CLASS_NAMES:
            if "QuantizedSwitchLinear" in names:
                quantized = True
            if n_experts is None:
                n_experts = _int_attr(mod, ("num_experts",)) or _shape0(_get(mod, "weight"))
        if n_experts is None and not in_expert_list and (moe_node or leaf in _MOE_BLOCK_NAMES):
            n_experts = _int_attr(mod, _NEXPERT_ATTRS)
        # Restrict top-k discovery to the MoE block level (never deep inside experts / attention).
        if top_k is None and len(segs) <= 2 and not in_expert_list and (moe_node or leaf in _MOE_BLOCK_NAMES):
            top_k = _int_attr(mod, _TOPK_ATTRS)
    if not is_moe:
        return False, None, None, False
    if n_experts is None and expert_list_idx:
        n_experts = len(expert_list_idx)
    return True, n_experts, top_k, quantized


def _resolve_reference_cache(model: Any, cache: Optional[Sequence[Any]]) -> tuple[Optional[list[Any]], str]:
    if cache is not None:
        return list(cache), "provided"
    candidates = (
        ("model.make_cache", _get(model, "make_cache")),
        ("language_model.make_cache", _get(_get(model, "language_model"), "make_cache")),
        ("inner.make_cache", _get(_get(model, "model"), "make_cache")),
    )
    for label, make_cache in candidates:
        if callable(make_cache):
            try:
                return list(make_cache()), label
            except Exception as exc:  # pragma: no cover - defensive against exotic models
                _LOG.warning("%s() failed (%s); falling back to layer heuristics", label, exc)
                return None, f"make_cache_failed:{type(exc).__name__}"
    return None, "default_kvcache"


def _mlx_lm_default_cache(model: Any) -> Optional[list[Any]]:
    """mlx-lm's own default prompt cache (one ``KVCache`` per layer) or ``None`` when mlx-lm is absent."""
    try:
        from mlx_lm.models.cache import make_prompt_cache  # lazy optional dependency
    except Exception:
        return None
    if not find_decoder_layers(model) and _get(model, "make_cache") is None:
        return None
    try:
        return list(make_prompt_cache(model))
    except Exception as exc:  # pragma: no cover - exotic wrappers without top-level .layers
        _LOG.warning("mlx_lm make_prompt_cache failed (%s)", exc)
        return None


def _architecture_label(layers: Sequence[LayerPlan]) -> str:
    if not layers:
        return "empty"
    is_moe = any(lp.is_moe for lp in layers)
    is_hybrid = any(lp.attention not in ("full", "fermat", "none", "unknown") for lp in layers)
    if is_moe and is_hybrid:
        return "hybrid-moe"
    if is_hybrid:
        return "hybrid"
    if is_moe:
        return "moe"
    return "dense"


# --------------------------------------------------------------------------------------------------
# Public API: inspection
# --------------------------------------------------------------------------------------------------


def inspect_mlx_model(
    model: Any,
    cache: Optional[Sequence[Any]] = None,
    *,
    v_quant_mode: str = "affine",
) -> FermatPluginReport:
    """Classify every decoder layer and decide which KV caches Fermat can compress.

    Resolution order for each layer's attention kind: (1) the reference cache entry (``cache`` argument
    or ``model.make_cache()``), (2) ``layer_types`` config lists, (3) structural layer attributes
    (``self_attn`` / ``linear_attn`` / ``mixer`` / ``use_sliding`` / ``sliding_window``). Only layers that
    resolve to ``"full"`` attention with standard per-head K/V projections are marked ``"fermat_kv"``.

    Args:
        model: An ``mlx-lm`` model (or any module tree exposing ``.layers`` / ``.model.layers``).
        cache: Optional reference prompt cache (e.g. from ``mlx_lm.models.cache.make_prompt_cache``).
        v_quant_mode: Planned Value quantizer (``"rht_lm"`` additionally requires ``head_dim in (64, 128)``).

    Returns:
        :class:`FermatPluginReport` (weights are never read or modified).
    """
    layers = find_decoder_layers(model)
    ref_cache, cache_source = _resolve_reference_cache(model, cache)
    layer_types = _layer_types(model)
    warnings: list[str] = []
    if not layers and ref_cache is None:
        warnings.append("no decoder layers found (expected .layers or .model.layers)")

    n = len(ref_cache) if ref_cache is not None else len(layers)
    aligned = ref_cache is None or len(ref_cache) == len(layers)
    if ref_cache is not None and layers and not aligned:
        warnings.append(
            f"cache length ({len(ref_cache)}) != decoder layers ({len(layers)}); classifying by cache objects only"
        )
    if layer_types is not None and len(layer_types) != n:
        layer_types = None

    plans: list[LayerPlan] = []
    for i in range(n):
        layer = layers[i] if (aligned and i < len(layers)) else None
        entry = ref_cache[i] if ref_cache is not None else None
        cache_type = type(entry).__name__ if ref_cache is not None else ""
        attn = _find_attention(layer) if layer is not None else None

        # 1) cache object, 2) layer_types, 3) structure
        if ref_cache is not None:
            kind = classify_cache_entry(entry)
            if kind == "unknown" and entry is not None:
                warnings.append(f"layer {i}: unknown cache type {cache_type!r} left untouched")
        elif layer_types is not None:
            kind = _LAYER_TYPE_KIND.get(layer_types[i].lower(), "unknown")
        elif layer is None:
            kind = "unknown"
        elif _get(layer, "is_linear") is True or _get(layer, "is_attention_layer") is False:
            kind = "recurrent"
        elif isinstance(_get(layer, "layer_type"), str) and _get(layer, "layer_type").lower() in _LAYER_TYPE_KIND:
            kind = _LAYER_TYPE_KIND[_get(layer, "layer_type").lower()]
        elif _is_recurrent_module(attn) or (attn is None and _find_recurrent(layer) is not None):
            kind = "recurrent"
        elif attn is None:
            kind = "none"
        elif _is_sliding_attention(layer, attn):
            kind = "sliding"
        else:
            kind = "full"

        is_moe, n_exp, top_k, q_exp = _moe_info(layer) if layer is not None else (False, None, None, False)
        head_dim = _attention_head_dim(attn) if attn is not None else None
        plan = LayerPlan(
            index=i,
            attention=kind,
            cache_type=cache_type,
            is_moe=is_moe,
            n_experts=n_exp,
            experts_per_token=top_k,
            quantized_experts=q_exp,
            head_dim=head_dim,
        )

        if kind == "full":
            if attn is not None and _is_mla(attn):
                plan.reason = "mla_latent_kv"
            elif head_dim is not None and head_dim % 64 != 0:
                plan.reason = f"head_dim_{head_dim}_not_multiple_of_64"
            elif v_quant_mode == "rht_lm" and head_dim is not None and head_dim not in (64, 128):
                plan.reason = f"rht_lm_requires_head_dim_64_or_128_got_{head_dim}"
            else:
                plan.action = "fermat_kv"
                plan.reason = "full_attention" if head_dim is not None else "full_attention_head_dim_unverified"
        elif kind == "fermat":
            plan.reason = "already_fermat"
        elif kind == "sliding":
            plan.reason = "sliding_window_bounded"
        elif kind == "recurrent":
            plan.reason = "recurrent_state_untouched"
        elif kind == "chunked":
            plan.reason = "chunked_attention_untouched"
        elif kind == "none":
            plan.reason = "no_attention"
        else:
            plan.reason = f"{kind}_untouched"
        plans.append(plan)

    return FermatPluginReport(
        model_type=_model_type(model),
        architecture=_architecture_label(plans),
        n_layers=n,
        layers=plans,
        kv_config={"reference_cache": cache_source},
        warnings=warnings,
    )


# --------------------------------------------------------------------------------------------------
# Public API: KV attachment
# --------------------------------------------------------------------------------------------------


def _default_fermat_cache_factory(layer_index: int, kwargs: Mapping[str, Any]) -> Any:
    del layer_index
    from fermat.kv_quant import FermatKIVICache  # lazy: imports mlx

    return FermatKIVICache(**dict(kwargs))


def _kvtuner_layer_caches(
    model: Any,
    *,
    preset: str,
    sensitivities: Optional[Sequence[float]],
    calibration_tokens: Optional[Any] = None,
    ref_cache: Optional[Sequence[Any]] = None,
    sink_tokens: int,
) -> list[Any]:
    from fermat.kv_quant import make_kvtuner_prompt_cache  # lazy: imports mlx

    return list(
        make_kvtuner_prompt_cache(
            model,
            preset=preset,
            sensitivities=sensitivities,
            calibration_tokens=calibration_tokens,
            ref_cache=ref_cache,
            sink_tokens=sink_tokens,
            attach_fused_decode=False,
        )
    )


def _fused_decode_blocker(attn: Any, head_dim: Optional[int]) -> Optional[str]:
    """Return why ``kv_quant``'s fused L_q=1 decode patch is unsafe for ``attn`` (``None`` when safe).

    The patch re-implements the standard ``q/k/v_proj -> reshape -> [per-head q/k norm] -> [RoPE]`` path
    (including ``out_proj`` / ``q_layernorm`` / ``k_layernorm`` as in LFM2 and NoPE as in Granite-4.0-h),
    so anything else (pre-reshape full-width q/k norms as in OLMoE, gated queries as in Qwen3-Next,
    attention sinks as in gpt-oss, logit soft-capping ...) must keep the stock mlx-lm forward.
    """
    required = ("q_proj", "k_proj", "v_proj", "n_heads", "n_kv_heads", "scale")
    missing = [a for a in required if _get(attn, a) is None]
    if missing:
        return f"missing_{missing[0]}"
    if _get(attn, "o_proj") is None and _get(attn, "out_proj") is None:
        return "missing_o_proj"
    if head_dim not in (64, 128):
        return f"head_dim_{head_dim}"
    for a in ("sinks", "attn_logit_softcapping", "logit_softcap", "softcap", "q_gate", "g_proj", "output_gate"):
        if _get(attn, a) is not None:
            return f"nonstandard_{a}"
    for norm_name in ("q_norm", "k_norm", "q_layernorm", "k_layernorm"):
        norm = _get(attn, norm_name)
        if norm is None:
            continue
        width = _shape0(_get(norm, "weight"))
        if width is None or width != head_dim:
            return f"{norm_name}_not_per_head"
    n_heads = _int_attr(attn, ("n_heads",))
    q_out = _shape0(_get(_get(attn, "q_proj"), "weight"))
    if n_heads and q_out and q_out != n_heads * int(head_dim):
        return "q_proj_width_mismatch"
    return None


def _patch_fused_decode(attn_modules: Sequence[Any]) -> int:
    from fermat.kv_quant import _patch_kivi_fused_decode  # lazy: imports mlx

    patched = 0
    for attn in attn_modules:
        before = getattr(type(attn), "_fermat_kivi_patched", False)
        _patch_kivi_fused_decode(attn)
        if not before and getattr(type(attn), "_fermat_kivi_patched", False):
            patched += 1
    return patched


def attach_fermat_kv(
    model: Any,
    *,
    cache: Optional[Sequence[Any]] = None,
    bits: int = 4,
    k_group_size: int = 64,
    k_outlier_ratio: Optional[float] = None,
    sink_tokens: int = 4,
    k_salient_metric: str = "var",
    k_hi_crest_limit: Optional[float] = 6.5,
    v_group_size: Optional[int] = None,
    v_bits: Optional[int] = None,
    v_quant_mode: str = "affine",
    preset: Optional[str] = None,
    sensitivities: Optional[Sequence[float]] = None,
    calibration_tokens: Optional[Any] = None,
    attach_fused_decode: bool = True,
    cache_factory: Optional[Callable[[int, Mapping[str, Any]], Any]] = None,
) -> tuple[list[Any], FermatPluginReport]:
    """Build an ``mlx-lm`` prompt cache whose full-attention layers use compressed Fermat KIVI storage.

    Defaults mirror :func:`fermat.kv_quant.make_kivi_prompt_cache` (4-bit Keys, 4 attention sinks,
    ``"var"`` salience, crest guard ``6.5``). Non-full-attention entries of the reference cache
    (``RotatingKVCache``, ``ArraysCache`` / ``MambaCache`` recurrent state, ``ChunkedKVCache``,
    ``CacheList``, MLA latents) are passed through **unchanged**, so hybrid and sparse-MoE models
    (``SwitchGLU`` experts: OLMoE, Qwen3-MoE, gpt-oss, Ling/Bailing ...) keep their exact semantics.

    Args:
        model: ``mlx-lm`` model.
        cache: Optional reference prompt cache; defaults to ``model.make_cache()`` or one ``KVCache`` per layer.
        bits, k_group_size, k_outlier_ratio, sink_tokens, k_salient_metric, k_hi_crest_limit,
        v_group_size, v_bits, v_quant_mode: Forwarded 1:1 to :class:`fermat.kv_quant.FermatKIVICache`.
        preset: Optional KVTuner preset (``"balanced_3_16b"``, ``"ultra_1_85b"``, ``"ultra_1_81b"``,
            ``"high_3_48b"``) for sensitivity-aware per-layer bit allocation via
            :func:`fermat.kv_quant.make_kvtuner_prompt_cache` (requires cache/layer alignment).
        sensitivities: Optional per-layer KVTuner sensitivities (length = number of decoder layers).
        attach_fused_decode: Patch compressed layers' attention classes for zero-materialization
            ``L_q == 1`` Metal decode (falls through to the stock path for every other cache type).
        cache_factory: Optional ``(layer_index, kwargs) -> cache`` constructor override.

    Returns:
        ``(prompt_cache, report)`` — pass ``prompt_cache`` as ``prompt_cache=`` to ``mlx_lm.generate`` /
        ``stream_generate``.
    """
    kv_kwargs: dict[str, Any] = {
        "bits": int(bits),
        "k_group_size": int(k_group_size),
        "k_outlier_ratio": k_outlier_ratio,
        "sink_tokens": int(sink_tokens),
        "k_salient_metric": str(k_salient_metric),
        "k_hi_crest_limit": k_hi_crest_limit,
        "v_group_size": v_group_size,
        "v_bits": v_bits,
        "v_quant_mode": str(v_quant_mode),
    }
    unknown = set(kv_kwargs) - set(_FERMAT_KV_KWARGS)
    if unknown:  # pragma: no cover - internal consistency guard
        raise TypeError(f"unsupported FermatKIVICache kwargs: {sorted(unknown)}")
    if preset is not None and preset not in _KVTUNER_PRESETS:
        raise ValueError(f"Unknown KVTuner preset {preset!r}; expected one of {_KVTUNER_PRESETS}")

    ref_cache, cache_source = _resolve_reference_cache(model, cache)
    if ref_cache is None:
        # Plain decoder without make_cache(): mirror mlx-lm's default (one KVCache per decoder layer).
        ref_cache = _mlx_lm_default_cache(model)
        cache_source = "mlx_lm.make_prompt_cache" if ref_cache is not None else cache_source
    report = inspect_mlx_model(model, ref_cache, v_quant_mode=v_quant_mode)
    report.kv_config["reference_cache"] = cache_source
    layers = find_decoder_layers(model)
    if ref_cache is None:
        ref_cache = [None] * report.n_layers
        kept = [lp.index for lp in report.layers if lp.action != "fermat_kv"]
        if kept:
            raise RuntimeError(
                "mlx-lm is unavailable to build stock caches for non-compressed layers "
                f"{kept[:8]}; pass cache=mlx_lm.models.cache.make_prompt_cache(model)"
            )

    tuned: Optional[list[Any]] = None
    if preset is not None:
        if cache_factory is not None:
            raise ValueError("preset and cache_factory are mutually exclusive")
        if len(layers) != len(ref_cache):
            raise ValueError("KVTuner presets require one cache entry per decoder layer")
        tuned = _kvtuner_layer_caches(
            model,
            preset=preset,
            sensitivities=sensitivities,
            calibration_tokens=calibration_tokens,
            ref_cache=ref_cache,
            sink_tokens=int(sink_tokens),
        )

    factory = cache_factory or _default_fermat_cache_factory
    out: list[Any] = []
    fused_targets: list[Any] = []
    for plan, entry in zip(report.layers, ref_cache):
        if plan.action != "fermat_kv":
            out.append(entry)
            continue
        if tuned is not None:
            chosen = tuned[plan.index]
            out.append(chosen)
            if (
                plan.head_dim is not None
                and plan.head_dim not in (64, 128)
                and getattr(chosen, "v_quant_mode", None) == "affine"
            ):
                msg = (
                    f"KVTuner preset {preset!r} adapted head_dim={plan.head_dim} layers to "
                    f"v_quant_mode='affine' (v_bits={getattr(chosen, 'v_bits', 2)})"
                )
                if msg not in report.warnings:
                    report.warnings.append(msg)
        else:
            out.append(factory(plan.index, kv_kwargs))
        if plan.index < len(layers) and len(layers) == len(ref_cache):
            attn = _find_attention(layers[plan.index])
            if attn is not None:
                blocker = _fused_decode_blocker(attn, plan.head_dim)
                plan.fused_decode = attach_fused_decode and blocker is None
                if blocker is None:
                    fused_targets.append(attn)
                elif attach_fused_decode:
                    msg = f"fused decode skipped for {type(attn).__name__}: {blocker} (stock mlx-lm attention path kept)"
                    if msg not in report.warnings:
                        report.warnings.append(msg)

    patched = 0
    if attach_fused_decode and fused_targets:
        try:
            patched = _patch_fused_decode(fused_targets)
        except Exception as exc:  # pragma: no cover - fused decode is an optimization, never required
            for lp in report.layers:
                lp.fused_decode = False
            report.warnings.append(f"fused decode patch skipped: {type(exc).__name__}: {exc}")

    report.kv_config.update(
        {k: v for k, v in kv_kwargs.items()},
        preset=preset,
        fused_decode_classes_patched=patched,
        n_fermat_kv=report.n_fermat_kv,
    )
    _LOG.info("attach_fermat_kv: %s", report.summary())
    return out, report


# --------------------------------------------------------------------------------------------------
# Public API: linear wrapping
# --------------------------------------------------------------------------------------------------


def _default_linear_factory(
    mode: str, module: Any, *, bits: int, group_size: int, seed: int
) -> Any:
    if mode == "register":
        from fermat.structured import FermatRegisterQuantLinear  # lazy: imports mlx

        return FermatRegisterQuantLinear.wrap_existing(module)
    from fermat.structured import HadamardQuantLinear  # lazy: imports mlx

    return HadamardQuantLinear.from_linear(
        module.weight,
        _get(module, "bias"),
        bits=bits,
        group_size=group_size,
        seed=seed,
    )


def _is_router_path(path: str, parent_is_moe: bool) -> bool:
    parts = path.split(".")
    leaf = parts[-1]
    router_names = {"router", "gate", "shared_expert_gate", "e_score_correction", "router_gate", "moe_gate"}
    if leaf in router_names or leaf.endswith("_router"):
        return parent_is_moe or leaf != "gate"
    if parent_is_moe and any(seg in router_names or seg.endswith("_router") for seg in parts[:-1]):
        return True
    return False


def wrap_linear_with_fermat(
    model: Any,
    *,
    mode: Literal["register", "hadamard"] = "register",
    bits: int = 4,
    group_size: int = 64,
    seed: int = 0,
    skip_patterns: Sequence[str] = DEFAULT_LINEAR_SKIP_PATTERNS,
    include: Optional[Callable[[str, Any], bool]] = None,
    linear_factory: Optional[Callable[..., Any]] = None,
    report: Optional[FermatPluginReport] = None,
) -> FermatPluginReport:
    """Replace eligible projections in-place with Fermat runtime linears.

    Modes:
        - ``"register"``: wrap existing ``nn.QuantizedLinear`` (mlx-community 2/3/4/8-bit checkpoints) with
          :class:`fermat.structured.FermatRegisterQuantLinear` (identical weights; 2/3-bit M<=8 GEMV routes
          through Fermat register kernels, everything else falls through to ``mx.quantized_matmul``).
        - ``"hadamard"``: re-quantize dense ``nn.Linear`` with round-to-nearest randomized-Hadamard
          :class:`fermat.structured.HadamardQuantLinear` (``bits`` / ``group_size``). No calibration or training.

    Never touched: MoE expert stacks (``SwitchGLU`` / ``SwitchMLP`` / ``SwitchLinear`` /
    ``QuantizedSwitchLinear``), MoE router gates, embeddings and the LM head (``skip_patterns``).
    Shared (always-on) experts are ordinary linears and are eligible.

    Returns:
        The (possibly provided) :class:`FermatPluginReport` with ``report.linear`` populated.
    """
    if mode not in ("register", "hadamard"):
        raise ValueError(f"mode must be 'register' or 'hadamard', got {mode!r}")
    if mode == "hadamard" and bits not in (2, 3, 4):
        raise ValueError(f"hadamard mode supports bits in (2, 3, 4), got {bits}")
    if group_size not in (32, 64, 128):
        raise ValueError(f"group_size must be in (32, 64, 128), got {group_size}")
    stats = LinearWrapStats(mode=mode)
    factory = linear_factory or _default_linear_factory
    target_name = "QuantizedLinear" if mode == "register" else "Linear"
    skip_pats = tuple(skip_patterns)

    seen: set[int] = set()

    def _visit(node: Any, path: str, parent_is_moe: bool, depth: int) -> None:
        if depth > 64:
            return
        for name, child, setter in list(_named_children(node)):
            if id(child) in seen:
                continue
            seen.add(id(child))
            cpath = f"{path}.{name}" if path else name
            names = _class_names(child)
            if names & _MOE_CLASS_NAMES or (parent_is_moe and name.split(".", 1)[0] == "experts"):
                stats.skipped_moe_experts += 1
                continue  # never descend into routed expert stacks / per-expert module lists
            is_moe_block = parent_is_moe or any(
                _get(child, a) is not None and not _is_leaf_value(_get(child, a)) for a in _MOE_ATTR_NAMES
            )
            if "FermatRegisterQuantLinear" in names or "HadamardQuantLinear" in names:
                stats.already_fermat += 1
                continue
            is_target = target_name in names and (mode == "register" or "QuantizedLinear" not in names)
            if is_target:
                leaf_lower = cpath.lower()
                if _is_router_path(cpath, parent_is_moe or is_moe_block):
                    stats.skipped_router += 1
                    continue
                if any(p in leaf_lower for p in skip_pats):
                    stats.skipped_pattern += 1
                    continue
                if include is not None and not include(cpath, child):
                    stats.skipped_filter += 1
                    continue
                try:
                    new = factory(mode, child, bits=bits, group_size=group_size, seed=seed)
                except Exception as exc:
                    stats.failed += 1
                    _LOG.warning("wrap_linear_with_fermat: %s failed (%s: %s)", cpath, type(exc).__name__, exc)
                    continue
                setter(new)
                stats.wrapped += 1
                stats.wrapped_paths.append(cpath)
                continue
            _visit(child, cpath, is_moe_block, depth + 1)

    _visit(model, "", False, 0)

    if report is None:
        report = inspect_mlx_model(model)
    report.linear = stats
    _LOG.info("wrap_linear_with_fermat: %s", report.summary())
    return report


# --------------------------------------------------------------------------------------------------
# Telemetry helpers
# --------------------------------------------------------------------------------------------------


def kv_cache_nbytes(cache: Sequence[Any]) -> dict[str, int]:
    """Return active KV bytes split into ``{"fermat", "other", "total"}`` across a prompt cache."""
    fermat_b = 0
    other_b = 0
    for entry in cache:
        if entry is None:
            continue
        try:
            nb = getattr(entry, "nbytes")
            nb = nb() if callable(nb) else nb
            nb = int(nb or 0)
        except Exception:
            nb = 0
        if classify_cache_entry(entry) == "fermat":
            fermat_b += nb
        else:
            other_b += nb
    return {"fermat": fermat_b, "other": other_b, "total": fermat_b + other_b}
