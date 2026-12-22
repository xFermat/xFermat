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

from collections import OrderedDict, deque
from concurrent.futures import Future
from dataclasses import asdict, dataclass, field
import inspect
import logging
import tempfile
import threading
from typing import Any, Callable, Iterator, Literal, Mapping, Optional, Sequence

__all__ = [
    "ContinuousBatchEngine",
    "FermatPluginReport",
    "LayerPlan",
    "LinearWrapStats",
    "MultiDocChainedScheduler",
    "RadixPrefixKVTree",
    "RadixPrefixNode",
    "ScheduledClientResult",
    "SharedPrefixSlotScheduler",
    "attach_fermat_kv",
    "attach_fermat_moe_streaming",
    "classify_cache_entry",
    "estimate_radix_kv_memory",
    "find_decoder_layers",
    "inspect_mlx_model",
    "kv_cache_nbytes",
    "make_chained_prefix_cache",
    "make_shared_prefix_cache",
    "prefill_prefix_segment",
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
    "SharedPrefixKVCache": "fermat",
    "ChainedPrefixKVCache": "fermat",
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

_MOE_CLASS_NAMES = frozenset({"SwitchGLU", "SwitchMLP", "SwitchLinear", "QuantizedSwitchLinear", "StreamingSwitchGLU"})
_EXPERT_STACK_CLASS_NAMES = frozenset({"SwitchLinear", "QuantizedSwitchLinear", "StreamingSwitchGLU"})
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
    # Fermat KIVI / SharedPrefix adapter
    if (
        "ChainedPrefixKVCache" in names
        or "SharedPrefixKVCache" in names
        or "FermatKIVICache" in names
        or (hasattr(entry, "kivi_bits") and (hasattr(entry, "_kivi") or hasattr(entry, "_prefix_core")))
    ):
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
            if "QuantizedSwitchLinear" in names or "StreamingSwitchGLU" in names:
                quantized = True
            if n_experts is None:
                n_experts = _int_attr(mod, ("num_experts",)) or _shape0(_get(mod, "weight"))
        if n_experts is None and not in_expert_list and (moe_node or leaf in _MOE_BLOCK_NAMES):
            n_experts = _int_attr(mod, _NEXPERT_ATTRS)
        # Restrict top-k discovery to the MoE block level (never deep inside experts / attention).
        if top_k is None and len(segs) <= 2 and not in_expert_list and (moe_node or leaf in _MOE_BLOCK_NAMES):
            top_k = _int_attr(mod, _TOPK_ATTRS)
    for blk_attr in _MOE_BLOCK_NAMES:
        blk = _get(layer, blk_attr)
        if blk is None:
            continue
        sw = _get(blk, "switch_mlp")
        if sw is not None and bool(_class_names(sw) & _MOE_CLASS_NAMES):
            is_moe = True
            if "StreamingSwitchGLU" in _class_names(sw) or "QuantizedSwitchLinear" in _class_names(sw):
                quantized = True
            if n_experts is None:
                n_experts = _int_attr(sw, ("num_experts",)) or _int_attr(blk, _NEXPERT_ATTRS)
            if top_k is None:
                top_k = _int_attr(blk, _TOPK_ATTRS) or _int_attr(sw, _TOPK_ATTRS)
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

    The patch supports standard ``q/k/v_proj -> [pre-reshape full-width or post-reshape per-head q/k norm] -> [RoPE]``,
    including ``out_proj`` / ``q_layernorm`` / ``k_layernorm`` (LFM2 / LFM2-MoE), full-hidden pre-reshape
    ``q_norm`` / ``k_norm`` (OLMoE / OLMo2), and NoPE ``rope=None`` (Granite-4.0-h). Anything else (2D norms
    as in Cohere, gated queries as in Qwen3-Next, per-head attention gates as in AFMoE, attention sinks as in
    gpt-oss, logit soft-capping ...) keeps the stock mlx-lm forward.
    """
    required = ("q_proj", "k_proj", "v_proj", "n_heads", "n_kv_heads", "scale")
    missing = [a for a in required if _get(attn, a) is None]
    if missing:
        return f"missing_{missing[0]}"
    if _get(attn, "o_proj") is None and _get(attn, "out_proj") is None:
        return "missing_o_proj"
    if head_dim not in (64, 128):
        return f"head_dim_{head_dim}"
    if _get(attn, "use_rope") is False and _get(attn, "rope") is not None:
        return "nonstandard_use_rope"
    for a in (
        "sinks",
        "attn_logit_softcapping",
        "logit_softcap",
        "softcap",
        "q_gate",
        "g_proj",
        "gate_proj",
        "output_gate",
        "use_qk_norm",
        "qk_layernorm",
    ):
        if _get(attn, a) is not None:
            return f"nonstandard_{a}"
    n_heads = _int_attr(attn, ("n_heads",))
    n_kv_heads = _int_attr(attn, ("n_kv_heads",))
    for norm_name in ("q_norm", "k_norm", "q_layernorm", "k_layernorm"):
        norm = _get(attn, norm_name)
        if norm is None:
            continue
        w = _get(norm, "weight")
        w_shape = getattr(w, "shape", None) if w is not None else None
        width = _shape0(w)
        is_q = norm_name.startswith("q_")
        exp_heads = n_heads if is_q else n_kv_heads
        if not (isinstance(w_shape, tuple) and len(w_shape) == 1) or width is None:
            return f"{norm_name}_not_per_head"
        if width != head_dim and not (exp_heads and width == int(exp_heads) * int(head_dim)):
            return f"{norm_name}_not_per_head"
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


def attach_fermat_moe_streaming(
    model_or_dir: Any,
    **kwargs: Any,
) -> Any:
    """Convert routed experts to ``.fermat-moe`` and attach Metal ``StreamingSwitchGLU`` + Fermat KIVI KV.

    Lazily delegates to :func:`fermat.moe_stream.convert_and_attach_moe_streaming` so ``mlx``
    stays uninitialized until explicitly invoked.
    """
    from fermat.moe_stream import convert_and_attach_moe_streaming

    return convert_and_attach_moe_streaming(model_or_dir, **kwargs)


def _replicate_state_for_batch(state: Any, batch_size: int) -> Any:
    """Replicate batch-1 array entries inside an ``mlx-lm`` cache state along axis 0."""
    if state is None or isinstance(state, (bool, int, float, str)):
        return state
    if isinstance(state, list):
        return [_replicate_state_for_batch(item, batch_size) for item in state]
    if isinstance(state, tuple):
        return tuple(_replicate_state_for_batch(item, batch_size) for item in state)
    if _is_array_like(state):
        import mlx.core as mx  # lazy

        arr = state if isinstance(state, mx.array) else mx.array(state)
        if arr.ndim >= 1 and int(arr.shape[0]) == 1:
            return mx.repeat(arr, batch_size, axis=0) if batch_size > 1 else mx.array(arr)
        return mx.array(arr)
    raise TypeError(f"Unsupported state element {type(state).__name__} while batching cache")


def _clone_stock_cache_for_batch(entry: Any, batch_size: int) -> Any:
    """Clone a stock ``mlx-lm`` hybrid/sliding cache entry for an independent batch of size ``B``."""
    import copy

    cls = type(entry)
    cls_name = cls.__name__
    if cls_name == "CacheList":
        sub_state = getattr(entry, "state", None)
        if isinstance(sub_state, (list, tuple)) and hasattr(cls, "from_state"):
            # CacheList.state yields [(sub.state, sub_cls_name), ...]
            new_sub_states = [(_replicate_state_for_batch(st, batch_size), cname) for st, cname in sub_state]
            obj = cls.from_state(new_sub_states)
            meta = getattr(entry, "meta_state", None)
            if isinstance(meta, (list, tuple)) and meta:
                try:
                    obj.meta_state = tuple(str(m) for m in meta)
                except AttributeError:
                    pass
            return obj
    if hasattr(entry, "state") and hasattr(cls, "from_state"):
        rep = _replicate_state_for_batch(entry.state, batch_size)
        obj = cls.from_state(rep)
        meta = getattr(entry, "meta_state", None)
        if isinstance(meta, (list, tuple)) and meta:
            try:
                obj.meta_state = tuple(str(m) for m in meta)
            except AttributeError:
                pass
        return obj
    return copy.deepcopy(entry)


def _resolve_batch_and_lp(
    batch_size: Optional[int], left_padding: Optional[Sequence[int]]
) -> tuple[int, Optional[list[int]]]:
    lp_list: Optional[list[int]] = None
    if left_padding is not None:
        lp_list = [int(v) for v in left_padding]
        if len(lp_list) == 0:
            raise ValueError("left_padding cannot be empty")
    if batch_size is None:
        B = len(lp_list) if lp_list is not None else 1
    else:
        B = int(batch_size)
        if B < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if lp_list is not None and len(lp_list) != B:
            raise ValueError(f"left_padding length ({len(lp_list)}) must match batch_size ({B})")
    return B, lp_list


def _patch_shared_layers_if_needed(model: Optional[Any], out: Sequence[Any], attach_fused_decode: bool) -> None:
    if model is None or not attach_fused_decode:
        return
    from fermat.kv_quant import SharedPrefixKVCache  # lazy

    layers = find_decoder_layers(model)
    fused_targets: list[Any] = []
    for idx, entry in enumerate(out):
        if isinstance(entry, SharedPrefixKVCache) and idx < len(layers):
            attn = _find_attention(layers[idx])
            if attn is not None and _fused_decode_blocker(attn, _attention_head_dim(attn)) is None:
                fused_targets.append(attn)
    if fused_targets:
        _patch_fused_decode(fused_targets)


def _batch_stock_entry(entry: Any, batch_size: int, lp_list: Optional[list[int]]) -> Any:
    if entry is None:
        return None
    cloned = _clone_stock_cache_for_batch(entry, batch_size)
    if lp_list is not None and any(v != 0 for v in lp_list):
        cname = _class_names(cloned)
        if "KVCache" in cname and hasattr(cloned, "merge"):
            cloned = cloned.merge([cloned]) if batch_size == 1 else cloned
        if (
            "BatchKVCache" in _class_names(cloned) or "BatchRotatingKVCache" in _class_names(cloned)
        ) and hasattr(cloned, "prepare"):
            cloned.prepare(left_padding=lp_list)
    return cloned


def make_shared_prefix_cache(
    prefix_cache: Sequence[Any],
    *,
    batch_size: Optional[int] = None,
    left_padding: Optional[Sequence[int]] = None,
    model: Optional[Any] = None,
    attach_fused_decode: bool = True,
    flush_residual: bool = False,
    backend: Optional[str] = None,
) -> list[Any]:
    """Wrap an immutable ``B=1`` prompt cache into a ``B``-batched shared-prefix request cache.

    Each full-attention Fermat layer (``FermatKIVICache`` / ``QuantizedKVCache`` /
    ``SharedPrefixKVCache`` / ``ChainedPrefixKVCache``) is wrapped pointing strictly to the shared
    read-only prefix segments in RAM (``1×`` prefix memory regardless of ``batch_size``), paired
    with an empty ``(B, H_kv, L_suffix, D)`` suffix cache. Non-Fermat hybrid layers
    (``ArraysCache``, ``RotatingKVCache``, ``CacheList``, ...) are independently replicated to
    ``batch_size`` so recurrent state stays isolated per client.
    """
    B, lp_list = _resolve_batch_and_lp(batch_size, left_padding)

    from fermat.kv_quant import ChainedPrefixKVCache, FermatKIVICache, QuantizedKVCache, SharedPrefixKVCache  # lazy

    out: list[Any] = []
    for entry in prefix_cache:
        if entry is None:
            out.append(None)
        elif isinstance(entry, ChainedPrefixKVCache):
            if flush_residual:
                for seg in entry.prefixes:
                    if hasattr(seg, "flush_residual"):
                        seg.flush_residual()
            eff_be = backend if backend is not None else getattr(entry, "_backend", "auto")
            out.append(ChainedPrefixKVCache(entry.prefixes, batch_size=B, left_padding=lp_list, backend=eff_be))
        elif isinstance(entry, SharedPrefixKVCache):
            if flush_residual and hasattr(entry.prefix, "flush_residual"):
                entry.prefix.flush_residual()
            eff_be = backend if backend is not None else getattr(entry, "_backend", "auto")
            out.append(SharedPrefixKVCache(entry.prefix, batch_size=B, left_padding=lp_list, backend=eff_be))
        elif isinstance(entry, (FermatKIVICache, QuantizedKVCache)):
            if flush_residual:
                entry.flush_residual()
            out.append(SharedPrefixKVCache(entry, batch_size=B, left_padding=lp_list, backend=(backend or "auto")))
        else:
            out.append(_batch_stock_entry(entry, B, lp_list))

    _patch_shared_layers_if_needed(model, out, attach_fused_decode)
    return out


def make_chained_prefix_cache(
    prefix_caches: Sequence[Sequence[Any]],
    *,
    batch_size: Optional[int] = None,
    left_padding: Optional[Sequence[int]] = None,
    model: Optional[Any] = None,
    attach_fused_decode: bool = True,
    flush_residual: bool = False,
    backend: Optional[str] = None,
) -> list[Any]:
    """Wrap multiple ordered immutable ``B=1`` prefix caches (e.g. ``[system_cache, doc_cache]``).

    On Fermat attention layers, segments are bound into a :class:`fermat.kv_quant.ChainedPrefixKVCache`
    that keeps every shared prefix segment strictly ``1×`` in unified memory and merges their outputs
    online via :func:`~fermat.kv_quant.merge_flash_lse` before the private ``(B, H_kv, L_suffix, D)``
    suffix. On non-Fermat recurrent/SWA hybrid layers, the latest cumulative prefix cache
    (``prefix_caches[-1]``) is independently replicated for each of the ``B`` clients.
    """
    segs = [list(s) for s in prefix_caches]
    if not segs:
        raise ValueError("make_chained_prefix_cache requires at least one prefix cache sequence")
    if len(segs) == 1:
        return make_shared_prefix_cache(
            segs[0],
            batch_size=batch_size,
            left_padding=left_padding,
            model=model,
            attach_fused_decode=attach_fused_decode,
            flush_residual=flush_residual,
            backend=backend,
        )
    n_layers = len(segs[0])
    if any(len(s) != n_layers for s in segs):
        raise ValueError("All prefix caches in make_chained_prefix_cache must have equal layer counts")

    B, lp_list = _resolve_batch_and_lp(batch_size, left_padding)
    from fermat.kv_quant import ChainedPrefixKVCache, FermatKIVICache, QuantizedKVCache, SharedPrefixKVCache  # lazy

    eff_be = backend or "auto"
    out: list[Any] = []
    for idx in range(n_layers):
        layer_entries = [s[idx] for s in segs]
        if all(e is None for e in layer_entries):
            out.append(None)
            continue
        kivi_segs: list[Any] = []
        is_kivi_layer = True
        for e in layer_entries:
            if isinstance(e, ChainedPrefixKVCache):
                for p in e.prefixes:
                    if flush_residual and hasattr(p, "flush_residual"):
                        p.flush_residual()
                    kivi_segs.append(p)
            elif isinstance(e, SharedPrefixKVCache):
                if flush_residual and hasattr(e.prefix, "flush_residual"):
                    e.prefix.flush_residual()
                kivi_segs.append(e.prefix)
            elif isinstance(e, (FermatKIVICache, QuantizedKVCache)):
                if flush_residual:
                    e.flush_residual()
                kivi_segs.append(e)
            else:
                is_kivi_layer = False
                break
        if is_kivi_layer and kivi_segs:
            out.append(ChainedPrefixKVCache(kivi_segs, batch_size=B, left_padding=lp_list, backend=eff_be))
        else:
            out.append(_batch_stock_entry(layer_entries[-1], B, lp_list))

    _patch_shared_layers_if_needed(model, out, attach_fused_decode)
    return out


def prefill_prefix_segment(
    model: Any,
    base_prefix_caches: Sequence[Sequence[Any]],
    segment_tokens: Sequence[int] | Any,
    *,
    chunk_size: int = 256,
    flush_residual: bool = True,
    attach_fused_decode: bool = True,
    backend: Optional[str] = None,
) -> list[Any]:
    """Prefill ``segment_tokens`` causally atop ``base_prefix_caches`` returning ONLY the new ``1×`` delta cache.

    ``base_prefix_caches`` remain completely untouched; attention layers return standalone delta
    ``FermatKIVICache`` / ``QuantizedKVCache`` caches storing only ``segment_tokens`` conditioned on
    all prior segments (while hybrid recurrent/SWA layers return updated cumulative state ready for
    :func:`make_chained_prefix_cache`).
    """
    import mlx.core as mx  # lazy
    from fermat.kv_quant import SharedPrefixKVCache, _extract_kv_cache_arrays, chunked_prefill_with_cache  # lazy

    if isinstance(segment_tokens, mx.array):
        seg_2d = segment_tokens.astype(mx.int32)
        if seg_2d.ndim == 1:
            seg_2d = seg_2d[None, :]
    else:
        seg_2d = mx.array([[int(t) for t in segment_tokens]], dtype=mx.int32)

    work = make_chained_prefix_cache(
        base_prefix_caches,
        batch_size=1,
        model=model,
        attach_fused_decode=attach_fused_decode,
        flush_residual=False,
        backend=backend,
    )
    _, work = chunked_prefill_with_cache(model, seg_2d, cache=work, chunk_size=int(chunk_size))
    delta: list[Any] = []
    for entry in work:
        if isinstance(entry, SharedPrefixKVCache):
            suf = entry.suffix
            if flush_residual and hasattr(suf, "flush_residual"):
                suf.flush_residual()
            delta.append(suf)
        else:
            delta.append(entry)
    arrs = _extract_kv_cache_arrays(delta)
    if arrs:
        mx.eval(*arrs)
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    return delta


@dataclass
class ScheduledClientResult:
    """Completion record emitted by :meth:`SharedPrefixSlotScheduler.retire_finished`."""

    request_id: str
    tokens: list[int]
    finish_reason: str
    prompt_suffix_len: int
    steps_decoded: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class _SlotState:
    request_id: str
    max_tokens: int
    eos_token_ids: set[int]
    prompt_suffix_len: int
    pending_token: int
    sampler: Optional[Callable[[Any], Any]] = None
    generated_tokens: list[int] = field(default_factory=list)
    steps_decoded: int = 0
    finished: bool = False
    finish_reason: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _extend_cache_entry(dst: Any, src: Any) -> Any:
    if dst is None:
        return None
    dname = type(dst).__name__
    sname = type(src).__name__
    if dname == "CacheList" and hasattr(dst, "caches") and hasattr(src, "caches"):
        dst.caches = tuple(_extend_cache_entry(dc, sc) for dc, sc in zip(dst.caches, src.caches))
        return dst
    if dname in ("KVCache", "RotatingKVCache") and hasattr(dst, "merge"):
        return dst.merge([dst, src])
    if dname in ("BatchKVCache", "BatchRotatingKVCache") and sname in ("KVCache", "RotatingKVCache") and hasattr(src, "merge"):
        src = src.merge([src])
    if hasattr(dst, "extend"):
        dst.extend(src)
        return dst
    raise TypeError(f"Cache layer of type {dname} does not support extend() in SharedPrefixSlotScheduler")


def _filter_cache_entry(entry: Any, idx_mx: Any) -> Any:
    if entry is None:
        return None
    if hasattr(entry, "filter"):
        entry.filter(idx_mx)
        return entry
    raise TypeError(f"Cache layer of type {type(entry).__name__} does not support filter() in SharedPrefixSlotScheduler")


def _clear_cache_slot(entry: Any, slot: int, *, zero_recurrent: bool = True) -> None:
    """Mask/zero batch row ``slot`` in-place while leaving surviving batch rows untouched."""
    if entry is None:
        return
    cname = type(entry).__name__
    if cname == "CacheList" and hasattr(entry, "caches"):
        for sub in entry.caches:
            _clear_cache_slot(sub, slot, zero_recurrent=zero_recurrent)
        return
    if hasattr(entry, "clear_slot"):
        entry.clear_slot(slot)
        return
    if cname == "ArraysCache" and hasattr(entry, "cache"):
        if zero_recurrent:
            import mlx.core as mx  # lazy

            for k, arr in enumerate(entry.cache):
                if arr is not None:
                    entry.cache[k][slot : slot + 1] = mx.zeros_like(arr[slot : slot + 1])
        return
    if cname in ("BatchKVCache", "BatchRotatingKVCache"):
        if getattr(entry, "keys", None) is None:
            return
        import mlx.core as mx  # lazy

        sz = int(entry.size()) if cname == "BatchRotatingKVCache" else int(entry._idx)
        lp_l = [int(v) for v in entry.left_padding.tolist()]
        off_l = [int(v) for v in entry.offset.tolist()]
        lp_l[slot] = sz
        off_l[slot] = 0
        entry.left_padding = mx.array(lp_l, dtype=entry.left_padding.dtype)
        entry.offset = mx.array(off_l, dtype=entry.offset.dtype)


def _write_cache_slot(dst: Any, slot: int, src: Any) -> Any:
    """Overwrite batch row ``slot`` of ``dst`` in-place from ``batch_size=1`` ``src``."""
    if dst is None:
        return None
    dname = type(dst).__name__
    sname = type(src).__name__
    if dname == "CacheList" and hasattr(dst, "caches") and hasattr(src, "caches"):
        dst.caches = tuple(_write_cache_slot(dc, slot, sc) for dc, sc in zip(dst.caches, src.caches))
        return dst
    if hasattr(dst, "write_slot"):
        dst.write_slot(slot, src)
        return dst
    if dname == "ArraysCache" and hasattr(dst, "cache") and hasattr(src, "cache"):
        import mlx.core as mx  # lazy

        b_tot = int(getattr(dst, "batch_size", 1))
        for k in range(len(dst.cache)):
            d_arr = dst.cache[k]
            s_arr = src.cache[k]
            if d_arr is None and s_arr is not None:
                d_arr = mx.zeros((b_tot, *s_arr.shape[1:]), dtype=s_arr.dtype)
                dst.cache[k] = d_arr
            if d_arr is not None and s_arr is not None:
                d_arr[slot : slot + 1] = s_arr
            elif d_arr is not None and s_arr is None:
                d_arr[slot : slot + 1] = mx.zeros_like(d_arr[slot : slot + 1])
        if getattr(dst, "lengths", None) is not None and getattr(src, "lengths", None) is not None:
            dst.lengths[slot : slot + 1] = src.lengths
        if getattr(dst, "left_padding", None) is not None and getattr(src, "left_padding", None) is not None:
            dst.left_padding[slot : slot + 1] = src.left_padding
        return dst
    if dname == "BatchKVCache":
        import mlx.core as mx  # lazy

        if sname == "KVCache" and hasattr(src, "merge"):
            src = src.merge([src])
        if getattr(src, "keys", None) is None or int(src._idx) == 0:
            _clear_cache_slot(dst, slot)
            return dst
        l_s = int(src._idx)
        lp_src = int(src.left_padding[0].item()) if hasattr(src, "left_padding") else 0
        l_valid = max(0, l_s - lp_src)
        k_v = src.keys[:, :, lp_src:l_s, :]
        v_v = src.values[:, :, lp_src:l_s, :]
        if getattr(dst, "keys", None) is None:
            B_tot = int(dst.left_padding.size)
            _, h_kv, _, dk = k_v.shape
            dv = int(v_v.shape[3])
            dst.keys = mx.zeros((B_tot, h_kv, max(1, l_valid), dk), dtype=k_v.dtype)
            dst.values = mx.zeros((B_tot, h_kv, max(1, l_valid), dv), dtype=v_v.dtype)
            dst._idx = l_valid
            dst.left_padding = mx.array([l_valid] * B_tot, dtype=dst.left_padding.dtype)
            dst.offset = mx.array([0] * B_tot, dtype=dst.offset.dtype)
        cur_idx = int(dst._idx)
        if l_valid > cur_idx:
            shift = l_valid - cur_idx
            pad_spec = [(0, 0), (0, 0), (shift, 0), (0, 0)]
            dst.keys = mx.pad(dst.keys[..., :cur_idx, :], pad_spec)
            dst.values = mx.pad(dst.values[..., :cur_idx, :], pad_spec)
            dst.left_padding = dst.left_padding + shift
            dst._idx = cur_idx + shift
            cur_idx = int(dst._idx)
        tp = cur_idx - l_valid
        if l_valid > 0:
            if tp > 0:
                dst.keys[slot : slot + 1, :, :tp, :] = mx.zeros_like(dst.keys[slot : slot + 1, :, :tp, :])
                dst.values[slot : slot + 1, :, :tp, :] = mx.zeros_like(dst.values[slot : slot + 1, :, :tp, :])
            dst.keys[slot : slot + 1, :, tp:cur_idx, :] = k_v
            dst.values[slot : slot + 1, :, tp:cur_idx, :] = v_v
        lp_l = [int(v) for v in dst.left_padding.tolist()]
        off_l = [int(v) for v in dst.offset.tolist()]
        lp_l[slot] = tp
        off_l[slot] = int(src.offset[0].item())
        dst.left_padding = mx.array(lp_l, dtype=dst.left_padding.dtype)
        dst.offset = mx.array(off_l, dtype=dst.offset.dtype)
        return dst
    if dname == "BatchRotatingKVCache":
        import mlx.core as mx  # lazy

        if sname == "RotatingKVCache" and hasattr(src, "merge"):
            src = src.merge([src])
        if getattr(src, "keys", None) is None or int(src.size()) == 0:
            _clear_cache_slot(dst, slot)
            return dst
        if hasattr(src, "_temporal_order"):
            src._temporal_order()
        if hasattr(dst, "_temporal_order"):
            dst._temporal_order()
        l_s = int(src._idx)
        lp_src = int(src.left_padding[0].item()) if hasattr(src, "left_padding") else 0
        l_valid = max(0, l_s - lp_src)
        k_v = src.keys[:, :, lp_src:l_s, :]
        v_v = src.values[:, :, lp_src:l_s, :]
        if getattr(dst, "keys", None) is None:
            B_tot = int(dst.left_padding.size)
            _, h_kv, _, dk = k_v.shape
            dv = int(v_v.shape[3])
            dst.keys = mx.zeros((B_tot, h_kv, max(1, l_valid), dk), dtype=k_v.dtype)
            dst.values = mx.zeros((B_tot, h_kv, max(1, l_valid), dv), dtype=v_v.dtype)
            dst._idx = l_valid
            dst._offset = int(src._offset)
            dst.left_padding = mx.array([l_valid] * B_tot, dtype=dst.left_padding.dtype)
            dst.offset = mx.array([0] * B_tot, dtype=dst.offset.dtype)
        cur_idx = int(dst._idx)
        if l_valid > cur_idx:
            shift = l_valid - cur_idx
            pad_spec = [(0, 0), (0, 0), (shift, 0), (0, 0)]
            dst.keys = mx.pad(dst.keys[..., :cur_idx, :], pad_spec)
            dst.values = mx.pad(dst.values[..., :cur_idx, :], pad_spec)
            dst.left_padding = dst.left_padding + shift
            dst._idx = cur_idx + shift
            dst._offset = max(int(dst._offset), int(src._offset))
            cur_idx = int(dst._idx)
        tp = cur_idx - l_valid
        if l_valid > 0:
            if tp > 0:
                dst.keys[slot : slot + 1, :, :tp, :] = mx.zeros_like(dst.keys[slot : slot + 1, :, :tp, :])
                dst.values[slot : slot + 1, :, :tp, :] = mx.zeros_like(dst.values[slot : slot + 1, :, :tp, :])
            dst.keys[slot : slot + 1, :, tp:cur_idx, :] = k_v
            dst.values[slot : slot + 1, :, tp:cur_idx, :] = v_v
        lp_l = [int(v) for v in dst.left_padding.tolist()]
        off_l = [int(v) for v in dst.offset.tolist()]
        lp_l[slot] = tp
        off_l[slot] = int(src.offset[0].item())
        dst.left_padding = mx.array(lp_l, dtype=dst.left_padding.dtype)
        dst.offset = mx.array(off_l, dtype=dst.offset.dtype)
        return dst
    if hasattr(dst, "write_slot"):
        dst.write_slot(slot, src)
        return dst
    raise TypeError(f"Cache layer of type {dname} does not support in-place slot write in SharedPrefixSlotScheduler")


def _move_cache_slot(entry: Any, dst: int, src: int) -> None:
    """Copy active batch row ``src`` into lower slot ``dst`` in-place."""
    if entry is None or dst == src:
        return
    cname = type(entry).__name__
    if cname == "CacheList" and hasattr(entry, "caches"):
        for sub in entry.caches:
            _move_cache_slot(sub, dst, src)
        return
    if hasattr(entry, "copy_slot"):
        entry.copy_slot(dst, src)
        return
    if cname == "ArraysCache" and hasattr(entry, "cache"):
        for k, arr in enumerate(entry.cache):
            if arr is not None:
                arr[dst : dst + 1] = arr[src : src + 1]
        if getattr(entry, "lengths", None) is not None:
            entry.lengths[dst : dst + 1] = entry.lengths[src : src + 1]
        if getattr(entry, "left_padding", None) is not None:
            entry.left_padding[dst : dst + 1] = entry.left_padding[src : src + 1]
        return
    if cname in ("BatchKVCache", "BatchRotatingKVCache"):
        import mlx.core as mx  # lazy

        if getattr(entry, "keys", None) is not None:
            copy_len = (
                int(entry.keys.shape[2])
                if getattr(entry, "rotated", False)
                else int(entry._idx)
            )
            if copy_len > 0:
                entry.keys[dst : dst + 1, :, :copy_len, :] = entry.keys[src : src + 1, :, :copy_len, :]
                entry.values[dst : dst + 1, :, :copy_len, :] = entry.values[src : src + 1, :, :copy_len, :]
        lp_l = [int(v) for v in entry.left_padding.tolist()]
        off_l = [int(v) for v in entry.offset.tolist()]
        lp_l[dst] = lp_l[src]
        off_l[dst] = off_l[src]
        entry.left_padding = mx.array(lp_l, dtype=entry.left_padding.dtype)
        entry.offset = mx.array(off_l, dtype=entry.offset.dtype)
        return
    raise TypeError(f"Cache layer of type {cname} does not support slot move in SharedPrefixSlotScheduler")


def _trim_cache_batch(entry: Any, new_batch: int) -> Any:
    """Shrink batch axis cleanly to leading ``[:new_batch]`` active slots."""
    if entry is None:
        return None
    cname = type(entry).__name__
    if cname == "CacheList" and hasattr(entry, "caches"):
        entry.caches = tuple(_trim_cache_batch(sub, new_batch) for sub in entry.caches)
        return entry
    if hasattr(entry, "trim_batch"):
        entry.trim_batch(new_batch)
        return entry
    if cname == "ArraysCache" and hasattr(entry, "cache"):
        entry.cache = [c[:new_batch] if c is not None else None for c in entry.cache]
        if getattr(entry, "left_padding", None) is not None:
            entry.left_padding = entry.left_padding[:new_batch]
        if getattr(entry, "lengths", None) is not None:
            entry.lengths = entry.lengths[:new_batch]
        return entry
    if hasattr(entry, "filter"):
        import mlx.core as mx  # lazy

        entry.filter(mx.arange(int(new_batch), dtype=mx.int32))
        return entry
    raise TypeError(f"Cache layer of type {cname} does not support trim_batch in SharedPrefixSlotScheduler")


class SharedPrefixSlotScheduler:
    """Continuous-batch decoder sharing one read-only ``1×`` compressed prefix across dynamic slots.

    Supports staggered request arrivals (:meth:`admit_client`), batched single-token decode
    steps (:meth:`step_batch`), and early slot retirement (:meth:`retire_finished`) across both
    dense models (``SharedPrefixKVCache`` / ``ChainedPrefixKVCache``) and hybrid recurrent/SWA
    models (``ArraysCache`` / ``RotatingKVCache`` + ``SharedPrefixKVCache``).

    When ``in_place_slots=True`` and ``max_batch_size`` is set, retired slots stay available for
    zero-compaction reuse by immediately arriving requests (:attr:`slot_pool_hits`). When
    ``adaptive_slots=True`` (default), any unfilled holes remaining right before :meth:`step_batch`
    are eliminated without wasted decode rows via ``active_end`` trailing trimming
    (:attr:`trailing_trims`), single-row highest-to-lowest backfill swaps (:attr:`slot_swaps`), or
    thresholded dense compaction when multiple displaced rows exist.
    """

    def __init__(
        self,
        model: Any,
        prefix_cache: Sequence[Any],
        *,
        eos_token_ids: Optional[Sequence[int] | int] = None,
        max_batch_size: Optional[int] = None,
        prefill_chunk_size: int = 256,
        attach_fused_decode: bool = True,
        in_place_slots: bool = True,
        adaptive_slots: bool = True,
        backend: Optional[str] = None,
    ) -> None:
        if max_batch_size is not None and int(max_batch_size) < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
        if int(prefill_chunk_size) < 1:
            raise ValueError(f"prefill_chunk_size must be >= 1, got {prefill_chunk_size}")
        self.model = model
        self.prefix_cache: list[Any] = list(prefix_cache)
        self.max_batch_size: Optional[int] = int(max_batch_size) if max_batch_size is not None else None
        self.prefill_chunk_size: int = int(prefill_chunk_size)
        self.in_place_slots: bool = bool(in_place_slots)
        self.adaptive_slots: bool = bool(adaptive_slots) and self.in_place_slots
        self.backend: Optional[str] = backend
        if eos_token_ids is None:
            self.eos_token_ids: set[int] = set()
        elif isinstance(eos_token_ids, int):
            self.eos_token_ids = {int(eos_token_ids)}
        else:
            self.eos_token_ids = {int(t) for t in eos_token_ids}

        self._pool: list[Optional[_SlotState]] = []
        self._free_indices: list[int] = []
        self._active_cache: Optional[list[Any]] = None
        self._retired_buffer: list[ScheduledClientResult] = []
        self._seen_ids: set[str] = set()
        self._next_seq_id: int = 0
        self.slot_pool_hits: int = 0
        self.trailing_trims: int = 0
        self.slot_swaps: int = 0
        self.compaction_copies: int = 0

        if model is not None and attach_fused_decode:
            layers = find_decoder_layers(model)
            fused_targets: list[Any] = []
            for idx, entry in enumerate(self.prefix_cache):
                if idx < len(layers) and (
                    "FermatKIVICache" in _class_names(entry)
                    or "QuantizedKVCache" in _class_names(entry)
                    or "SharedPrefixKVCache" in _class_names(entry)
                    or "ChainedPrefixKVCache" in _class_names(entry)
                ):
                    attn = _find_attention(layers[idx])
                    if attn is not None and _fused_decode_blocker(attn, _attention_head_dim(attn)) is None:
                        fused_targets.append(attn)
            if fused_targets:
                _patch_fused_decode(fused_targets)

    @property
    def _slots(self) -> list[_SlotState]:
        return [s for s in self._pool if s is not None]

    @classmethod
    def from_document_store(
        cls,
        model: Any,
        store: Any,
        doc_key: str,
        **kwargs: Any,
    ) -> "SharedPrefixSlotScheduler":
        """Create a scheduler backed by a persisted prefix loaded once from ``DocumentKVStore``."""
        prefix_cache = store.load_prompt_cache(doc_key, backend="mlx")
        if prefix_cache is None:
            raise KeyError(f"DocumentKVStore has no persisted prefix for key {doc_key!r}")
        return cls(model, prefix_cache, **kwargs)

    @property
    def active_count(self) -> int:
        return sum(1 for s in list(self._pool) if s is not None and not s.finished)

    @property
    def total_resident_slots(self) -> int:
        return sum(1 for s in list(self._pool) if s is not None)

    @property
    def active_ids(self) -> list[str]:
        return [s.request_id for s in list(self._pool) if s is not None and not s.finished]

    @property
    def finished_ids(self) -> list[str]:
        return [r.request_id for r in list(self._retired_buffer)] + [
            s.request_id for s in list(self._pool) if s is not None and s.finished
        ]

    @property
    def has_active(self) -> bool:
        return any(s is not None and not s.finished for s in list(self._pool))

    @property
    def free_slots(self) -> Optional[int]:
        if self.max_batch_size is None:
            return None
        return max(0, self.max_batch_size - self.total_resident_slots)

    @property
    def cache(self) -> Optional[list[Any]]:
        return self._active_cache

    def kv_nbytes(self) -> dict[str, int]:
        return kv_cache_nbytes(self._active_cache if self._active_cache is not None else self.prefix_cache)

    def _to_result(self, slot: _SlotState, *, default_reason: str = "retired") -> ScheduledClientResult:
        return ScheduledClientResult(
            request_id=slot.request_id,
            tokens=list(slot.generated_tokens),
            finish_reason=slot.finish_reason or default_reason,
            prompt_suffix_len=slot.prompt_suffix_len,
            steps_decoded=slot.steps_decoded,
            metadata=dict(slot.metadata),
        )

    def _sync_dormant_slots(self, *, zero_recurrent: bool = False) -> None:
        if not self._free_indices or self._active_cache is None:
            return
        for d_idx in self._free_indices:
            for entry in self._active_cache:
                _clear_cache_slot(entry, d_idx, zero_recurrent=zero_recurrent)

    def _trim_dormant_residual_padding(self) -> None:
        """Keep FP residual tails compact across churn waves without full batch compaction."""
        if self._active_cache is None:
            return
        active_indices = [i for i, s in enumerate(self._pool) if s is not None]
        if not active_indices:
            return
        min_shift: Optional[int] = None
        for entry in self._active_cache:
            if entry is None or type(entry).__name__ == "ArraysCache":
                continue
            if not (hasattr(entry, "shift_left_in_place") and hasattr(entry, "_suffix_core")):
                return
            sc = entry._suffix_core
            if sc.n_blocks != 0 or sc.sink_len != 0 or sc.res_len <= 1:
                return
            lp_list = entry._left_padding_list or [0] * entry.batch_size
            cand = min(lp_list[i] for i in active_indices)
            need = 1 if sc.res_len >= (sc.residual_len - 4) else 4
            if cand < need:
                return
            min_shift = cand if min_shift is None else min(min_shift, cand)
        if min_shift is not None and min_shift > 0:
            for entry in self._active_cache:
                if hasattr(entry, "shift_left_in_place"):
                    entry.shift_left_in_place(min_shift, dormant_slots=self._free_indices)

    def _compact_active_span_for_decode(self) -> None:
        """Eliminate any unfilled holes right before ``step_batch`` via tail-trim, 1-row swap, or dense filter."""
        if not self._free_indices or self._active_cache is None:
            return
        import mlx.core as mx  # lazy
        from fermat.kv_quant import _extract_kv_cache_arrays  # lazy

        orig_len = len(self._pool)
        active_indices = [i for i, s in enumerate(self._pool) if s is not None]
        if not active_indices:
            self._pool = []
            self._free_indices = []
            self._active_cache = None
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            return
        n_act = len(active_indices)
        active_end = active_indices[-1] + 1
        head_holes = [i for i in range(n_act) if self._pool[i] is None]
        tail_active = [i for i in active_indices if i >= n_act]
        if not head_holes:
            if active_end < orig_len:
                self._pool = self._pool[:active_end]
                self._active_cache = [_trim_cache_batch(e, active_end) for e in self._active_cache]
                self.trailing_trims += 1
        elif len(head_holes) == 1:
            hole_idx = head_holes[0]
            hi_idx = tail_active[-1]
            for entry in self._active_cache:
                _move_cache_slot(entry, hole_idx, hi_idx)
            self._pool[hole_idx] = self._pool[hi_idx]
            self._pool[hi_idx] = None
            self._pool = self._pool[:n_act]
            self._active_cache = [_trim_cache_batch(e, n_act) for e in self._active_cache]
            self.slot_swaps += 1
            if n_act < orig_len:
                self.trailing_trims += 1
        else:
            idx_mx = mx.array(active_indices, dtype=mx.int32)
            self._active_cache = [_filter_cache_entry(e, idx_mx) for e in self._active_cache]
            self._pool = [self._pool[i] for i in active_indices]
            self.compaction_copies += 1
        self._free_indices = []
        arrs = _extract_kv_cache_arrays(self._active_cache)
        if arrs:
            mx.eval(*arrs)
        if len(self._pool) < orig_len and hasattr(mx, "clear_cache"):
            mx.clear_cache()

    def _compact_slots(self, remove_indices: set[int]) -> list[ScheduledClientResult]:
        if not remove_indices:
            return []
        import mlx.core as mx  # lazy
        from fermat.kv_quant import _extract_kv_cache_arrays  # lazy

        removed = [self._to_result(self._pool[i]) for i in sorted(remove_indices) if self._pool[i] is not None]
        if self.in_place_slots and self.max_batch_size is not None:
            for idx in sorted(remove_indices):
                self._pool[idx] = None
                if idx not in self._free_indices:
                    self._free_indices.append(idx)
            self._free_indices.sort()
            if all(s is None for s in self._pool):
                self._pool = []
                self._free_indices = []
                self._active_cache = None
                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()
                return removed
            if not self.adaptive_slots and self._active_cache is not None:
                for idx in sorted(remove_indices):
                    for entry in self._active_cache:
                        _clear_cache_slot(entry, idx, zero_recurrent=True)
                self._trim_dormant_residual_padding()
                arrs = _extract_kv_cache_arrays(self._active_cache)
                if arrs:
                    mx.eval(*arrs)
            elif self.adaptive_slots and hasattr(mx, "clear_cache"):
                mx.clear_cache()
            return removed

        keep_indices = [i for i in range(len(self._pool)) if i not in remove_indices and self._pool[i] is not None]
        if not keep_indices:
            self._pool = []
            self._free_indices = []
            self._active_cache = None
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            return removed
        self.compaction_copies += 1
        self._pool = [self._pool[i] for i in keep_indices]
        self._free_indices = []
        if self._active_cache is not None:
            idx_mx = mx.array(keep_indices, dtype=mx.int32)
            self._active_cache = [_filter_cache_entry(entry, idx_mx) for entry in self._active_cache]
            arrs = _extract_kv_cache_arrays(self._active_cache)
            if arrs:
                mx.eval(*arrs)
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        return removed

    def _compact_finished_slots(self) -> None:
        fin_indices = {i for i, s in enumerate(self._pool) if s is not None and s.finished}
        if fin_indices:
            self._retired_buffer.extend(self._compact_slots(fin_indices))

    def admit_client(
        self,
        suffix_tokens: Sequence[int] | Any,
        *,
        request_id: Optional[str] = None,
        max_tokens: int = 32,
        eos_token_ids: Optional[Sequence[int] | int] = None,
        sampler: Optional[Callable[[Any], Any]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> str:
        """Prefill a divergent client suffix against the ``1×`` shared prefix and join the decode batch."""
        self._compact_finished_slots()
        if self.max_batch_size is not None and self.total_resident_slots >= self.max_batch_size:
            raise RuntimeError(f"Scheduler is at max_batch_size={self.max_batch_size}")

        if request_id is None:
            while f"req-{self._next_seq_id}" in self._seen_ids:
                self._next_seq_id += 1
            req_id = f"req-{self._next_seq_id}"
            self._next_seq_id += 1
        else:
            req_id = str(request_id)
            if req_id in self._seen_ids:
                raise ValueError(f"Duplicate request_id {req_id!r}")

        import mlx.core as mx  # lazy
        from fermat.kv_quant import _extract_kv_cache_arrays, chunked_prefill_with_cache  # lazy

        if isinstance(suffix_tokens, mx.array):
            tok_arr = suffix_tokens.astype(mx.int32)
            if tok_arr.ndim == 2:
                if int(tok_arr.shape[0]) != 1:
                    raise ValueError(f"admit_client expects single sequence batch=1, got shape {tok_arr.shape}")
                tok_1d = tok_arr[0]
            elif tok_arr.ndim == 1:
                tok_1d = tok_arr
            else:
                raise ValueError(f"suffix_tokens must be 1D or (1, L), got shape {tok_arr.shape}")
            tok_2d = tok_1d[None, :]
        else:
            vals = [int(t) for t in suffix_tokens]
            tok_2d = mx.array([vals], dtype=mx.int32)
        suf_len = int(tok_2d.shape[1])
        if suf_len < 1:
            raise ValueError("suffix_tokens must contain at least 1 token")

        if eos_token_ids is None:
            slot_eos = set(self.eos_token_ids)
        elif isinstance(eos_token_ids, int):
            slot_eos = {int(eos_token_ids)}
        else:
            slot_eos = {int(t) for t in eos_token_ids}

        self._seen_ids.add(req_id)
        max_tok = int(max_tokens)
        if max_tok <= 0:
            self._retired_buffer.append(
                ScheduledClientResult(
                    request_id=req_id,
                    tokens=[],
                    finish_reason="max_tokens",
                    prompt_suffix_len=suf_len,
                    steps_decoded=0,
                    metadata=dict(metadata or {}),
                )
            )
            return req_id

        c_new = make_shared_prefix_cache(
            self.prefix_cache,
            batch_size=1,
            model=None,
            attach_fused_decode=False,
            backend=self.backend,
        )
        if suf_len > 1:
            _, c_new = chunked_prefill_with_cache(
                self.model,
                tok_2d[:, :-1],
                cache=c_new,
                chunk_size=self.prefill_chunk_size,
            )
        pending_tok = int(tok_2d[0, -1].item())
        new_slot = _SlotState(
            request_id=req_id,
            max_tokens=max_tok,
            eos_token_ids=slot_eos,
            prompt_suffix_len=suf_len,
            pending_token=pending_tok,
            sampler=sampler,
            metadata=dict(metadata or {}),
        )

        if self._active_cache is None:
            self._active_cache = c_new
            self._pool = [new_slot]
            self._free_indices = []
        elif self.in_place_slots and self.max_batch_size is not None and self._free_indices:
            if self.adaptive_slots:
                self._trim_dormant_residual_padding()
            slot_idx = self._free_indices.pop(0)
            self.slot_pool_hits += 1
            self._active_cache = [_write_cache_slot(d, slot_idx, s) for d, s in zip(self._active_cache, c_new)]
            self._pool[slot_idx] = new_slot
            if not self.adaptive_slots:
                self._sync_dormant_slots(zero_recurrent=False)
        else:
            if self.in_place_slots and self.adaptive_slots:
                self._trim_dormant_residual_padding()
            self._active_cache = [_extend_cache_entry(d, s) for d, s in zip(self._active_cache, c_new)]
            self._pool.append(new_slot)
        arrs = _extract_kv_cache_arrays(self._active_cache)
        if arrs:
            mx.eval(*arrs)
        return req_id

    def step_batch(self) -> dict[str, int]:
        """Run one fused ``(B_active, 1)`` decode step across all currently active client slots."""
        self._compact_finished_slots()
        if not self.has_active or self._active_cache is None:
            return {}
        if self.in_place_slots and self.max_batch_size is not None:
            if self.adaptive_slots:
                self._compact_active_span_for_decode()
            self._trim_dormant_residual_padding()

        import mlx.core as mx  # lazy
        from fermat.kv_quant import _extract_kv_cache_arrays  # lazy

        inp = mx.array([[s.pending_token if s is not None else 0] for s in self._pool], dtype=mx.int32)
        logits = self.model(inp, cache=self._active_cache)
        last_logits = logits[:, -1, :]

        if all(s is None or s.sampler is None for s in self._pool):
            nxt_arr = mx.argmax(last_logits, axis=-1)
        else:
            sampled = [
                mx.argmax(last_logits[i : i + 1], axis=-1).reshape(-1)[0].astype(mx.int32)
                if (s is None or s.sampler is None)
                else mx.array(s.sampler(last_logits[i : i + 1])).reshape(-1)[0].astype(mx.int32)
                for i, s in enumerate(self._pool)
            ]
            nxt_arr = mx.stack(sampled, axis=0)

        arrs = _extract_kv_cache_arrays(self._active_cache)
        mx.eval(nxt_arr, *arrs)
        tok_ids = [int(t) for t in nxt_arr.tolist()]
        if not self.adaptive_slots:
            self._sync_dormant_slots(zero_recurrent=False)

        emitted: dict[str, int] = {}
        for slot, tok_id in zip(self._pool, tok_ids):
            if slot is None:
                continue
            slot.generated_tokens.append(tok_id)
            slot.pending_token = tok_id
            slot.steps_decoded += 1
            emitted[slot.request_id] = tok_id
            if tok_id in slot.eos_token_ids:
                slot.finished = True
                slot.finish_reason = "eos"
            elif len(slot.generated_tokens) >= slot.max_tokens:
                slot.finished = True
                slot.finish_reason = "max_tokens"
        return emitted

    def retire_finished(
        self,
        request_ids: Optional[Sequence[str]] = None,
    ) -> list[ScheduledClientResult]:
        """Retire finished (or explicitly requested) slots cleanly via in-place slot release or compaction."""
        req_filter = {str(r) for r in request_ids} if request_ids is not None else None
        out: list[ScheduledClientResult] = []
        if self._retired_buffer:
            if req_filter is None:
                out.extend(self._retired_buffer)
                self._retired_buffer = []
            else:
                kept_buf: list[ScheduledClientResult] = []
                for rec in self._retired_buffer:
                    if rec.request_id in req_filter:
                        out.append(rec)
                    else:
                        kept_buf.append(rec)
                self._retired_buffer = kept_buf

        remove_indices: set[int] = set()
        for i, slot in enumerate(self._pool):
            if slot is None:
                continue
            if slot.finished and (req_filter is None or slot.request_id in req_filter):
                remove_indices.add(i)
            elif req_filter is not None and slot.request_id in req_filter:
                slot.finished = True
                slot.finish_reason = "retired"
                remove_indices.add(i)
        if remove_indices:
            out.extend(self._compact_slots(remove_indices))
        return out


def _callback_accepts_two_args(cb: Optional[Callable[..., Any]]) -> bool:
    if cb is None:
        return False
    try:
        sig = inspect.signature(cb)
    except (TypeError, ValueError):
        return False
    pos_cnt = 0
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_POSITIONAL:
            return True
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            pos_cnt += 1
    return pos_cnt >= 2


def _normalize_token_list(tokens: Sequence[int] | Any, *, name: str) -> list[int]:
    import numpy as np  # lazy

    if isinstance(tokens, np.ndarray):
        arr = tokens.astype(np.int32, copy=False)
        if arr.ndim == 2:
            if int(arr.shape[0]) != 1:
                raise ValueError(f"{name} batch dim must be 1 when 2D, got {arr.shape}")
            arr = arr[0]
        elif arr.ndim != 1:
            raise ValueError(f"{name} must be 1D or (1, L), got shape {arr.shape}")
        vals = [int(t) for t in arr.tolist()]
    elif _is_array_like(tokens):
        if hasattr(tokens, "ndim") and int(tokens.ndim) == 2:
            if int(tokens.shape[0]) != 1:
                raise ValueError(f"{name} batch dim must be 1 when 2D, got {tokens.shape}")
            tokens = tokens[0]
        elif hasattr(tokens, "ndim") and int(tokens.ndim) != 1:
            raise ValueError(f"{name} must be 1D or (1, L), got shape {tokens.shape}")
        vals = [int(t) for t in (tokens.tolist() if hasattr(tokens, "tolist") else list(tokens))]
    else:
        vals = [int(t) for t in tokens]
    if not vals:
        raise ValueError(f"{name} must contain at least 1 token")
    return vals


def _normalize_store_key(
    raw_key: Optional[str],
    tokens_bytes: bytes,
    *,
    model_id: str,
    config: Mapping[str, Any],
    key_name: str = "cache key",
) -> str:
    """Resolve either an optional logical key or token bytes cleanly into a 64-hex DocumentKVStore key."""
    from fermat.doc_cache import KEY_PATTERN, make_document_key  # lazy

    if raw_key is not None:
        raw_s = str(raw_key)
        if not raw_s.strip():
            raise ValueError(f"Explicit {key_name} cannot be empty")
        if KEY_PATTERN.fullmatch(raw_s) is not None:
            return raw_s
        return make_document_key(raw_s.encode("utf-8"), model_id=model_id, config=config)
    return make_document_key(tokens_bytes, model_id=model_id, config=config)


@dataclass
class _EngineSubmission:
    request_id: str
    doc_key: str
    prefix_ids: list[int]
    suffix_ids: list[int]
    max_tokens: int
    eos_token_ids: Optional[set[int]]
    sampler: Optional[Callable[[Any], Any]]
    on_token: Optional[Callable[..., Any]]
    on_token_2args: bool
    metadata: dict[str, Any]
    future: Future[ScheduledClientResult]
    is_chained: bool = False
    sys_key: Optional[str] = None
    sys_ids: list[int] = field(default_factory=list)
    doc_store_key: Optional[str] = None
    is_radix: bool = False
    radix_segments: tuple[tuple[int, ...], ...] = ()
    radix_seg_keys: tuple[Optional[str], ...] = ()
    radix_leaf_key: Optional[str] = None


class ContinuousBatchEngine:
    """Thread-safe async continuous-batch engine with automatic ``DocumentKVStore`` prefix coalescing.

    Concurrent caller threads invoke :meth:`submit` (single-level prefix) or :meth:`submit_chained`
    (two-level ``SystemPolicy + DocK`` chained prefix) and receive a standard
    :class:`concurrent.futures.Future` resolving to :class:`ScheduledClientResult`. Requests
    sharing identical ``prefix_tokens`` or dual ``(sys_key, doc_key)`` pairs automatically coalesce
    onto one ``1×`` compressed prefix cache and execute together inside
    :class:`SharedPrefixSlotScheduler` on a dedicated MLX/Metal worker thread, guaranteeing zero
    command-queue contention and bounded queue admission up to ``max_batch_size`` and
    ``max_cached_bytes_mb``.
    """

    def __init__(
        self,
        model: Any,
        *,
        store: Optional[Any] = None,
        model_id: str = "local-mlx",
        kv_preset: str = "balanced_3_16b",
        sink_tokens: int = 4,
        max_batch_size: int = 4,
        prefill_chunk_size: int = 256,
        eos_token_ids: Optional[Sequence[int] | int] = None,
        attach_fused_decode: bool = True,
        auto_start: bool = True,
        in_place_slots: bool = True,
        adaptive_slots: bool = True,
        flush_residual: bool = False,
        max_cached_docs: int = 2,
        max_cached_bytes_mb: Optional[float] = None,
        max_cached_systems: int = 2,
        max_cached_nodes: int = 16,
        backend: str = "auto",
    ) -> None:
        if int(max_batch_size) < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
        if int(prefill_chunk_size) < 1:
            raise ValueError(f"prefill_chunk_size must be >= 1, got {prefill_chunk_size}")
        if int(max_cached_docs) < 1:
            raise ValueError(f"max_cached_docs must be >= 1, got {max_cached_docs}")
        if int(max_cached_systems) < 1:
            raise ValueError(f"max_cached_systems must be >= 1, got {max_cached_systems}")
        if int(max_cached_nodes) < 1:
            raise ValueError(f"max_cached_nodes must be >= 1, got {max_cached_nodes}")
        if max_cached_bytes_mb is not None and float(max_cached_bytes_mb) <= 0.0:
            raise ValueError(f"max_cached_bytes_mb must be > 0 when set, got {max_cached_bytes_mb}")
        self.model = model
        self.model_id = str(model_id)
        self.kv_preset = str(kv_preset)
        self.sink_tokens = int(sink_tokens)
        self.max_batch_size = int(max_batch_size)
        self.prefill_chunk_size = int(prefill_chunk_size)
        self.attach_fused_decode = bool(attach_fused_decode)
        self.in_place_slots = bool(in_place_slots)
        self.adaptive_slots = bool(adaptive_slots) and self.in_place_slots
        self.flush_residual = bool(flush_residual)
        self.max_cached_docs = int(max_cached_docs)
        self.max_cached_bytes_mb: Optional[float] = float(max_cached_bytes_mb) if max_cached_bytes_mb is not None else None
        self.max_cached_bytes: Optional[int] = (
            int(round(float(max_cached_bytes_mb) * (1024**2))) if max_cached_bytes_mb is not None else None
        )
        self.max_cached_systems = int(max_cached_systems)
        self.max_cached_nodes = int(max_cached_nodes)
        self.backend = str(backend)
        if eos_token_ids is None:
            self.eos_token_ids: Optional[set[int]] = None
        elif isinstance(eos_token_ids, int):
            self.eos_token_ids = {int(eos_token_ids)}
        else:
            self.eos_token_ids = {int(t) for t in eos_token_ids}

        self._temp_dir: Optional[tempfile.TemporaryDirectory[str]] = None
        if store is None:
            from fermat.doc_cache import DocumentKVStore  # lazy

            self._temp_dir = tempfile.TemporaryDirectory(prefix="fermat_cbe_")
            self._store = DocumentKVStore(self._temp_dir.name)
        else:
            self._store = store

        self._doc_config = {"kv_preset": self.kv_preset, "sink_tokens": self.sink_tokens}
        self._sys_chained_config = {
            "kind": "chained_system_v1",
            "kv_preset": self.kv_preset,
            "sink_tokens": self.sink_tokens,
            "flush_residual": True,
        }
        self._radix_config = {
            "kind": "radix_tree_v1",
            "kv_preset": self.kv_preset,
            "sink_tokens": self.sink_tokens,
            "flush_residual": self.flush_residual,
        }
        self._cond = threading.Condition()
        self._pending: deque[_EngineSubmission] = deque()
        self._schedulers: dict[str, SharedPrefixSlotScheduler] = {}
        self._inflight: dict[str, dict[str, _EngineSubmission]] = {}
        self._chained_managers: OrderedDict[str, MultiDocChainedScheduler] = OrderedDict()
        self._radix_tree = RadixPrefixKVTree(
            self.model,
            store=self._store,
            model_id=self.model_id,
            kv_preset=self.kv_preset,
            sink_tokens=self.sink_tokens,
            max_batch_size=self.max_batch_size,
            prefill_chunk_size=self.prefill_chunk_size,
            max_cached_nodes=self.max_cached_nodes,
            max_cached_bytes_mb=self.max_cached_bytes_mb,
            eos_token_ids=self.eos_token_ids,
            attach_fused_decode=self.attach_fused_decode,
            flush_residual=self.flush_residual,
            in_place_slots=self.in_place_slots,
            adaptive_slots=self.adaptive_slots,
            backend=self.backend,
        )
        self._active_radix_paths: dict[str, tuple[str, ...]] = {}
        self._radix_coalesced_admissions: int = 0
        self._radix_stats_snap: dict[str, Any] = self._radix_tree.stats()
        self._seen_req_ids: set[str] = set()
        self._next_req_seq: int = 0
        self._worker: Optional[threading.Thread] = None
        self._started: bool = False
        self._closing: bool = False
        self._closed: bool = False
        self._wait_on_close: bool = True
        self._fatal_error: Optional[BaseException] = None

        # Runtime telemetry counters
        self._prefix_builds: int = 0
        self._prefix_cache_hits: int = 0
        self._prefix_coalesced_admissions: int = 0
        self._chained_doc_coalesced_admissions: int = 0
        self._completed_count: int = 0
        self._last_kv_nbytes: dict[str, int] = {"fermat": 0, "other": 0, "total": 0}
        self._peak_kv_nbytes: dict[str, int] = {"fermat": 0, "other": 0, "total": 0}
        self._peak_batch_size: int = 0
        self._retired_slot_pool_hits: int = 0
        self._retired_trailing_trims: int = 0
        self._retired_slot_swaps: int = 0
        self._retired_compaction_copies: int = 0
        self._retired_chained_sys_builds: int = 0
        self._retired_chained_sys_hits: int = 0
        self._retired_chained_doc_builds: int = 0
        self._retired_chained_doc_lru_hits: int = 0
        self._retired_chained_doc_store_hits: int = 0
        self._retired_chained_doc_evictions: int = 0
        self._peak_chained_doc_bytes: int = 0

        if auto_start:
            self.start()

    @property
    def store(self) -> Any:
        return self._store

    def start(self) -> "ContinuousBatchEngine":
        """Start the dedicated background MLX/Metal worker thread (idempotent)."""
        with self._cond:
            if self._closed or self._closing:
                raise RuntimeError("Cannot start a closed ContinuousBatchEngine")
            if self._worker is not None and self._worker.is_alive():
                return self
            self._started = True
            self._worker = threading.Thread(target=self._worker_loop, name="fermat-continuous-batch", daemon=True)
            self._worker.start()
            return self

    def _enqueue_submission(
        self,
        *,
        sched_key: str,
        prefix_ids: list[int],
        suffix_ids: list[int],
        max_tokens: int,
        on_token: Optional[Callable[..., Any]],
        request_id: Optional[str],
        eos_token_ids: Optional[Sequence[int] | int],
        sampler: Optional[Callable[[Any], Any]],
        metadata: Optional[dict[str, Any]],
        is_chained: bool = False,
        sys_key: Optional[str] = None,
        sys_ids: Optional[list[int]] = None,
        doc_store_key: Optional[str] = None,
        is_radix: bool = False,
        radix_segments: tuple[tuple[int, ...], ...] = (),
        radix_seg_keys: tuple[Optional[str], ...] = (),
        radix_leaf_key: Optional[str] = None,
    ) -> Future[ScheduledClientResult]:
        if eos_token_ids is None:
            slot_eos = self.eos_token_ids
        elif isinstance(eos_token_ids, int):
            slot_eos = {int(eos_token_ids)}
        else:
            slot_eos = {int(t) for t in eos_token_ids}

        cb_2args = _callback_accepts_two_args(on_token)
        fut: Future[ScheduledClientResult] = Future()

        with self._cond:
            if self._closing or self._closed:
                raise RuntimeError("ContinuousBatchEngine is closed")
            if self._fatal_error is not None:
                raise RuntimeError(f"ContinuousBatchEngine worker failed: {self._fatal_error}") from self._fatal_error
            if request_id is None:
                while f"req-{self._next_req_seq}" in self._seen_req_ids:
                    self._next_req_seq += 1
                req_id = f"req-{self._next_req_seq}"
                self._next_req_seq += 1
            else:
                req_id = str(request_id)
                if req_id in self._seen_req_ids:
                    raise ValueError(f"Duplicate request_id {req_id!r}")
            self._seen_req_ids.add(req_id)

            self._pending.append(
                _EngineSubmission(
                    request_id=req_id,
                    doc_key=sched_key,
                    prefix_ids=prefix_ids,
                    suffix_ids=suffix_ids,
                    max_tokens=int(max_tokens),
                    eos_token_ids=slot_eos,
                    sampler=sampler,
                    on_token=on_token,
                    on_token_2args=cb_2args,
                    metadata=dict(metadata or {}),
                    future=fut,
                    is_chained=is_chained,
                    sys_key=sys_key,
                    sys_ids=list(sys_ids) if sys_ids is not None else [],
                    doc_store_key=doc_store_key,
                    is_radix=is_radix,
                    radix_segments=radix_segments,
                    radix_seg_keys=radix_seg_keys,
                    radix_leaf_key=radix_leaf_key,
                )
            )
            self._cond.notify_all()
        return fut

    def submit(
        self,
        prefix_tokens: Sequence[int] | Any,
        suffix_tokens: Sequence[int] | Any,
        *,
        max_tokens: int = 64,
        on_token: Optional[Callable[..., Any]] = None,
        request_id: Optional[str] = None,
        eos_token_ids: Optional[Sequence[int] | int] = None,
        sampler: Optional[Callable[[Any], Any]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Future[ScheduledClientResult]:
        """Enqueue a single-prefix request and return a :class:`concurrent.futures.Future`."""
        import numpy as np  # lazy
        from fermat.doc_cache import make_document_key  # lazy

        pre_ids = _normalize_token_list(prefix_tokens, name="prefix_tokens")
        suf_ids = _normalize_token_list(suffix_tokens, name="suffix_tokens")
        pre_bytes = np.asarray(pre_ids, dtype=np.int32).tobytes()
        doc_key = make_document_key(pre_bytes, model_id=self.model_id, config=self._doc_config)
        return self._enqueue_submission(
            sched_key=doc_key,
            prefix_ids=pre_ids,
            suffix_ids=suf_ids,
            max_tokens=max_tokens,
            on_token=on_token,
            request_id=request_id,
            eos_token_ids=eos_token_ids,
            sampler=sampler,
            metadata=metadata,
        )

    def submit_chained(
        self,
        system_prefix_tokens: Sequence[int] | Any,
        doc_delta_tokens: Sequence[int] | Any,
        suffix_tokens: Sequence[int] | Any,
        *,
        max_tokens: int = 64,
        sys_key: Optional[str] = None,
        doc_key: Optional[str] = None,
        on_token: Optional[Callable[..., Any]] = None,
        request_id: Optional[str] = None,
        eos_token_ids: Optional[Sequence[int] | int] = None,
        sampler: Optional[Callable[[Any], Any]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Future[ScheduledClientResult]:
        """Enqueue a two-level ``SystemPolicy + Doc`` chained request with dual-key coalescing.

        Requests sharing identical ``(sys_key, doc_key)`` coalesce onto a single batched
        ``ChainedPrefixKVCache`` scheduler, while requests sharing ``sys_key`` across different
        documents reuse the pinned ``1×`` compressed ``SystemPolicy`` cache under byte-budgeted LRU.
        """
        import numpy as np  # lazy

        sys_ids = _normalize_token_list(system_prefix_tokens, name="system_prefix_tokens")
        doc_ids = _normalize_token_list(doc_delta_tokens, name="doc_delta_tokens")
        suf_ids = _normalize_token_list(suffix_tokens, name="suffix_tokens")

        sys_store_key = _normalize_store_key(
            sys_key,
            np.asarray(sys_ids, dtype=np.int32).tobytes(),
            model_id=self.model_id,
            config=self._sys_chained_config,
            key_name="sys_key",
        )
        doc_store_key = _normalize_store_key(
            doc_key,
            np.asarray(doc_ids, dtype=np.int32).tobytes(),
            model_id=self.model_id,
            config={
                "kind": "chained_delta_v1",
                "sys_key": sys_store_key,
                "kv_preset": self.kv_preset,
                "sink_tokens": self.sink_tokens,
                "flush_residual": True,
            },
            key_name="doc_key",
        )
        sched_key = f"chain:{sys_store_key}:{doc_store_key}"
        return self._enqueue_submission(
            sched_key=sched_key,
            prefix_ids=doc_ids,
            suffix_ids=suf_ids,
            max_tokens=max_tokens,
            on_token=on_token,
            request_id=request_id,
            eos_token_ids=eos_token_ids,
            sampler=sampler,
            metadata=metadata,
            is_chained=True,
            sys_key=sys_store_key,
            sys_ids=sys_ids,
            doc_store_key=doc_store_key,
        )

    def submit_radix(
        self,
        prefix_segments: Sequence[Sequence[int] | Any],
        suffix_tokens: Sequence[int] | Any,
        *,
        max_tokens: int = 64,
        segment_keys: Optional[Sequence[Optional[str]]] = None,
        on_token: Optional[Callable[..., Any]] = None,
        request_id: Optional[str] = None,
        eos_token_ids: Optional[Sequence[int] | int] = None,
        sampler: Optional[Callable[[Any], Any]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Future[ScheduledClientResult]:
        """Enqueue an arbitrary-depth (``n >= 1``) radix-tree prefix request (e.g. ``[Tenant, Corpus, SubDoc]``).

        Requests sharing identical normalized ancestor paths coalesce automatically onto one batched
        :class:`~fermat.kv_quant.ChainedPrefixKVCache` scheduler while sharing every resident ancestor
        segment strictly ``1×`` in :class:`RadixPrefixKVTree` under byte-budgeted leaf-first LRU.
        """
        import numpy as np  # lazy
        from fermat.doc_cache import make_radix_path_key  # lazy

        raw_segs = list(prefix_segments)
        if not raw_segs:
            raise ValueError("prefix_segments cannot be empty")
        if segment_keys is not None and len(segment_keys) != len(raw_segs):
            raise ValueError(
                f"segment_keys length ({len(segment_keys)}) must match prefix_segments ({len(raw_segs)})"
            )
        seg_tuples = tuple(
            tuple(_normalize_token_list(seg, name=f"prefix_segments[{idx}]"))
            for idx, seg in enumerate(raw_segs)
        )
        suf_ids = _normalize_token_list(suffix_tokens, name="suffix_tokens")
        seg_hashes: list[str] = []
        norm_seg_keys: list[Optional[str]] = []
        for idx, seg_t in enumerate(seg_tuples):
            rk = segment_keys[idx] if segment_keys is not None else None
            norm_seg_keys.append(rk)
            seg_hashes.append(
                _normalize_store_key(
                    rk,
                    np.asarray(seg_t, dtype=np.int32).tobytes(),
                    model_id=self.model_id,
                    config=self._radix_config,
                    key_name=f"segment_keys[{idx}]",
                )
            )
        leaf_key = make_radix_path_key(seg_hashes, model_id=self.model_id, config=self._radix_config)
        sched_key = f"radix:{leaf_key}"
        return self._enqueue_submission(
            sched_key=sched_key,
            prefix_ids=list(seg_tuples[-1]),
            suffix_ids=suf_ids,
            max_tokens=max_tokens,
            on_token=on_token,
            request_id=request_id,
            eos_token_ids=eos_token_ids,
            sampler=sampler,
            metadata=metadata,
            is_radix=True,
            radix_segments=seg_tuples,
            radix_seg_keys=tuple(norm_seg_keys),
            radix_leaf_key=leaf_key,
        )

    def stats(self) -> dict[str, Any]:
        with self._cond:
            active_reqs = sum(s.active_count for s in self._schedulers.values())
            mgrs = list(self._chained_managers.values())
            ch_sys_builds = self._retired_chained_sys_builds + sum(m.system_builds for m in mgrs)
            ch_sys_hits = self._retired_chained_sys_hits + sum(m.system_cache_hits for m in mgrs)
            ch_doc_builds = self._retired_chained_doc_builds + sum(m.doc_builds for m in mgrs)
            ch_doc_lru_hits = self._retired_chained_doc_lru_hits + sum(m.doc_lru_hits for m in mgrs)
            ch_doc_store_hits = self._retired_chained_doc_store_hits + sum(m.doc_store_hits for m in mgrs)
            ch_doc_evictions = self._retired_chained_doc_evictions + sum(m.doc_evictions for m in mgrs)
            ch_cached_docs = sum(len(m._doc_lru) for m in mgrs)
            ch_cached_bytes = sum(m.cached_doc_bytes for m in mgrs)
            rx = dict(self._radix_stats_snap)
            return {
                "started": self._started,
                "closed": self._closed,
                "active_requests": active_reqs,
                "queued_requests": len(self._pending),
                "completed_requests": self._completed_count,
                "active_prefixes": len(self._schedulers),
                "prefix_builds": self._prefix_builds,
                "prefix_cache_hits": self._prefix_cache_hits,
                "prefix_coalesced_admissions": self._prefix_coalesced_admissions,
                "kv_nbytes": dict(self._last_kv_nbytes),
                "peak_kv_nbytes": dict(self._peak_kv_nbytes),
                "peak_batch_size": self._peak_batch_size,
                "slot_pool_hits": self._retired_slot_pool_hits + sum(s.slot_pool_hits for s in self._schedulers.values()),
                "trailing_trims": self._retired_trailing_trims + sum(s.trailing_trims for s in self._schedulers.values()),
                "slot_swaps": self._retired_slot_swaps + sum(s.slot_swaps for s in self._schedulers.values()),
                "compaction_copies": self._retired_compaction_copies + sum(s.compaction_copies for s in self._schedulers.values()),
                "chained_system_builds": ch_sys_builds,
                "chained_system_cache_hits": ch_sys_hits,
                "chained_doc_builds": ch_doc_builds,
                "chained_doc_lru_hits": ch_doc_lru_hits,
                "chained_doc_store_hits": ch_doc_store_hits,
                "chained_doc_evictions": ch_doc_evictions,
                "chained_doc_coalesced_admissions": self._chained_doc_coalesced_admissions,
                "chained_cached_docs": ch_cached_docs,
                "chained_cached_doc_bytes": ch_cached_bytes,
                "chained_peak_doc_bytes": max(self._peak_chained_doc_bytes, ch_cached_bytes),
                "max_cached_docs": self.max_cached_docs,
                "max_cached_bytes_mb": self.max_cached_bytes_mb,
                "radix_node_builds": int(rx.get("node_builds", 0)),
                "radix_node_hits": int(rx.get("node_hits", 0)),
                "radix_node_store_hits": int(rx.get("node_store_hits", 0)),
                "radix_node_evictions": int(rx.get("node_evictions", 0)),
                "radix_node_splits": int(rx.get("node_splits", 0)),
                "radix_coalesced_admissions": self._radix_coalesced_admissions,
                "radix_resident_nodes": int(rx.get("resident_nodes", 0)),
                "radix_total_nodes": int(rx.get("total_nodes", 0)),
                "radix_resident_bytes": int(rx.get("resident_bytes", 0)),
                "radix_peak_bytes": int(rx.get("peak_resident_bytes", 0)),
                "radix_max_depth": int(rx.get("max_depth_seen", 0)),
                "max_cached_nodes": self.max_cached_nodes,
            }

    def close(self, *, wait: bool = True, timeout: Optional[float] = 30.0) -> None:
        """Stop the background worker cleanly and free GPU/temporary resources."""
        worker: Optional[threading.Thread] = None
        cancelled_subs: list[_EngineSubmission] = []
        with self._cond:
            if self._closed:
                return
            self._closing = True
            self._wait_on_close = bool(wait)
            if not wait or self._worker is None or not self._worker.is_alive():
                while self._pending:
                    cancelled_subs.append(self._pending.popleft())
            worker = self._worker
            self._cond.notify_all()

        for sub in cancelled_subs:
            if not sub.future.done():
                sub.future.set_exception(RuntimeError("ContinuousBatchEngine closed before request ran"))

        if worker is not None and worker.is_alive() and threading.current_thread() is not worker:
            worker.join(timeout=timeout)

        with self._cond:
            self._schedulers.clear()
            self._inflight.clear()
            self._chained_managers.clear()
            self._active_radix_paths.clear()
            self._radix_tree.clear()
            self._radix_stats_snap = self._radix_tree.stats()
            self._closed = True
            self._cond.notify_all()

        try:
            import mlx.core as mx  # lazy

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
        except Exception:
            pass
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def __enter__(self) -> "ContinuousBatchEngine":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close(wait=(exc_type is None))

    def _emit_token(self, sub: _EngineSubmission, tok_id: int) -> None:
        if sub.on_token is None:
            return
        try:
            if sub.on_token_2args:
                sub.on_token(sub.request_id, tok_id)
            else:
                sub.on_token(tok_id)
        except Exception as exc:
            _LOG.warning("on_token callback failed for %s: %s", sub.request_id, exc)

    def _pop_admittable_locked(self) -> list[_EngineSubmission]:
        """Select pending requests whose shared prefix scheduler has open slot capacity & byte budget."""
        admitted: list[_EngineSubmission] = []
        projected_used: dict[str, int] = {
            dk: sch.total_resident_slots for dk, sch in self._schedulers.items()
        }
        active_docs_by_sys: dict[str, set[str]] = {}
        active_bytes_by_sys: dict[str, int] = {}
        pending_new_build_by_sys: set[str] = set()
        active_radix_keys: set[str] = set()
        pending_new_radix_build = False
        for dk in self._schedulers:
            if dk.startswith("chain:"):
                _, s_k, d_k = dk.split(":", 2)
                active_docs_by_sys.setdefault(s_k, set()).add(d_k)
                mgr = self._chained_managers.get(s_k)
                if mgr is not None:
                    active_bytes_by_sys[s_k] = active_bytes_by_sys.get(s_k, 0) + mgr._doc_bytes.get(d_k, 0)
            elif dk.startswith("radix:"):
                active_radix_keys.add(dk)

        remaining: deque[_EngineSubmission] = deque()
        while self._pending:
            sub = self._pending.popleft()
            if sub.future.cancelled():
                continue
            used = projected_used.get(sub.doc_key, 0)
            if sub.is_radix:
                if sub.doc_key not in active_radix_keys:
                    # Serialize un-sized distinct radix branches under tight byte caps to avoid concurrent spikes.
                    if self.max_cached_bytes is not None and (active_radix_keys or pending_new_radix_build):
                        remaining.append(sub)
                        continue
                    pending_new_radix_build = True
                if used < self.max_batch_size:
                    projected_used[sub.doc_key] = used + 1
                    active_radix_keys.add(sub.doc_key)
                    admitted.append(sub)
                else:
                    remaining.append(sub)
                continue
            if sub.is_chained:
                assert sub.sys_key is not None and sub.doc_store_key is not None
                sk = sub.sys_key
                dk_doc = sub.doc_store_key
                docs_set = active_docs_by_sys.setdefault(sk, set())
                if dk_doc not in docs_set:
                    if len(docs_set) >= self.max_cached_docs:
                        remaining.append(sub)
                        continue
                    if self.max_cached_bytes is not None and len(docs_set) >= 1:
                        mgr = self._chained_managers.get(sk)
                        known_bytes = mgr._doc_bytes.get(dk_doc) if mgr is not None else None
                        if known_bytes is None:
                            # Wait for active chained scheduler(s) before sizing an unknown doc under a byte cap.
                            remaining.append(sub)
                            continue
                        if active_bytes_by_sys.get(sk, 0) + known_bytes > self.max_cached_bytes:
                            remaining.append(sub)
                            continue
                    if mgr := self._chained_managers.get(sk):
                        known_b = mgr._doc_bytes.get(dk_doc)
                    else:
                        known_b = None
                    if known_b is None and sk in pending_new_build_by_sys and self.max_cached_bytes is not None:
                        remaining.append(sub)
                        continue
                if used < self.max_batch_size:
                    projected_used[sub.doc_key] = used + 1
                    if dk_doc not in docs_set:
                        docs_set.add(dk_doc)
                        mgr = self._chained_managers.get(sk)
                        known_b = mgr._doc_bytes.get(dk_doc) if mgr is not None else None
                        if known_b is not None:
                            active_bytes_by_sys[sk] = active_bytes_by_sys.get(sk, 0) + known_b
                        else:
                            pending_new_build_by_sys.add(sk)
                    admitted.append(sub)
                else:
                    remaining.append(sub)
                continue

            if used < self.max_batch_size:
                projected_used[sub.doc_key] = used + 1
                admitted.append(sub)
            else:
                remaining.append(sub)
        self._pending = remaining
        return admitted

    def _get_or_create_chained_manager(self, sys_key: str) -> "MultiDocChainedScheduler":
        import mlx.core as mx  # lazy

        with self._cond:
            mgr = self._chained_managers.get(sys_key)
            if mgr is not None:
                self._chained_managers.move_to_end(sys_key)
                return mgr
            while len(self._chained_managers) >= self.max_cached_systems:
                active_sys = {k.split(":", 2)[1] for k in self._schedulers if k.startswith("chain:")}
                ev_sys = next((k for k in self._chained_managers if k not in active_sys), None)
                if ev_sys is None:
                    break
                ev_mgr = self._chained_managers.pop(ev_sys)
                self._retired_chained_sys_builds += int(ev_mgr.system_builds)
                self._retired_chained_sys_hits += int(ev_mgr.system_cache_hits)
                self._retired_chained_doc_builds += int(ev_mgr.doc_builds)
                self._retired_chained_doc_lru_hits += int(ev_mgr.doc_lru_hits)
                self._retired_chained_doc_store_hits += int(ev_mgr.doc_store_hits)
                self._retired_chained_doc_evictions += int(ev_mgr.doc_evictions)
                self._peak_chained_doc_bytes = max(self._peak_chained_doc_bytes, int(ev_mgr.peak_doc_bytes))
                del ev_mgr
                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()

            mgr = MultiDocChainedScheduler(
                self.model,
                store=self._store,
                model_id=self.model_id,
                kv_preset=self.kv_preset,
                sink_tokens=self.sink_tokens,
                max_batch_size=self.max_batch_size,
                prefill_chunk_size=self.prefill_chunk_size,
                max_cached_docs=self.max_cached_docs,
                max_cached_bytes_mb=self.max_cached_bytes_mb,
                eos_token_ids=self.eos_token_ids,
                attach_fused_decode=self.attach_fused_decode,
                flush_residual=True,
                in_place_slots=self.in_place_slots,
                adaptive_slots=self.adaptive_slots,
            )
            self._chained_managers[sys_key] = mgr
            return mgr

    def _build_or_load_scheduler(self, first_sub: _EngineSubmission) -> SharedPrefixSlotScheduler:
        import mlx.core as mx  # lazy
        from fermat.kv_quant import _extract_kv_cache_arrays, chunked_prefill_with_cache  # lazy

        if first_sub.is_radix:
            with self._cond:
                protected_ids: set[str] = set()
                for nids in self._active_radix_paths.values():
                    protected_ids.update(nids)
            leaf_node, path_caches = self._radix_tree.get_or_build_path(
                first_sub.radix_segments,
                segment_keys=first_sub.radix_seg_keys,
                protected_node_ids=list(protected_ids),
            )
            with self._cond:
                self._active_radix_paths[first_sub.doc_key] = tuple(n.node_id for n in leaf_node.chain())
                self._radix_stats_snap = self._radix_tree.stats()
            chained_tpl = make_chained_prefix_cache(
                path_caches,
                batch_size=1,
                model=self.model,
                attach_fused_decode=self.attach_fused_decode,
                flush_residual=False,
                backend=self.backend,
            )
            return SharedPrefixSlotScheduler(
                self.model,
                chained_tpl,
                eos_token_ids=self.eos_token_ids,
                max_batch_size=self.max_batch_size,
                prefill_chunk_size=self.prefill_chunk_size,
                attach_fused_decode=self.attach_fused_decode,
                in_place_slots=self.in_place_slots,
                adaptive_slots=self.adaptive_slots,
                backend=self.backend,
            )

        if first_sub.is_chained:
            assert first_sub.sys_key is not None and first_sub.doc_store_key is not None
            mgr = self._get_or_create_chained_manager(first_sub.sys_key)
            mgr.register_system(first_sub.sys_ids, sys_key=first_sub.sys_key)
            with self._cond:
                protected_docs = {
                    k.split(":", 2)[2]
                    for k in self._schedulers
                    if k.startswith(f"chain:{first_sub.sys_key}:")
                }
            _, delta = mgr.get_or_build_doc(
                first_sub.prefix_ids,
                doc_key=first_sub.doc_store_key,
                protected_keys=protected_docs,
            )
            with self._cond:
                self._peak_chained_doc_bytes = max(self._peak_chained_doc_bytes, int(mgr.peak_doc_bytes))
            assert mgr.system_cache is not None
            chained_tpl = make_chained_prefix_cache(
                [mgr.system_cache, delta],
                batch_size=1,
                model=self.model,
                attach_fused_decode=self.attach_fused_decode,
                flush_residual=False,
            )
            return SharedPrefixSlotScheduler(
                self.model,
                chained_tpl,
                eos_token_ids=self.eos_token_ids,
                max_batch_size=self.max_batch_size,
                prefill_chunk_size=self.prefill_chunk_size,
                attach_fused_decode=self.attach_fused_decode,
                in_place_slots=self.in_place_slots,
                adaptive_slots=self.adaptive_slots,
            )

        dk = first_sub.doc_key
        loaded = self._store.load_prompt_cache(dk, backend="mlx")
        if loaded is not None:
            with self._cond:
                self._prefix_cache_hits += 1
            pre_cache = loaded
        else:
            pre_cache, _ = attach_fermat_kv(
                self.model,
                preset=self.kv_preset,
                sink_tokens=self.sink_tokens,
                attach_fused_decode=self.attach_fused_decode,
            )
            pre_arr = mx.array([first_sub.prefix_ids], dtype=mx.int32)
            _, pre_cache = chunked_prefill_with_cache(
                self.model,
                pre_arr,
                cache=pre_cache,
                chunk_size=self.prefill_chunk_size,
            )
            arrs = _extract_kv_cache_arrays(pre_cache)
            if arrs:
                mx.eval(*arrs)
            self._store.save_prompt_cache(dk, pre_cache, flush_residual=self.flush_residual)
            if self.flush_residual:
                for entry in pre_cache:
                    if hasattr(entry, "flush_residual"):
                        entry.flush_residual()
            with self._cond:
                self._prefix_builds += 1

        return SharedPrefixSlotScheduler(
            self.model,
            pre_cache,
            eos_token_ids=self.eos_token_ids,
            max_batch_size=self.max_batch_size,
            prefill_chunk_size=self.prefill_chunk_size,
            attach_fused_decode=self.attach_fused_decode,
            in_place_slots=self.in_place_slots,
            adaptive_slots=self.adaptive_slots,
        )

    def _admit_into_scheduler(self, sched: SharedPrefixSlotScheduler, sub: _EngineSubmission) -> None:
        dk = sub.doc_key
        if sub.future.cancelled():
            return
        try:
            sched.admit_client(
                sub.suffix_ids,
                request_id=sub.request_id,
                max_tokens=sub.max_tokens,
                eos_token_ids=sub.eos_token_ids,
                sampler=sub.sampler,
                metadata=sub.metadata,
            )
            sub.prefix_ids = []  # free host int list once prefix cache & slot exist
            sub.sys_ids = []
            if dk not in self._inflight:
                self._inflight[dk] = {}
            self._inflight[dk][sub.request_id] = sub
            for rec in sched.retire_finished():
                fin_sub = self._inflight[dk].pop(rec.request_id, None)
                if fin_sub is not None and not fin_sub.future.done():
                    fin_sub.future.set_result(rec)
                with self._cond:
                    self._completed_count += 1
        except Exception as exc:
            if not sub.future.done():
                sub.future.set_exception(exc)

    def _admit_batch(self, subs: list[_EngineSubmission]) -> set[str]:
        created_keys: set[str] = set()
        for sub in subs:
            dk = sub.doc_key
            sched = self._schedulers.get(dk)
            if sched is None:
                try:
                    sched = self._build_or_load_scheduler(sub)
                except Exception as exc:
                    if not sub.future.done():
                        sub.future.set_exception(exc)
                    continue
                with self._cond:
                    self._schedulers[dk] = sched
                created_keys.add(dk)
            else:
                with self._cond:
                    self._prefix_coalesced_admissions += 1
                    if sub.is_chained:
                        self._chained_doc_coalesced_admissions += 1
                    if sub.is_radix:
                        self._radix_coalesced_admissions += 1
            self._admit_into_scheduler(sched, sub)
        return created_keys

    def _combined_kv_nbytes(self) -> dict[str, int]:
        entries: list[Any] = []
        for sch in list(self._schedulers.values()):
            src = sch.cache if sch.cache is not None else sch.prefix_cache
            entries.extend(src)
        for mgr in list(self._chained_managers.values()):
            if mgr.system_cache is not None:
                entries.extend(mgr.system_cache)
            for delta in list(mgr._doc_lru.values()):
                entries.extend(delta)
        entries.extend(self._radix_tree.resident_caches())
        return kv_cache_nbytes(entries) if entries else {"fermat": 0, "other": 0, "total": 0}

    def _worker_loop(self) -> None:
        import mlx.core as mx  # lazy

        try:
            while True:
                with self._cond:
                    while not self._pending and not self._schedulers and not self._closing:
                        self._cond.wait()
                    if self._closing and not self._wait_on_close:
                        break
                    if self._closing and self._wait_on_close and not self._pending and not self._schedulers:
                        break
                    to_admit = self._pop_admittable_locked()

                # Admit queued requests & immediately coalesce concurrent arrivals for newly built prefixes.
                if self._admit_batch(to_admit):
                    with self._cond:
                        extra_admit = self._pop_admittable_locked()
                    if extra_admit:
                        self._admit_batch(extra_admit)

                # Step active continuous-batch schedulers once cleanly.
                step_peak_kb = {"fermat": 0, "other": 0, "total": 0}
                active_total_slots = 0
                ran_step = False
                for dk, sched in list(self._schedulers.items()):
                    inflight_map = self._inflight.get(dk, {})
                    cancel_ids = [rid for rid, sub in inflight_map.items() if sub.future.cancelled()]
                    if cancel_ids:
                        for rec in sched.retire_finished(request_ids=cancel_ids):
                            inflight_map.pop(rec.request_id, None)

                    if sched.has_active:
                        ran_step = True
                        active_total_slots += sched.active_count
                        emitted = sched.step_batch()
                        for rid, tok_id in emitted.items():
                            sub = inflight_map.get(rid)
                            if sub is not None:
                                self._emit_token(sub, tok_id)
                        for rec in sched.retire_finished():
                            fin_sub = inflight_map.pop(rec.request_id, None)
                            if fin_sub is not None and not fin_sub.future.done():
                                fin_sub.future.set_result(rec)
                            with self._cond:
                                self._completed_count += 1

                    if not sched.has_active:
                        with self._cond:
                            more_waiting = any(s.doc_key == dk for s in self._pending)
                            if not more_waiting:
                                popped = self._schedulers.pop(dk, None)
                                if popped is not None:
                                    self._retired_slot_pool_hits += int(popped.slot_pool_hits)
                                    self._retired_trailing_trims += int(popped.trailing_trims)
                                    self._retired_slot_swaps += int(popped.slot_swaps)
                                    self._retired_compaction_copies += int(popped.compaction_copies)
                                self._inflight.pop(dk, None)
                                if dk.startswith("chain:"):
                                    _, s_k, _ = dk.split(":", 2)
                                    mgr = self._chained_managers.get(s_k)
                                    if mgr is not None:
                                        prot = {
                                            k.split(":", 2)[2]
                                            for k in self._schedulers
                                            if k.startswith(f"chain:{s_k}:")
                                        }
                                        mgr.enforce_budget(protected_keys=prot)
                                elif dk.startswith("radix:"):
                                    self._active_radix_paths.pop(dk, None)
                                    prot_ids = {
                                        nid
                                        for nids in self._active_radix_paths.values()
                                        for nid in nids
                                    }
                                    self._radix_tree.enforce_budget(protected_node_ids=list(prot_ids))
                                    self._radix_stats_snap = self._radix_tree.stats()
                        if hasattr(mx, "clear_cache"):
                            mx.clear_cache()

                if ran_step:
                    step_peak_kb = self._combined_kv_nbytes()
                total_kb = self._combined_kv_nbytes() if self._schedulers else {"fermat": 0, "other": 0, "total": 0}
                with self._cond:
                    self._last_kv_nbytes = total_kb
                    if step_peak_kb["total"] > self._peak_kv_nbytes["total"]:
                        self._peak_kv_nbytes = step_peak_kb
                    elif total_kb["total"] > self._peak_kv_nbytes["total"]:
                        self._peak_kv_nbytes = total_kb
                    if active_total_slots > self._peak_batch_size:
                        self._peak_batch_size = active_total_slots

        except BaseException as exc:
            with self._cond:
                self._fatal_error = exc
                rem_pending = list(self._pending)
                self._pending.clear()
                rem_inflight = [s for mp in self._inflight.values() for s in mp.values()]
                self._inflight.clear()
                self._schedulers.clear()
                self._cond.notify_all()
            for sub in rem_pending + rem_inflight:
                if not sub.future.done():
                    sub.future.set_exception(RuntimeError(f"ContinuousBatchEngine worker failed: {exc}"))
        finally:
            # On wait=False shutdown, cancel/abort remaining futures cleanly.
            with self._cond:
                rem_pending = list(self._pending)
                self._pending.clear()
                rem_inflight = [s for mp in self._inflight.values() for s in mp.values()]
                self._inflight.clear()
                self._schedulers.clear()
                self._cond.notify_all()
            for sub in rem_pending + rem_inflight:
                if not sub.future.done():
                    sub.future.set_exception(RuntimeError("ContinuousBatchEngine closed before completion"))


class MultiDocChainedScheduler:
    """LRU multi-document chained-prefix manager sharing one persistent ``1×`` SystemPolicy KIVI cache.

    Holds a single ``flush_residual``-aligned ``SystemPolicy`` cache permanently in unified RAM
    while managing an LRU-bounded pool of document delta caches built atop ``SystemPolicy`` via
    :func:`prefill_prefix_segment` (optionally backed by :class:`fermat.doc_cache.DocumentKVStore`).
    Switching ``DocA -> DocB -> DocA`` reuses hot document deltas without recomputing ``SystemPolicy``
    and runs batched queries through :class:`SharedPrefixSlotScheduler` over
    :class:`fermat.kv_quant.ChainedPrefixKVCache`.
    """

    def __init__(
        self,
        model: Any,
        system_prefix_tokens: Optional[Sequence[int] | Any] = None,
        *,
        system_cache: Optional[Sequence[Any]] = None,
        store: Optional[Any] = None,
        model_id: str = "local-mlx",
        kv_preset: str = "balanced_3_16b",
        sink_tokens: int = 4,
        max_batch_size: int = 4,
        prefill_chunk_size: int = 256,
        max_cached_docs: int = 2,
        max_cached_bytes_mb: Optional[float] = None,
        eos_token_ids: Optional[Sequence[int] | int] = None,
        attach_fused_decode: bool = True,
        flush_residual: bool = True,
        in_place_slots: bool = True,
        adaptive_slots: bool = True,
    ) -> None:
        if int(max_batch_size) < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
        if int(prefill_chunk_size) < 1:
            raise ValueError(f"prefill_chunk_size must be >= 1, got {prefill_chunk_size}")
        if int(max_cached_docs) < 1:
            raise ValueError(f"max_cached_docs must be >= 1, got {max_cached_docs}")
        if max_cached_bytes_mb is not None and float(max_cached_bytes_mb) <= 0.0:
            raise ValueError(f"max_cached_bytes_mb must be > 0 when set, got {max_cached_bytes_mb}")
        self.model = model
        self._store = store
        self.model_id = str(model_id)
        self.kv_preset = str(kv_preset)
        self.sink_tokens = int(sink_tokens)
        self.max_batch_size = int(max_batch_size)
        self.prefill_chunk_size = int(prefill_chunk_size)
        self.max_cached_docs = int(max_cached_docs)
        self.max_cached_bytes_mb: Optional[float] = float(max_cached_bytes_mb) if max_cached_bytes_mb is not None else None
        self.max_cached_bytes: Optional[int] = (
            int(round(float(max_cached_bytes_mb) * (1024**2))) if max_cached_bytes_mb is not None else None
        )
        self.attach_fused_decode = bool(attach_fused_decode)
        self.flush_residual = bool(flush_residual)
        self.in_place_slots = bool(in_place_slots)
        self.adaptive_slots = bool(adaptive_slots) and self.in_place_slots
        if eos_token_ids is None:
            self.eos_token_ids: Optional[set[int]] = None
        elif isinstance(eos_token_ids, int):
            self.eos_token_ids = {int(eos_token_ids)}
        else:
            self.eos_token_ids = {int(t) for t in eos_token_ids}

        self._sys_config = {
            "kind": "chained_system_v1",
            "kv_preset": self.kv_preset,
            "sink_tokens": self.sink_tokens,
            "flush_residual": self.flush_residual,
        }
        self._system_cache: Optional[list[Any]] = None
        self._system_key: Optional[str] = None
        self._doc_lru: OrderedDict[str, list[Any]] = OrderedDict()
        self._doc_bytes: dict[str, int] = {}
        self._doc_fermat_bytes: dict[str, int] = {}
        self._doc_other_bytes: dict[str, int] = {}
        self._doc_token_lens: dict[str, int] = {}
        self._doc_labels: dict[str, str] = {}

        # Telemetry counters
        self.system_builds: int = 0
        self.system_cache_hits: int = 0
        self.doc_builds: int = 0
        self.doc_lru_hits: int = 0
        self.doc_store_hits: int = 0
        self.doc_evictions: int = 0
        self.cached_doc_bytes: int = 0
        self.peak_doc_bytes: int = 0
        self.total_requests: int = 0
        self.slot_pool_hits: int = 0
        self.trailing_trims: int = 0
        self.slot_swaps: int = 0
        self.compaction_copies: int = 0
        self._peak_doc_resident_count: int = 0
        self._peak_kv_nbytes: dict[str, int] = {"fermat": 0, "other": 0, "total": 0}
        self._next_req_seq: int = 0

        if system_cache is not None or system_prefix_tokens is not None:
            self.register_system(system_prefix_tokens, system_cache=system_cache)

    @property
    def system_cache(self) -> Optional[list[Any]]:
        return self._system_cache

    @property
    def system_key(self) -> Optional[str]:
        return self._system_key

    @property
    def cached_doc_keys(self) -> list[str]:
        return list(self._doc_lru.keys())

    def _update_peak_kv(self, extra_entries: Sequence[Any] = ()) -> None:
        all_entries: list[Any] = list(self._system_cache) if self._system_cache is not None else []
        for delta in self._doc_lru.values():
            all_entries.extend(delta)
        all_entries.extend(extra_entries)
        kb = kv_cache_nbytes(all_entries) if all_entries else {"fermat": 0, "other": 0, "total": 0}
        if kb["total"] > self._peak_kv_nbytes["total"]:
            self._peak_kv_nbytes = kb

    def register_system(
        self,
        system_prefix_tokens: Optional[Sequence[int] | Any] = None,
        *,
        system_cache: Optional[Sequence[Any]] = None,
        sys_key: Optional[str] = None,
    ) -> list[Any]:
        """Build or bind the persistent ``1×`` SystemPolicy cache once."""
        import mlx.core as mx  # lazy
        import numpy as np  # lazy
        from fermat.kv_quant import _extract_kv_cache_arrays, chunked_prefill_with_cache  # lazy

        if system_cache is not None:
            cache_list = list(system_cache)
            if system_prefix_tokens is not None:
                sys_ids = _normalize_token_list(system_prefix_tokens, name="system_prefix_tokens")
                resolved_sys_key = _normalize_store_key(
                    sys_key,
                    np.asarray(sys_ids, dtype=np.int32).tobytes(),
                    model_id=self.model_id,
                    config=self._sys_config,
                )
            else:
                off_sum = sum(int(getattr(c, "offset", 0) or 0) for c in cache_list if c is not None)
                resolved_sys_key = _normalize_store_key(
                    sys_key,
                    f"external:{len(cache_list)}:{off_sum}".encode("utf-8"),
                    model_id=self.model_id,
                    config=self._sys_config,
                )
            if self._system_key != resolved_sys_key:
                self._doc_lru.clear()
                self._doc_bytes.clear()
                self._doc_fermat_bytes.clear()
                self._doc_other_bytes.clear()
                self._doc_token_lens.clear()
                self.cached_doc_bytes = 0
            self._system_cache = cache_list
            self._system_key = resolved_sys_key
            self.system_cache_hits += 1
            self._update_peak_kv()
            return self._system_cache

        if system_prefix_tokens is None:
            raise ValueError("register_system requires system_prefix_tokens or system_cache")
        sys_ids = _normalize_token_list(system_prefix_tokens, name="system_prefix_tokens")
        resolved_sys_key = _normalize_store_key(
            sys_key,
            np.asarray(sys_ids, dtype=np.int32).tobytes(),
            model_id=self.model_id,
            config=self._sys_config,
        )
        if self._system_cache is not None and self._system_key == resolved_sys_key:
            self.system_cache_hits += 1
            return self._system_cache

        if self._system_key is not None and self._system_key != resolved_sys_key:
            self._doc_lru.clear()
            self._doc_bytes.clear()
            self._doc_fermat_bytes.clear()
            self._doc_other_bytes.clear()
            self._doc_token_lens.clear()
            self.cached_doc_bytes = 0

        loaded = self._store.load_prompt_cache(resolved_sys_key, backend="mlx") if self._store is not None else None
        if loaded is not None:
            self._system_cache = loaded
            self.system_cache_hits += 1
        else:
            sys_c, _ = attach_fermat_kv(
                self.model,
                preset=self.kv_preset,
                sink_tokens=self.sink_tokens,
                attach_fused_decode=self.attach_fused_decode,
            )
            sys_arr = mx.array([sys_ids], dtype=mx.int32)
            _, sys_c = chunked_prefill_with_cache(
                self.model,
                sys_arr,
                cache=sys_c,
                chunk_size=self.prefill_chunk_size,
            )
            if self.flush_residual:
                for entry in sys_c:
                    if hasattr(entry, "flush_residual"):
                        entry.flush_residual()
            arrs = _extract_kv_cache_arrays(sys_c)
            if arrs:
                mx.eval(*arrs)
            if self._store is not None:
                self._store.save_prompt_cache(resolved_sys_key, sys_c, flush_residual=self.flush_residual)
            self._system_cache = sys_c
            self.system_builds += 1

        self._system_key = resolved_sys_key
        self._update_peak_kv()
        return self._system_cache

    def _compute_doc_key(self, doc_ids: list[int], *, doc_key: Optional[str] = None) -> str:
        import numpy as np  # lazy

        assert self._system_key is not None
        return _normalize_store_key(
            doc_key,
            np.asarray(doc_ids, dtype=np.int32).tobytes(),
            model_id=self.model_id,
            config={
                "kind": "chained_delta_v1",
                "sys_key": self._system_key,
                "kv_preset": self.kv_preset,
                "sink_tokens": self.sink_tokens,
                "flush_residual": self.flush_residual,
            },
        )

    def _evict_one_lru_doc(self, protected: set[str]) -> bool:
        ev_key = next((k for k in self._doc_lru if k not in protected), None)
        if ev_key is None:
            return False
        self._doc_lru.pop(ev_key, None)
        ev_bytes = self._doc_bytes.pop(ev_key, 0)
        self._doc_fermat_bytes.pop(ev_key, None)
        self._doc_other_bytes.pop(ev_key, None)
        self._doc_token_lens.pop(ev_key, None)
        self.cached_doc_bytes = max(0, self.cached_doc_bytes - ev_bytes)
        self.doc_evictions += 1
        return True

    def _estimate_new_doc_bytes(self, n_tokens: int) -> int:
        if self.max_cached_bytes is None or not self._doc_bytes:
            return 0
        known_tok = sum(self._doc_token_lens.get(k, 0) for k in self._doc_bytes)
        fermat_sum = sum(self._doc_fermat_bytes.get(k, 0) for k in self._doc_bytes)
        other_max = max((self._doc_other_bytes.get(k, 0) for k in self._doc_bytes), default=0)
        est_fermat = int(round((fermat_sum / float(known_tok)) * max(1, n_tokens))) if known_tok > 0 else 0
        return est_fermat + other_max

    def _pre_evict_before_admit(self, protected: set[str], *, est_new_bytes: int) -> None:
        import mlx.core as mx  # lazy

        pre_ev = False
        while len(self._doc_lru) >= self.max_cached_docs:
            if not self._evict_one_lru_doc(protected):
                break
            pre_ev = True
        if self.max_cached_bytes is not None:
            while len(self._doc_lru) >= 1 and (
                self.cached_doc_bytes >= self.max_cached_bytes
                or (est_new_bytes > 0 and self.cached_doc_bytes + est_new_bytes > self.max_cached_bytes)
            ):
                if not self._evict_one_lru_doc(protected):
                    break
                pre_ev = True
        if pre_ev and hasattr(mx, "clear_cache"):
            mx.clear_cache()

    def enforce_budget(self, *, protected_keys: Sequence[str] = ()) -> int:
        """Evict oldest unprotected LRU document deltas until doc count and byte budget fit."""
        import mlx.core as mx  # lazy

        prot = {str(k) for k in protected_keys}
        evicted = 0
        while len(self._doc_lru) > self.max_cached_docs:
            if not self._evict_one_lru_doc(prot):
                break
            evicted += 1
        if self.max_cached_bytes is not None:
            while len(self._doc_lru) > 1 and self.cached_doc_bytes > self.max_cached_bytes:
                if not self._evict_one_lru_doc(prot):
                    break
                evicted += 1
        if evicted > 0 and hasattr(mx, "clear_cache"):
            mx.clear_cache()
        return evicted

    def get_or_build_doc(
        self,
        doc_tokens: Sequence[int] | Any,
        *,
        doc_id: Optional[str] = None,
        doc_key: Optional[str] = None,
        protected_keys: Sequence[str] = (),
    ) -> tuple[str, list[Any]]:
        """Fetch an LRU-cached document delta cache or build it atop ``SystemPolicy`` without recomputing system."""
        if self._system_cache is None or self._system_key is None:
            raise RuntimeError("SystemPolicy cache is not initialized; pass system_prefix_tokens or call register_system()")

        import mlx.core as mx  # lazy

        doc_ids = _normalize_token_list(doc_tokens, name="doc_tokens")
        resolved_doc_key = self._compute_doc_key(doc_ids, doc_key=doc_key)
        if doc_id is not None:
            self._doc_labels[resolved_doc_key] = str(doc_id)

        if resolved_doc_key in self._doc_lru:
            self._doc_lru.move_to_end(resolved_doc_key)
            self.doc_lru_hits += 1
            return resolved_doc_key, self._doc_lru[resolved_doc_key]

        prot_set = {str(k) for k in protected_keys} | {resolved_doc_key}
        self._pre_evict_before_admit(prot_set, est_new_bytes=self._estimate_new_doc_bytes(len(doc_ids)))
        delta = self._store.load_prompt_cache(resolved_doc_key, backend="mlx") if self._store is not None else None
        if delta is not None:
            self.doc_store_hits += 1
        else:
            delta = prefill_prefix_segment(
                self.model,
                [self._system_cache],
                mx.array([doc_ids], dtype=mx.int32),
                chunk_size=self.prefill_chunk_size,
                flush_residual=self.flush_residual,
                attach_fused_decode=self.attach_fused_decode,
            )
            self.doc_builds += 1
            if self._store is not None:
                self._store.save_prompt_cache(resolved_doc_key, delta, flush_residual=self.flush_residual)

        nb = kv_cache_nbytes(delta)
        delta_bytes = int(nb["total"])
        self._doc_lru[resolved_doc_key] = delta
        self._doc_bytes[resolved_doc_key] = delta_bytes
        self._doc_fermat_bytes[resolved_doc_key] = int(nb["fermat"])
        self._doc_other_bytes[resolved_doc_key] = int(nb["other"])
        self._doc_token_lens[resolved_doc_key] = len(doc_ids)
        self.cached_doc_bytes += delta_bytes
        self._doc_lru.move_to_end(resolved_doc_key)

        self.enforce_budget(protected_keys=list(prot_set))
        self.peak_doc_bytes = max(self.peak_doc_bytes, self.cached_doc_bytes)
        self._peak_doc_resident_count = max(self._peak_doc_resident_count, len(self._doc_lru))
        self._update_peak_kv()
        return resolved_doc_key, delta

    def make_doc_cache(
        self,
        doc_tokens: Sequence[int] | Any,
        *,
        batch_size: int = 1,
        left_padding: Optional[Sequence[int]] = None,
        doc_id: Optional[str] = None,
    ) -> list[Any]:
        """Return a batched ``ChainedPrefixKVCache`` sharing ``[SystemPolicy, doc_delta]``."""
        _, delta = self.get_or_build_doc(doc_tokens, doc_id=doc_id)
        assert self._system_cache is not None
        return make_chained_prefix_cache(
            [self._system_cache, delta],
            batch_size=batch_size,
            left_padding=left_padding,
            model=self.model,
            attach_fused_decode=self.attach_fused_decode,
            flush_residual=self.flush_residual,
        )

    def _next_request_id(self) -> str:
        rid = f"chain-req-{self._next_req_seq}"
        self._next_req_seq += 1
        return rid

    def _normalize_doc_request(
        self, item: Any, default_max_tokens: int
    ) -> tuple[str, list[int], int, Optional[Sequence[int] | int], Optional[Callable[[Any], Any]], dict[str, Any]]:
        if isinstance(item, Mapping):
            rid = str(item["request_id"]) if item.get("request_id") is not None else self._next_request_id()
            sids = _normalize_token_list(item["suffix_tokens"], name="suffix_tokens")
            mt = int(item.get("max_tokens", default_max_tokens))
            eos = item.get("eos_token_ids", self.eos_token_ids)
            sampler = item.get("sampler")
            meta = dict(item.get("metadata") or {})
            return rid, sids, mt, eos, sampler, meta
        if isinstance(item, tuple) and len(item) == 3 and isinstance(item[0], str):
            rid = item[0]
            sids = _normalize_token_list(item[1], name="suffix_tokens")
            mt = int(item[2])
            return rid, sids, mt, self.eos_token_ids, None, {}
        rid = self._next_request_id()
        sids = _normalize_token_list(item, name="suffix_tokens")
        return rid, sids, int(default_max_tokens), self.eos_token_ids, None, {}

    def serve_doc_batch(
        self,
        doc_tokens: Sequence[int] | Any,
        requests: Sequence[Any],
        *,
        doc_id: Optional[str] = None,
        max_tokens: int = 32,
        in_place_slots: Optional[bool] = None,
        adaptive_slots: Optional[bool] = None,
    ) -> list[ScheduledClientResult]:
        """Serve 1 or more divergent client queries against ``[SystemPolicy, doc_tokens]`` via adaptive continuous batching."""
        if not requests:
            return []
        import mlx.core as mx  # lazy

        _, delta = self.get_or_build_doc(doc_tokens, doc_id=doc_id)
        assert self._system_cache is not None
        chained_tpl = make_chained_prefix_cache(
            [self._system_cache, delta],
            batch_size=1,
            model=self.model,
            attach_fused_decode=self.attach_fused_decode,
            flush_residual=False,
        )
        ip = self.in_place_slots if in_place_slots is None else bool(in_place_slots)
        ad = self.adaptive_slots if adaptive_slots is None else bool(adaptive_slots)
        parsed = [self._normalize_doc_request(r, max_tokens) for r in requests]
        sched = SharedPrefixSlotScheduler(
            self.model,
            chained_tpl,
            eos_token_ids=self.eos_token_ids,
            max_batch_size=self.max_batch_size,
            prefill_chunk_size=self.prefill_chunk_size,
            attach_fused_decode=self.attach_fused_decode,
            in_place_slots=ip,
            adaptive_slots=ad,
        )
        completed: dict[str, ScheduledClientResult] = {}
        qi = 0
        while qi < len(parsed) or sched.has_active:
            while qi < len(parsed) and (sched.free_slots or 0) > 0:
                rid, sids, mt, eos, sampler, meta = parsed[qi]
                sched.admit_client(
                    sids,
                    request_id=rid,
                    max_tokens=mt,
                    eos_token_ids=eos,
                    sampler=sampler,
                    metadata=meta,
                )
                qi += 1
            if sched.cache is not None:
                self._update_peak_kv(sched.cache)
            if sched.has_active:
                sched.step_batch()
            for rec in sched.retire_finished():
                completed[rec.request_id] = rec
        self.total_requests += len(parsed)
        self.slot_pool_hits += int(sched.slot_pool_hits)
        self.trailing_trims += int(sched.trailing_trims)
        self.slot_swaps += int(sched.slot_swaps)
        self.compaction_copies += int(sched.compaction_copies)
        ordered = [completed[rid] for rid, _, _, _, _, _ in parsed]
        del sched
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        return ordered

    def run_requests(
        self,
        requests: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int = 32,
    ) -> list[ScheduledClientResult]:
        """Execute an ordered stream of requests switching across multiple documents cleanly."""
        if not requests:
            return []
        if self._system_cache is None:
            first_sys = next((r.get("system_tokens") for r in requests if r.get("system_tokens") is not None), None)
            if first_sys is not None:
                self.register_system(first_sys)
            else:
                raise RuntimeError("SystemPolicy cache is not initialized")

        # Group maximal consecutive runs sharing identical document tokens while preserving switch order.
        runs: list[tuple[str, list[int], Optional[str], list[Mapping[str, Any]]]] = []
        for req in requests:
            d_ids = _normalize_token_list(req["doc_tokens"], name="doc_tokens")
            d_id = str(req["doc_id"]) if req.get("doc_id") is not None else None
            d_key = self._compute_doc_key(d_ids)
            if runs and runs[-1][0] == d_key:
                runs[-1][3].append(req)
            else:
                runs.append((d_key, d_ids, d_id, [req]))

        out: list[ScheduledClientResult] = []
        for _, d_ids, d_id, grp in runs:
            out.extend(self.serve_doc_batch(d_ids, grp, doc_id=d_id, max_tokens=max_tokens))
        return out

    def kv_nbytes(self) -> dict[str, int]:
        all_entries: list[Any] = list(self._system_cache) if self._system_cache is not None else []
        for delta in self._doc_lru.values():
            all_entries.extend(delta)
        return kv_cache_nbytes(all_entries) if all_entries else {"fermat": 0, "other": 0, "total": 0}

    def clear_docs(self) -> None:
        """Evict all cached document deltas while keeping persistent ``SystemPolicy`` cache intact."""
        import mlx.core as mx  # lazy

        self._doc_lru.clear()
        self._doc_bytes.clear()
        self._doc_fermat_bytes.clear()
        self._doc_other_bytes.clear()
        self._doc_token_lens.clear()
        self.cached_doc_bytes = 0
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

    def stats(self) -> dict[str, Any]:
        return {
            "system_builds": self.system_builds,
            "system_cache_hits": self.system_cache_hits,
            "doc_builds": self.doc_builds,
            "doc_lru_hits": self.doc_lru_hits,
            "doc_store_hits": self.doc_store_hits,
            "doc_evictions": self.doc_evictions,
            "cached_doc_count": len(self._doc_lru),
            "cached_doc_keys": list(self._doc_lru.keys()),
            "cached_doc_bytes": self.cached_doc_bytes,
            "peak_doc_bytes": self.peak_doc_bytes,
            "max_cached_bytes": self.max_cached_bytes,
            "max_cached_bytes_mb": self.max_cached_bytes_mb,
            "peak_doc_resident_count": self._peak_doc_resident_count,
            "max_cached_docs": self.max_cached_docs,
            "total_requests": self.total_requests,
            "slot_pool_hits": self.slot_pool_hits,
            "trailing_trims": self.trailing_trims,
            "slot_swaps": self.slot_swaps,
            "compaction_copies": self.compaction_copies,
            "kv_nbytes": self.kv_nbytes(),
            "peak_kv_nbytes": dict(self._peak_kv_nbytes),
        }


@dataclass
class RadixPrefixNode:
    """One prefix delta node in a generalized :class:`RadixPrefixKVTree` (depth ``>= 1``)."""

    node_id: str
    tokens: tuple[int, ...]
    depth: int
    seg_hash: str
    store_key: str
    parent: Optional["RadixPrefixNode"] = None
    children: dict[int, "RadixPrefixNode"] = field(default_factory=dict)
    cache_segment: Optional[list[Any]] = None
    fermat_bytes: int = 0
    other_bytes: int = 0
    nbytes: int = 0
    last_access_seq: int = 0
    label: Optional[str] = None

    @property
    def is_resident(self) -> bool:
        return self.cache_segment is not None

    @property
    def token_count(self) -> int:
        return len(self.tokens)

    def chain(self) -> list["RadixPrefixNode"]:
        """Ordered ancestor-to-self nodes excluding the empty tree root."""
        nodes: list[RadixPrefixNode] = []
        cur: Optional[RadixPrefixNode] = self
        while cur is not None and cur.parent is not None:
            nodes.append(cur)
            cur = cur.parent
        nodes.reverse()
        return nodes

    def path_caches(self) -> list[list[Any]]:
        """Ordered resident ``B=1`` KV delta caches from depth 1 down to ``self``."""
        out: list[list[Any]] = []
        for node in self.chain():
            if node.cache_segment is None:
                raise RuntimeError(f"RadixPrefixNode {node.node_id!r} at depth {node.depth} is not resident")
            out.append(node.cache_segment)
        return out

    def total_prefix_len(self) -> int:
        return sum(len(n.tokens) for n in self.chain())


class RadixPrefixKVTree:
    """Generalized multi-level (``n >= 1``) radix KV cache tree with flush-aligned splitting & byte LRU.

    Supports arbitrary prefix hierarchy depth (e.g. ``TenantPolicy -> Corpus -> SubDoc``), dynamic
    longest-common-prefix (LCP) splitting via :func:`~fermat.kv_quant.split_kivi_cache_segment`,
    leaf-first LRU eviction bounded by both node count and unified-RAM bytes (``max_cached_bytes_mb``),
    optional :class:`~fermat.doc_cache.DocumentKVStore` disk backing, and pure-MLX non-Metal execution.
    """

    def __init__(
        self,
        model: Any,
        *,
        store: Optional[Any] = None,
        model_id: str = "local-mlx",
        kv_preset: str = "balanced_3_16b",
        sink_tokens: int = 4,
        max_batch_size: int = 4,
        prefill_chunk_size: int = 256,
        max_cached_nodes: int = 16,
        max_cached_bytes_mb: Optional[float] = None,
        eos_token_ids: Optional[Sequence[int] | int] = None,
        attach_fused_decode: bool = True,
        flush_residual: bool = True,
        in_place_slots: bool = True,
        adaptive_slots: bool = True,
        backend: str = "auto",
    ) -> None:
        if int(max_batch_size) < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
        if int(prefill_chunk_size) < 1:
            raise ValueError(f"prefill_chunk_size must be >= 1, got {prefill_chunk_size}")
        if int(max_cached_nodes) < 1:
            raise ValueError(f"max_cached_nodes must be >= 1, got {max_cached_nodes}")
        if max_cached_bytes_mb is not None and float(max_cached_bytes_mb) <= 0.0:
            raise ValueError(f"max_cached_bytes_mb must be > 0 when set, got {max_cached_bytes_mb}")

        self.model = model
        self._store = store
        self.model_id = str(model_id)
        self.kv_preset = str(kv_preset)
        self.sink_tokens = int(sink_tokens)
        self.max_batch_size = int(max_batch_size)
        self.prefill_chunk_size = int(prefill_chunk_size)
        self.max_cached_nodes = int(max_cached_nodes)
        self.max_cached_bytes_mb: Optional[float] = float(max_cached_bytes_mb) if max_cached_bytes_mb is not None else None
        self.max_cached_bytes: Optional[int] = (
            int(round(float(max_cached_bytes_mb) * (1024**2))) if max_cached_bytes_mb is not None else None
        )
        self.attach_fused_decode = bool(attach_fused_decode)
        self.flush_residual = bool(flush_residual)
        self.in_place_slots = bool(in_place_slots)
        self.adaptive_slots = bool(adaptive_slots) and self.in_place_slots
        self.backend = str(backend)
        if eos_token_ids is None:
            self.eos_token_ids: Optional[set[int]] = None
        elif isinstance(eos_token_ids, int):
            self.eos_token_ids = {int(eos_token_ids)}
        else:
            self.eos_token_ids = {int(t) for t in eos_token_ids}

        self._radix_cfg = {
            "kind": "radix_tree_v1",
            "kv_preset": self.kv_preset,
            "sink_tokens": self.sink_tokens,
            "flush_residual": self.flush_residual,
        }
        self._root = RadixPrefixNode(
            node_id="root",
            tokens=(),
            depth=0,
            seg_hash="",
            store_key="",
            parent=None,
        )
        self._nodes_by_id: dict[str, RadixPrefixNode] = {}
        self._resident_bytes: int = 0
        self.peak_resident_bytes: int = 0
        self._access_seq: int = 0
        self._node_seq: int = 0
        self._next_req_seq: int = 0

        # Telemetry
        self.node_builds: int = 0
        self.node_hits: int = 0
        self.node_store_hits: int = 0
        self.node_evictions: int = 0
        self.node_splits: int = 0
        self.max_depth_seen: int = 0
        self.total_requests: int = 0
        self.slot_pool_hits: int = 0
        self.trailing_trims: int = 0
        self.slot_swaps: int = 0
        self.compaction_copies: int = 0
        self._peak_kv_nbytes: dict[str, int] = {"fermat": 0, "other": 0, "total": 0}

    @property
    def resident_bytes(self) -> int:
        return self._resident_bytes

    @property
    def resident_node_count(self) -> int:
        return sum(1 for n in self._nodes_by_id.values() if n.is_resident)

    @property
    def total_node_count(self) -> int:
        return len(self._nodes_by_id)

    def _next_node_id(self) -> str:
        self._node_seq += 1
        return f"rx-{self._node_seq}"

    def _next_access_seq(self) -> int:
        self._access_seq += 1
        return self._access_seq

    @staticmethod
    def _lcp(a: tuple[int, ...], b: tuple[int, ...]) -> int:
        lim = min(len(a), len(b))
        i = 0
        while i < lim and a[i] == b[i]:
            i += 1
        return i

    def _seg_hash(self, seg_tokens: tuple[int, ...], explicit_key: Optional[str] = None) -> str:
        import numpy as np  # lazy

        return _normalize_store_key(
            explicit_key,
            np.asarray(seg_tokens, dtype=np.int32).tobytes(),
            model_id=self.model_id,
            config=self._radix_cfg,
            key_name="segment_key",
        )

    def _path_store_key(self, chain_nodes: Sequence[RadixPrefixNode]) -> str:
        from fermat.doc_cache import make_radix_path_key  # lazy

        return make_radix_path_key(
            [n.seg_hash for n in chain_nodes],
            model_id=self.model_id,
            config=self._radix_cfg,
        )

    def _refresh_subtree_meta(self, node: RadixPrefixNode) -> None:
        assert node.parent is not None
        node.depth = node.parent.depth + 1
        if node.depth > self.max_depth_seen:
            self.max_depth_seen = node.depth
        node.store_key = self._path_store_key(node.chain())
        for ch in node.children.values():
            self._refresh_subtree_meta(ch)

    def _update_peak_kv(self, extra_entries: Sequence[Any] = ()) -> None:
        all_entries = self.resident_caches()
        all_entries.extend(extra_entries)
        kb = kv_cache_nbytes(all_entries) if all_entries else {"fermat": 0, "other": 0, "total": 0}
        if kb["total"] > self._peak_kv_nbytes["total"]:
            self._peak_kv_nbytes = kb

    def _build_segment_from_caches(
        self,
        parent_caches: list[list[Any]],
        seg_tokens: tuple[int, ...],
    ) -> list[Any]:
        import mlx.core as mx  # lazy
        from fermat.kv_quant import _extract_kv_cache_arrays, chunked_prefill_with_cache  # lazy

        if not parent_caches:
            seg_c, _ = attach_fermat_kv(
                self.model,
                preset=self.kv_preset,
                sink_tokens=self.sink_tokens,
                attach_fused_decode=self.attach_fused_decode,
            )
            _, seg_c = chunked_prefill_with_cache(
                self.model,
                mx.array([list(seg_tokens)], dtype=mx.int32),
                cache=seg_c,
                chunk_size=self.prefill_chunk_size,
            )
            if self.flush_residual:
                for entry in seg_c:
                    if hasattr(entry, "flush_residual"):
                        entry.flush_residual()
            arrs = _extract_kv_cache_arrays(seg_c)
            if arrs:
                mx.eval(*arrs)
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            return seg_c
        return prefill_prefix_segment(
            self.model,
            parent_caches,
            mx.array([list(seg_tokens)], dtype=mx.int32),
            chunk_size=self.prefill_chunk_size,
            flush_residual=self.flush_residual,
            attach_fused_decode=self.attach_fused_decode,
            backend=self.backend,
        )

    def _estimate_new_node_bytes(self, n_tokens: int) -> int:
        res_nodes = [n for n in self._nodes_by_id.values() if n.is_resident]
        if self.max_cached_bytes is None or not res_nodes:
            return 0
        known_tok = sum(n.token_count for n in res_nodes)
        fermat_sum = sum(n.fermat_bytes for n in res_nodes)
        other_max = max((n.other_bytes for n in res_nodes), default=0)
        est_fermat = int(round((fermat_sum / float(known_tok)) * max(1, n_tokens))) if known_tok > 0 else 0
        return est_fermat + other_max

    @staticmethod
    def _has_resident_child(node: RadixPrefixNode) -> bool:
        return any(ch.is_resident or RadixPrefixKVTree._has_resident_child(ch) for ch in node.children.values())

    def _evict_one_lru_leaf(self, protected: set[str]) -> bool:
        candidates = [
            n
            for n in self._nodes_by_id.values()
            if n.is_resident and n.node_id not in protected and not self._has_resident_child(n)
        ]
        if not candidates:
            return False
        victim = min(candidates, key=lambda n: (n.last_access_seq, n.node_id))
        victim.cache_segment = None
        self._resident_bytes = max(0, self._resident_bytes - victim.nbytes)
        victim.fermat_bytes = 0
        victim.other_bytes = 0
        victim.nbytes = 0
        self.node_evictions += 1

        # Prune dead leaf nodes upward while keeping ancestor structure for any sibling subtrees.
        cur: Optional[RadixPrefixNode] = victim
        while cur is not None and cur is not self._root and not cur.is_resident and not cur.children:
            par = cur.parent
            if par is not None and cur.tokens:
                par.children.pop(cur.tokens[0], None)
            self._nodes_by_id.pop(cur.node_id, None)
            cur = par
        return True

    def enforce_budget(self, *, protected_node_ids: Sequence[str] = ()) -> int:
        """Evict oldest unprotected resident leaves until node count and byte budget fit."""
        import mlx.core as mx  # lazy

        prot: set[str] = set()
        for nid in protected_node_ids:
            node = self._nodes_by_id.get(str(nid))
            while node is not None and node is not self._root:
                prot.add(node.node_id)
                node = node.parent

        evicted = 0
        while self.resident_node_count > self.max_cached_nodes:
            if not self._evict_one_lru_leaf(prot):
                break
            evicted += 1
        if self.max_cached_bytes is not None:
            while self.resident_node_count > 1 and self._resident_bytes > self.max_cached_bytes:
                if not self._evict_one_lru_leaf(prot):
                    break
                evicted += 1
        if evicted > 0 and hasattr(mx, "clear_cache"):
            mx.clear_cache()
        return evicted

    def _pre_evict_before_admit(self, protected: set[str], *, est_new_bytes: int) -> None:
        import mlx.core as mx  # lazy

        pre_ev = False
        while self.resident_node_count >= self.max_cached_nodes:
            if not self._evict_one_lru_leaf(protected):
                break
            pre_ev = True
        if self.max_cached_bytes is not None:
            while self.resident_node_count >= 1 and (
                self._resident_bytes >= self.max_cached_bytes
                or (est_new_bytes > 0 and self._resident_bytes + est_new_bytes > self.max_cached_bytes)
            ):
                if not self._evict_one_lru_leaf(protected):
                    break
                pre_ev = True
        if pre_ev and hasattr(mx, "clear_cache"):
            mx.clear_cache()

    def _set_node_cache(self, node: RadixPrefixNode, cache_segment: list[Any]) -> None:
        if node.is_resident:
            self._resident_bytes = max(0, self._resident_bytes - node.nbytes)
        nb = kv_cache_nbytes(cache_segment)
        node.cache_segment = cache_segment
        node.fermat_bytes = int(nb["fermat"])
        node.other_bytes = int(nb["other"])
        node.nbytes = int(nb["total"])
        self._resident_bytes += node.nbytes
        if self._resident_bytes > self.peak_resident_bytes:
            self.peak_resident_bytes = self._resident_bytes

    def _ensure_node_resident(self, node: RadixPrefixNode, protected: set[str]) -> list[Any]:
        node.last_access_seq = self._next_access_seq()
        if node.cache_segment is not None:
            self.node_hits += 1
            return node.cache_segment

        assert node.parent is not None
        prot_with_anc = set(protected) | {n.node_id for n in node.chain()}
        self._pre_evict_before_admit(prot_with_anc, est_new_bytes=self._estimate_new_node_bytes(node.token_count))
        loaded = self._store.load_prompt_cache(node.store_key, backend="mlx") if self._store is not None else None
        if loaded is not None:
            self.node_store_hits += 1
            seg_cache = loaded
        else:
            parent_caches = node.parent.path_caches() if node.parent is not self._root else []
            seg_cache = self._build_segment_from_caches(parent_caches, node.tokens)
            self.node_builds += 1
            if self._store is not None:
                self._store.save_prompt_cache(node.store_key, seg_cache, flush_residual=self.flush_residual)
        self._set_node_cache(node, seg_cache)
        self.enforce_budget(protected_node_ids=list(prot_with_anc))
        self._update_peak_kv()
        return seg_cache

    def _split_child_node(
        self,
        parent: RadixPrefixNode,
        child: RadixPrefixNode,
        lcp: int,
        protected: set[str],
    ) -> RadixPrefixNode:
        """Split ``child`` at ``0 < lcp < len(child.tokens)`` into flush-aligned prefix & suffix nodes."""
        from fermat.doc_cache import split_prompt_cache  # lazy
        from fermat.kv_quant import FermatKIVICache, QuantizedKVCache  # lazy

        old_cache = self._ensure_node_resident(child, protected)
        # Do not count split's internal resident assurance as a caller hit.
        if self.node_hits > 0:
            self.node_hits -= 1

        old_tokens = child.tokens
        left_toks = old_tokens[:lcp]
        right_toks = old_tokens[lcp:]

        pure_kivi = all(e is None or isinstance(e, (FermatKIVICache, QuantizedKVCache)) for e in old_cache)
        if pure_kivi:
            left_cache, right_cache = split_prompt_cache(old_cache, lcp, flush_residual=self.flush_residual)
        else:
            parent_caches = parent.path_caches() if parent is not self._root else []
            # Release the superseded full-node hybrid cache before rebuilding split segments to bound peak GPU RAM.
            del old_cache
            if child.is_resident:
                self._resident_bytes = max(0, self._resident_bytes - child.nbytes)
            child.cache_segment = None
            child.fermat_bytes = 0
            child.other_bytes = 0
            child.nbytes = 0
            left_cache = self._build_segment_from_caches(parent_caches, left_toks)
            right_cache = self._build_segment_from_caches(parent_caches + [left_cache], right_toks)

        left_hash = self._seg_hash(left_toks)
        split_node = RadixPrefixNode(
            node_id=self._next_node_id(),
            tokens=left_toks,
            depth=parent.depth + 1,
            seg_hash=left_hash,
            store_key="",
            parent=parent,
            last_access_seq=self._next_access_seq(),
        )
        parent.children[left_toks[0]] = split_node
        self._nodes_by_id[split_node.node_id] = split_node

        child.tokens = right_toks
        child.parent = split_node
        child.seg_hash = self._seg_hash(right_toks)
        child.label = None
        split_node.children[right_toks[0]] = child
        self._refresh_subtree_meta(split_node)

        self._set_node_cache(split_node, left_cache)
        self._set_node_cache(child, right_cache)
        if self._store is not None:
            self._store.save_prompt_cache(split_node.store_key, left_cache, flush_residual=self.flush_residual)
            self._store.save_prompt_cache(child.store_key, right_cache, flush_residual=self.flush_residual)
            stack = list(child.children.values())
            while stack:
                desc = stack.pop()
                if desc.cache_segment is not None:
                    self._store.save_prompt_cache(
                        desc.store_key, desc.cache_segment, flush_residual=self.flush_residual
                    )
                stack.extend(desc.children.values())
        self.node_splits += 1
        self._update_peak_kv()
        return split_node

    def get_or_build_path(
        self,
        segments: Sequence[Sequence[int] | Any],
        *,
        segment_keys: Optional[Sequence[Optional[str]]] = None,
        labels: Optional[Sequence[Optional[str]]] = None,
        protected_node_ids: Sequence[str] = (),
    ) -> tuple[RadixPrefixNode, list[list[Any]]]:
        """Resolve, split, load, or build KV segments for arbitrary prefix depth ``n >= 1``."""
        raw_segs = list(segments)
        if not raw_segs:
            raise ValueError("segments cannot be empty")
        if segment_keys is not None and len(segment_keys) != len(raw_segs):
            raise ValueError(f"segment_keys length ({len(segment_keys)}) must match segments ({len(raw_segs)})")
        if labels is not None and len(labels) != len(raw_segs):
            raise ValueError(f"labels length ({len(labels)}) must match segments ({len(raw_segs)})")

        norm_segs = [tuple(_normalize_token_list(s, name=f"segments[{i}]")) for i, s in enumerate(raw_segs)]
        cur = self._root
        prot_set: set[str] = set()
        for pid in protected_node_ids:
            pn = self._nodes_by_id.get(str(pid))
            while pn is not None and pn is not self._root:
                prot_set.add(pn.node_id)
                pn = pn.parent

        for lvl, seg_toks in enumerate(norm_segs):
            exp_key = segment_keys[lvl] if segment_keys is not None else None
            lbl = labels[lvl] if labels is not None else None
            rem = seg_toks
            while rem:
                child = cur.children.get(rem[0])
                if child is None:
                    new_hash = self._seg_hash(rem, exp_key if len(rem) == len(seg_toks) else None)
                    new_node = RadixPrefixNode(
                        node_id=self._next_node_id(),
                        tokens=rem,
                        depth=cur.depth + 1,
                        seg_hash=new_hash,
                        store_key="",
                        parent=cur,
                        last_access_seq=self._next_access_seq(),
                        label=lbl if len(rem) == len(seg_toks) else None,
                    )
                    cur.children[rem[0]] = new_node
                    self._nodes_by_id[new_node.node_id] = new_node
                    self._refresh_subtree_meta(new_node)
                    self._ensure_node_resident(new_node, prot_set)
                    prot_set.add(new_node.node_id)
                    cur = new_node
                    rem = ()
                    continue

                lcp = self._lcp(rem, child.tokens)
                if lcp == len(child.tokens):
                    self._ensure_node_resident(child, prot_set)
                    prot_set.add(child.node_id)
                    cur = child
                    rem = rem[lcp:]
                    continue

                # Partial overlap inside `child`: create a flush-aligned split node at `lcp`.
                split_node = self._split_child_node(cur, child, lcp, prot_set)
                prot_set.add(split_node.node_id)
                cur = split_node
                rem = rem[lcp:]

        # Touch full active ancestor chain as MRU and ensure overall node/byte caps hold.
        for anc in cur.chain():
            anc.last_access_seq = self._next_access_seq()
        self.enforce_budget(protected_node_ids=list(prot_set))
        return cur, cur.path_caches()

    def insert_prefix(
        self,
        prefix_tokens: Sequence[int] | Any,
        *,
        prefix_key: Optional[str] = None,
        label: Optional[str] = None,
        protected_node_ids: Sequence[str] = (),
    ) -> RadixPrefixNode:
        """Insert a flat prefix token stream, automatically splitting on any longest common prefix."""
        node, _ = self.get_or_build_path(
            [prefix_tokens],
            segment_keys=[prefix_key] if prefix_key is not None else None,
            labels=[label] if label is not None else None,
            protected_node_ids=protected_node_ids,
        )
        return node

    def make_cache_for_path(
        self,
        segments: Sequence[Sequence[int] | Any],
        *,
        batch_size: int = 1,
        left_padding: Optional[Sequence[int]] = None,
        segment_keys: Optional[Sequence[Optional[str]]] = None,
        labels: Optional[Sequence[Optional[str]]] = None,
    ) -> list[Any]:
        """Return a batched ``ChainedPrefixKVCache`` sharing every segment along ``segments``."""
        _, path_caches = self.get_or_build_path(segments, segment_keys=segment_keys, labels=labels)
        return make_chained_prefix_cache(
            path_caches,
            batch_size=batch_size,
            left_padding=left_padding,
            model=self.model,
            attach_fused_decode=self.attach_fused_decode,
            flush_residual=self.flush_residual,
            backend=self.backend,
        )

    def _next_request_id(self) -> str:
        rid = f"radix-req-{self._next_req_seq}"
        self._next_req_seq += 1
        return rid

    def serve_batch(
        self,
        segments: Sequence[Sequence[int] | Any],
        requests: Sequence[Any],
        *,
        segment_keys: Optional[Sequence[Optional[str]]] = None,
        labels: Optional[Sequence[Optional[str]]] = None,
        max_tokens: int = 64,
    ) -> list[ScheduledClientResult]:
        """Serve a heterogeneous batch of client queries sharing an ``n``-level radix prefix path."""
        node, path_caches = self.get_or_build_path(segments, segment_keys=segment_keys, labels=labels)
        if not requests:
            return []

        norm_reqs: list[tuple[str, list[int], int, Optional[Sequence[int] | int], Optional[Callable[[Any], Any]], dict[str, Any]]] = []
        for item in requests:
            if isinstance(item, Mapping):
                rid = str(item["request_id"]) if item.get("request_id") is not None else self._next_request_id()
                sids = _normalize_token_list(item["suffix_tokens"], name="suffix_tokens")
                mt = int(item.get("max_tokens", max_tokens))
                eos = item.get("eos_token_ids", self.eos_token_ids)
                sampler = item.get("sampler")
                meta = dict(item.get("metadata") or {})
                norm_reqs.append((rid, sids, mt, eos, sampler, meta))
            elif isinstance(item, tuple) and len(item) == 3 and isinstance(item[0], str):
                rid = item[0]
                sids = _normalize_token_list(item[1], name="suffix_tokens")
                norm_reqs.append((rid, sids, int(item[2]), self.eos_token_ids, None, {}))
            else:
                rid = self._next_request_id()
                sids = _normalize_token_list(item, name="suffix_tokens")
                norm_reqs.append((rid, sids, int(max_tokens), self.eos_token_ids, None, {}))

        chained_tpl = make_chained_prefix_cache(
            path_caches,
            batch_size=1,
            model=self.model,
            attach_fused_decode=self.attach_fused_decode,
            flush_residual=False,
            backend=self.backend,
        )
        sched = SharedPrefixSlotScheduler(
            self.model,
            chained_tpl,
            eos_token_ids=self.eos_token_ids,
            max_batch_size=self.max_batch_size,
            prefill_chunk_size=self.prefill_chunk_size,
            attach_fused_decode=self.attach_fused_decode,
            in_place_slots=self.in_place_slots,
            adaptive_slots=self.adaptive_slots,
            backend=self.backend,
        )

        done: dict[str, ScheduledClientResult] = {}
        order = [r[0] for r in norm_reqs]
        qi = 0
        while qi < len(norm_reqs) or sched.has_active:
            while qi < len(norm_reqs) and (sched.free_slots is None or sched.free_slots > 0):
                rid, sids, mt, eos, smp, meta = norm_reqs[qi]
                sched.admit_client(sids, request_id=rid, max_tokens=mt, eos_token_ids=eos, sampler=smp, metadata=meta)
                qi += 1
            self._update_peak_kv(sched.cache if sched.cache is not None else ())
            if sched.has_active:
                sched.step_batch()
                self._update_peak_kv(sched.cache if sched.cache is not None else ())
            for rec in sched.retire_finished():
                done[rec.request_id] = rec

        self.total_requests += len(norm_reqs)
        self.slot_pool_hits += int(sched.slot_pool_hits)
        self.trailing_trims += int(sched.trailing_trims)
        self.slot_swaps += int(sched.slot_swaps)
        self.compaction_copies += int(sched.compaction_copies)
        for anc in node.chain():
            anc.last_access_seq = self._next_access_seq()
        return [done[rid] for rid in order]

    def resident_caches(self) -> list[Any]:
        entries: list[Any] = []
        for n in self._nodes_by_id.values():
            if n.cache_segment is not None:
                entries.extend(n.cache_segment)
        return entries

    def clear(self) -> None:
        import mlx.core as mx  # lazy

        self._root.children.clear()
        self._nodes_by_id.clear()
        self._resident_bytes = 0
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

    def stats(self) -> dict[str, Any]:
        return {
            "node_builds": self.node_builds,
            "node_hits": self.node_hits,
            "node_store_hits": self.node_store_hits,
            "node_evictions": self.node_evictions,
            "node_splits": self.node_splits,
            "resident_nodes": self.resident_node_count,
            "total_nodes": self.total_node_count,
            "resident_bytes": self._resident_bytes,
            "peak_resident_bytes": self.peak_resident_bytes,
            "max_cached_nodes": self.max_cached_nodes,
            "max_cached_bytes": self.max_cached_bytes,
            "max_cached_bytes_mb": self.max_cached_bytes_mb,
            "max_depth_seen": self.max_depth_seen,
            "total_requests": self.total_requests,
            "slot_pool_hits": self.slot_pool_hits,
            "trailing_trims": self.trailing_trims,
            "slot_swaps": self.slot_swaps,
            "compaction_copies": self.compaction_copies,
            "peak_kv_nbytes": dict(self._peak_kv_nbytes),
        }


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
    """Return active KV bytes split into ``{"fermat", "other", "total"}`` across a prompt cache.

    Deduplicates shared immutable prefix cores across :class:`~fermat.kv_quant.SharedPrefixKVCache`
    entries so multi-handle or multi-client caches count shared prefix RAM strictly ``1×``.
    """
    fermat_b = 0
    other_b = 0
    seen_kivi_cores: set[int] = set()
    seen_other_ids: set[int] = set()
    for entry in cache:
        if entry is None:
            continue
        names = _class_names(entry)
        if (
            ("SharedPrefixKVCache" in names or "ChainedPrefixKVCache" in names)
            and hasattr(entry, "_prefix_core")
            and hasattr(entry, "suffix_nbytes")
        ):
            try:
                nb = int(getattr(entry, "suffix_nbytes") or 0)
            except Exception:
                nb = 0
            p_cores = getattr(entry, "prefix_cores", None) or (getattr(entry, "_prefix_core"),)
            for p_core in p_cores:
                pid = id(p_core)
                if pid not in seen_kivi_cores:
                    seen_kivi_cores.add(pid)
                    try:
                        nb += int(getattr(p_core, "nbytes_used") or 0)
                    except Exception:
                        pass
            fermat_b += nb
            continue
        core = getattr(entry, "_kivi", None)
        if core is not None and id(core) in seen_kivi_cores:
            continue
        try:
            nb = getattr(entry, "nbytes")
            nb = nb() if callable(nb) else nb
            nb = int(nb or 0)
        except Exception:
            nb = 0
        kind = classify_cache_entry(entry)
        if kind == "fermat":
            if core is not None:
                seen_kivi_cores.add(id(core))
            elif hasattr(entry, "residual_len") and hasattr(entry, "n_blocks"):
                seen_kivi_cores.add(id(entry))
            fermat_b += nb
        else:
            if id(entry) in seen_other_ids:
                continue
            seen_other_ids.add(id(entry))
            other_b += nb
    return {"fermat": fermat_b, "other": other_b, "total": fermat_b + other_b}


_PRESET_EFFECTIVE_BPW: Mapping[str, float] = {
    "balanced_3_16b": 3.16,
    "ultra_1_85b": 1.85,
    "ultra_1_81b": 1.81,
    "high_3_48b": 3.48,
}

_MAC_UNIFIED_GPU_CAP_GB: Mapping[int, float] = {
    8: 2.5,
    16: 10.5,
    24: 18.5,
    32: 25.0,
    48: 38.0,
    64: 52.0,
}


def estimate_radix_kv_memory(
    model: Optional[Any] = None,
    *,
    n_full_attn: Optional[int] = None,
    n_kv_heads: Optional[int] = None,
    head_dim: Optional[int] = None,
    n_recurrent_layers: int = 0,
    recurrent_mb_per_node: float = 0.0,
    prefix_len: int = 32768,
    suffix_len: int = 128,
    batch_size: int = 4,
    resident_nodes: int = 3,
    kv_preset: str = "balanced_3_16b",
    effective_bpw: Optional[float] = None,
    model_weights_gb: Optional[float] = None,
    runtime_headroom_gb: float = 1.0,
) -> dict[str, Any]:
    """Estimate shared-prefix Radix KV memory and Apple Silicon tier fit for dense/MoE/hybrid models.

    Works on either a live model (via :func:`inspect_mlx_model`) or explicit architecture dimensions
    so large Sparse MoE models such as ``Qwen3-30B-A3B`` can be sized offline for ``24-64 GB`` Macs.
    """
    if model is not None:
        rep = inspect_mlx_model(model)
        full_layers = [lp for lp in rep.layers if lp.attention == "full"]
        eff_attn = len(full_layers) if n_full_attn is None else int(n_full_attn)
        eff_rec = rep.n_recurrent if n_recurrent_layers == 0 else int(n_recurrent_layers)
        cfg = getattr(model, "args", None)
        eff_kv_heads = int(
            n_kv_heads
            if n_kv_heads is not None
            else (getattr(cfg, "num_key_value_heads", None) or (full_layers[0].n_kv_heads if full_layers else None) or 2)
        )
        eff_head_dim = int(
            head_dim
            if head_dim is not None
            else ((full_layers[0].head_dim if full_layers else None) or getattr(cfg, "head_dim", None) or 128)
        )
    else:
        if n_full_attn is None or n_kv_heads is None or head_dim is None:
            raise ValueError("Provide either `model` or all of `(n_full_attn, n_kv_heads, head_dim)`")
        eff_attn = int(n_full_attn)
        eff_kv_heads = int(n_kv_heads)
        eff_head_dim = int(head_dim)
        eff_rec = int(n_recurrent_layers)

    if effective_bpw is None:
        if kv_preset not in _PRESET_EFFECTIVE_BPW:
            raise ValueError(f"Unknown kv_preset {kv_preset!r}; expected one of {tuple(_PRESET_EFFECTIVE_BPW)}")
        bpw = float(_PRESET_EFFECTIVE_BPW[kv_preset])
    else:
        bpw = float(effective_bpw)

    if eff_attn < 0 or eff_kv_heads < 1 or eff_head_dim < 1 or prefix_len < 0 or suffix_len < 0 or batch_size < 1:
        raise ValueError("Invalid negative or zero sizing dimension passed to estimate_radix_kv_memory")

    elems_per_tok = 2 * eff_attn * eff_kv_heads * eff_head_dim
    fp16_unshared_b = batch_size * elems_per_tok * (prefix_len + suffix_len) * 2
    fermat_shared_prefix_b = (elems_per_tok * prefix_len * bpw) / 8.0
    fermat_suffix_b = (batch_size * elems_per_tok * suffix_len * bpw) / 8.0
    recurrent_b = max(1, int(resident_nodes)) * float(recurrent_mb_per_node) * (1024**2)
    fermat_total_b = fermat_shared_prefix_b + fermat_suffix_b + recurrent_b

    fp16_mb = fp16_unshared_b / (1024**2)
    fermat_mb = fermat_total_b / (1024**2)
    out: dict[str, Any] = {
        "n_full_attn": eff_attn,
        "n_recurrent_layers": eff_rec,
        "n_kv_heads": eff_kv_heads,
        "head_dim": eff_head_dim,
        "prefix_len": int(prefix_len),
        "suffix_len": int(suffix_len),
        "batch_size": int(batch_size),
        "resident_nodes": max(1, int(resident_nodes)),
        "kv_preset": kv_preset,
        "effective_bpw": bpw,
        "fp16_unshared_kv_mb": round(fp16_mb, 2),
        "fermat_radix_shared_kv_mb": round(fermat_mb, 2),
        "fermat_recurrent_mb": round(recurrent_b / (1024**2), 2),
        "kv_savings_vs_fp16_x": round(fp16_mb / max(fermat_mb, 1e-6), 2),
        "recommended_radix_budget_mb": round(max(1.0, fermat_mb * 1.15), 2),
    }
    if model_weights_gb is not None:
        w_gb = float(model_weights_gb)
        unshared_ws = w_gb + fp16_mb / 1024.0 + float(runtime_headroom_gb)
        fermat_ws = w_gb + fermat_mb / 1024.0 + float(runtime_headroom_gb)
        out["model_weights_gb"] = round(w_gb, 2)
        out["unshared_fp16_working_set_gb"] = round(unshared_ws, 2)
        out["fermat_radix_working_set_gb"] = round(fermat_ws, 2)
        out["fits_mac_ram_gb"] = {f"{ram}GB": bool(fermat_ws <= cap) for ram, cap in _MAC_UNIFIED_GPU_CAP_GB.items()}
        out["unshared_fp16_fits_mac_ram_gb"] = {
            f"{ram}GB": bool(unshared_ws <= cap) for ram, cap in _MAC_UNIFIED_GPU_CAP_GB.items()
        }
    return out
