"""Safetensors persistence for xFermat compressed models (native QuantizedLinear, FermatFinalNorm, HadamardQuantLinear)."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import inspect
import json
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

try:
    from fermat.codebook import FermatVectorQuantLinear  # type: ignore
except ImportError:
    FermatVectorQuantLinear = None  # type: ignore
from fermat.structured import (
    FermatFinalNorm,
    FermatMTPAdapter,
    HadamardQuantLinear,
    _RotationSlot,
    _choose_hadamard_dim,
)
CompressionReport = Any  # type: ignore[misc,assignment]


def compute_effective_bpw(model: nn.Module) -> dict[str, float]:
    total_bytes = 0
    total_params = 0
    linear_bytes = 0
    linear_params = 0
    for _, mod in model.named_modules():
        if isinstance(mod, nn.QuantizedLinear):
            b = sum(int(v.nbytes) for _, v in tree_flatten(mod.parameters()))
            bias_n = int(mod.bias.size) if "bias" in mod else 0
            p = int(mod.scales.shape[1]) * int(mod.group_size) * int(mod.weight.shape[0]) + bias_n
            total_bytes += b
            total_params += p
            linear_bytes += b
            linear_params += p
        elif isinstance(mod, (HadamardQuantLinear, OzakiHadamardTernaryLinear)):
            b = int(mod.quantized_bytes)
            bias_n = int(mod.bias.size) if mod.bias is not None else 0
            p = int(mod.in_features) * int(mod.out_features) + bias_n
            total_bytes += b
            total_params += p
            linear_bytes += b
            linear_params += p
        elif isinstance(mod, nn.QuantizedEmbedding):
            b = sum(int(v.nbytes) for _, v in tree_flatten(mod.parameters()))
            p = int(mod.num_embeddings) * int(mod.dims)
            total_bytes += b
            total_params += p
        elif isinstance(mod, FermatFinalNorm):
            total_bytes += int(mod.sign_r1.nbytes)
        elif not list(mod.children().values()):
            b = sum(int(v.nbytes) for _, v in tree_flatten(mod.parameters()))
            p = sum(int(v.size) for _, v in tree_flatten(mod.parameters()))
            total_bytes += b
            total_params += p
            if isinstance(mod, nn.Linear) or type(mod).__name__ == "MonarchLinear":
                linear_bytes += b
                linear_params += p
    model_bpw = (8.0 * total_bytes) / max(total_params, 1)
    linear_bpw = (8.0 * linear_bytes) / max(linear_params, 1) if linear_params > 0 else model_bpw
    return {"linear_bpw": float(linear_bpw), "model_bpw": float(model_bpw)}
from fermat.ternary import OzakiHadamardTernaryLinear

_DTYPE_NAMES: dict[mx.Dtype, str] = {
    mx.float16: "float16",
    mx.bfloat16: "bfloat16",
    mx.float32: "float32",
}
_NAME_TO_DTYPE: dict[str, mx.Dtype] = {v: k for k, v in _DTYPE_NAMES.items()}

_FERMAT_VERSION = "1.10.0"
_SHARD_MAX_BYTES = 4 * 1024**3


def _get_submodule(root: nn.Module, path: str) -> nn.Module:
    cur: Any = root
    for part in path.split("."):
        if part.isdigit() and isinstance(cur, (list, tuple)):
            cur = cur[int(part)]
        elif isinstance(cur, dict):
            cur = cur[part]
        else:
            cur = getattr(cur, part)
    if not isinstance(cur, nn.Module):
        raise TypeError(f"Expected nn.Module at {path!r}, got {type(cur).__name__}")
    return cur


def _save_sharded_safetensors(save_path: Path, weights: dict[str, mx.array]) -> None:
    total_bytes = sum(int(v.nbytes) for v in weights.values())
    if total_bytes <= _SHARD_MAX_BYTES:
        mx.save_safetensors(str(save_path / "model.safetensors"), weights, metadata={"format": "xfermat"})
        return

    shards: list[dict[str, mx.array]] = []
    cur_shard: dict[str, mx.array] = {}
    cur_bytes = 0
    for k, v in weights.items():
        v_bytes = int(v.nbytes)
        if cur_shard and cur_bytes + v_bytes > _SHARD_MAX_BYTES:
            shards.append(cur_shard)
            cur_shard = {}
            cur_bytes = 0
        cur_shard[k] = v
        cur_bytes += v_bytes
    if cur_shard:
        shards.append(cur_shard)

    n_shards = len(shards)
    weight_map: dict[str, str] = {}
    for idx, shard in enumerate(shards):
        shard_name = f"model-{idx + 1:05d}-of-{n_shards:05d}.safetensors"
        mx.save_safetensors(str(save_path / shard_name), shard, metadata={"format": "xfermat"})
        for k in shard:
            weight_map[k] = shard_name

    index_payload = {
        "metadata": {"total_size": total_bytes},
        "weight_map": {k: weight_map[k] for k in sorted(weight_map)},
    }
    (save_path / "model.safetensors.index.json").write_text(json.dumps(index_payload, indent=2) + "\n", encoding="utf-8")


def save_compressed_model(
    model: nn.Module,
    save_dir: str | Path,
    tokenizer: Any = None,
    config: Optional[dict[str, Any]] = None,
    report: Optional[CompressionReport] = None,
) -> Path:
    """Persist an xFermat-compressed model to ``save_dir`` using safetensors and ``xfermat_quant_config.json``."""
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    weights = dict(tree_flatten(model.parameters()))
    if weights:
        vals = list(weights.values())
        for start in range(0, len(vals), 32):
            mx.eval(*vals[start : start + 32])
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
    _save_sharded_safetensors(save_path, weights)

    modules_meta: dict[str, dict[str, Any]] = {}
    slot_ids: dict[int, int] = {}
    for path, mod in model.named_modules():
        if not path:
            continue
        if isinstance(mod, nn.QuantizedLinear):
            modules_meta[path] = {
                "type": "QuantizedLinear",
                "in_features": int(mod.scales.shape[1]) * int(mod.group_size),
                "out_features": int(mod.weight.shape[0]),
                "group_size": int(mod.group_size),
                "bits": int(mod.bits),
                "mode": str(getattr(mod, "mode", "affine")),
                "bias": "bias" in mod,
            }
        elif isinstance(mod, nn.QuantizedEmbedding):
            modules_meta[path] = {
                "type": "QuantizedEmbedding",
                "num_embeddings": int(mod.num_embeddings),
                "dims": int(mod.dims),
                "group_size": int(mod.group_size),
                "bits": int(mod.bits),
                "mode": str(getattr(mod, "mode", "affine")),
            }
        elif isinstance(mod, FermatFinalNorm):
            norm_entry: dict[str, Any] = {
                "type": "FermatFinalNorm",
                "hidden_size": int(mod.sign_r1.shape[0]),
                "block_dim": int(mod.block_dim),
                "re_rotate_for_tied_head": bool(mod.re_rotate_for_tied_head),
            }
            if hasattr(mod, "full_hadamard"):
                norm_entry["full_hadamard"] = bool(getattr(mod, "full_hadamard"))
            cq = getattr(mod, "cayley_q", None)
            if cq is not None:
                norm_entry["cayley_q_shape"] = [int(d) for d in cq.shape]
                norm_entry["cayley_q_dtype"] = _DTYPE_NAMES.get(cq.dtype, "float32")
            modules_meta[path] = norm_entry
        elif isinstance(mod, FermatMTPAdapter):
            mtp_entry: dict[str, Any] = {
                "type": "FermatMTPAdapter",
                "hidden_size": int(mod.sign_r1.shape[0]),
                "block_dim": int(mod.block_dim),
                "unrotate_input": bool(mod.unrotate_input),
                "rotate_output": bool(mod.rotate_output),
                "full_hadamard": bool(getattr(mod, "full_hadamard", False)),
            }
            cq = getattr(mod, "cayley_q", None)
            if cq is not None:
                mtp_entry["cayley_q_shape"] = [int(d) for d in cq.shape]
                mtp_entry["cayley_q_dtype"] = _DTYPE_NAMES.get(cq.dtype, "float32")
            modules_meta[path] = mtp_entry
        elif isinstance(mod, HadamardQuantLinear):
            entry: dict[str, Any] = {
                "type": "HadamardQuantLinear",
                "in_features": int(mod.in_features),
                "out_features": int(mod.out_features),
                "padded_in": int(mod.padded_in),
                "block_dim": int(mod.block_dim),
                "bits": int(mod.bits),
                "group_size": int(mod.group_size),
                "two_sided": bool(mod.two_sided),
                "pre_rotated_input": bool(mod.pre_rotated_input),
                "compile_safe": bool(getattr(mod, "compile_safe", False)),
                "bias": mod.bias is not None,
            }
            if hasattr(mod, "full_hadamard"):
                entry["full_hadamard"] = bool(getattr(mod, "full_hadamard"))
            slot = getattr(mod, "_rot_slot", None)
            if slot is not None:
                sid = slot_ids.setdefault(id(slot), len(slot_ids))
                entry["rot_slot_id"] = sid
                entry["rot_slot_total"] = int(slot.total)
            modules_meta[path] = entry
        elif FermatVectorQuantLinear is not None and isinstance(mod, FermatVectorQuantLinear):
            modules_meta[path] = {
                "type": "FermatVectorQuantLinear",
                "in_features": int(mod.in_features),
                "out_features": int(mod.out_features),
                "padded_in": int(mod.padded_in),
                "block_dim": int(mod.block_dim),
                "group_size": int(mod.group_size),
                "apply_input_rotation": bool(mod.apply_input_rotation),
                "bias": mod.bias is not None,
                "dtype": _DTYPE_NAMES.get(mod.scales.dtype, "float16"),
            }
        elif isinstance(mod, OzakiHadamardTernaryLinear):
            modules_meta[path] = {
                "type": "OzakiHadamardTernaryLinear",
                "in_features": int(mod.in_features),
                "out_features": int(mod.out_features),
                "num_slices": int(mod.num_slices),
                "hadamard": bool(mod.hadamard),
                "bias": mod.bias is not None,
            }

    bpw_info = compute_effective_bpw(model)
    quant_cfg: dict[str, Any] = {
        "version": _FERMAT_VERSION,
        "architecture": "custom",
        "effective_bpw": bpw_info,
        "modules": modules_meta,
    }
    if report is not None:
        report_dict = asdict(report)
        if not report_dict.get("effective_bpw") or report_dict.get("linear_bpw", 0.0) <= 0.0:
            report_dict["linear_bpw"] = bpw_info["linear_bpw"]
            report_dict["model_bpw"] = bpw_info["model_bpw"]
            report_dict["effective_bpw"] = bpw_info
        quant_cfg["report"] = report_dict

    cfg_to_write: Optional[dict[str, Any]] = None
    fermat_cfg_obj = getattr(model, "cfg", None)
    if fermat_cfg_obj is None:
        fermat_cfg_obj = getattr(model, "config", None)
    if config is not None:
        cfg_to_write = dict(config)
        quant_cfg["architecture"] = "mlx_lm"
    elif fermat_cfg_obj is not None and is_dataclass(fermat_cfg_obj) and hasattr(fermat_cfg_obj, "d_model"):
        quant_cfg["architecture"] = "fermat_model"
        quant_cfg["fermat_config"] = asdict(fermat_cfg_obj)
    elif hasattr(model, "args") and is_dataclass(getattr(model, "args")):
        cfg_to_write = asdict(model.args)
        if "model_type" not in cfg_to_write and hasattr(model, "model_type"):
            cfg_to_write["model_type"] = getattr(model, "model_type")
        quant_cfg["architecture"] = "mlx_lm"

    if cfg_to_write is not None:
        (save_path / "config.json").write_text(json.dumps(cfg_to_write, indent=2) + "\n", encoding="utf-8")

    (save_path / "xfermat_quant_config.json").write_text(
        json.dumps(quant_cfg, indent=2) + "\n", encoding="utf-8"
    )

    if tokenizer is not None:
        if hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(str(save_path))
        elif hasattr(tokenizer, "_tokenizer") and hasattr(tokenizer._tokenizer, "save_pretrained"):
            tokenizer._tokenizer.save_pretrained(str(save_path))

    return save_path


def load_compressed_model(
    save_dir: str | Path,
    model: Optional[nn.Module] = None,
    lazy: bool = False,
    return_config: bool = False,
) -> tuple[nn.Module, Any] | tuple[nn.Module, Any, Optional[dict[str, Any]]]:
    """Load an xFermat-compressed model (and tokenizer if present) from ``save_dir``."""
    save_path = Path(save_dir)
    qcfg_path = save_path / "xfermat_quant_config.json"
    if not qcfg_path.exists():
        raise FileNotFoundError(f"Missing {qcfg_path}")
    qcfg = json.loads(qcfg_path.read_text(encoding="utf-8"))

    cfg: Optional[dict[str, Any]] = None
    cfg_path = save_path / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    weight_files = sorted(save_path.glob("model*.safetensors"))
    if not weight_files:
        raise FileNotFoundError(f"No model*.safetensors found in {save_path}")
    weights: dict[str, mx.array] = {}
    for wf in weight_files:
        weights.update(mx.load(str(wf)))

    if model is None:
        arch = qcfg.get("architecture")
        if arch == "fermat_model" and "fermat_config" in qcfg:
            from fermat.model import FermatConfig, FermatModel

            model = FermatModel(FermatConfig(**qcfg["fermat_config"]))
        elif cfg is not None and "model_type" in cfg:
            from mlx_lm.utils import _get_classes

            model_class, model_args_class = _get_classes(config=cfg)
            model_args = model_args_class.from_dict(cfg)
            model = model_class(model_args)
        else:
            raise ValueError(
                f"Cannot infer model class from {save_path}; provide `model=` template or config.json."
            )

    wrapper_updates: list[tuple[str, nn.Module]] = []
    updates: list[tuple[str, nn.Module]] = []
    slot_pool: dict[int, _RotationSlot] = {}
    for path, meta in qcfg.get("modules", {}).items():
        mtype = meta["type"]
        if mtype == "QuantizedLinear":
            mod: nn.Module = nn.QuantizedLinear(
                meta["in_features"],
                meta["out_features"],
                bias=bool(meta.get("bias", False)),
                group_size=meta["group_size"],
                bits=meta["bits"],
                mode=meta.get("mode", "affine"),
            )
        elif mtype == "QuantizedEmbedding":
            mod = nn.QuantizedEmbedding(
                meta["num_embeddings"],
                meta["dims"],
                group_size=meta["group_size"],
                bits=meta["bits"],
                mode=meta.get("mode", "affine"),
            )
        elif mtype == "FermatFinalNorm":
            orig_norm = _get_submodule(model, path)
            fn_kw: dict[str, Any] = {
                "sign_r1": mx.zeros((meta["hidden_size"],), dtype=mx.float32),
                "block_dim": meta["block_dim"],
                "re_rotate_for_tied_head": bool(meta.get("re_rotate_for_tied_head", False)),
            }
            if "full_hadamard" in inspect.signature(FermatFinalNorm.__init__).parameters:
                fn_kw["full_hadamard"] = bool(meta.get("full_hadamard", False))
            cq_shape = meta.get("cayley_q_shape")
            if cq_shape is not None and "cayley_q" in inspect.signature(FermatFinalNorm.__init__).parameters:
                cq_dt = _NAME_TO_DTYPE.get(str(meta.get("cayley_q_dtype", "float32")), mx.float32)
                fn_kw["cayley_q"] = mx.zeros(tuple(int(d) for d in cq_shape), dtype=cq_dt)
            mod = FermatFinalNorm(orig_norm, **fn_kw)
        elif mtype == "FermatMTPAdapter":
            orig_mtp = _get_submodule(model, path)
            mtp_kw: dict[str, Any] = {
                "sign_r1": mx.zeros((meta["hidden_size"],), dtype=mx.float32),
                "block_dim": meta["block_dim"],
                "unrotate_input": bool(meta.get("unrotate_input", True)),
                "rotate_output": bool(meta.get("rotate_output", False)),
                "full_hadamard": bool(meta.get("full_hadamard", False)),
            }
            cq_shape = meta.get("cayley_q_shape")
            if cq_shape is not None:
                cq_dt = _NAME_TO_DTYPE.get(str(meta.get("cayley_q_dtype", "float32")), mx.float32)
                mtp_kw["cayley_q"] = mx.zeros(tuple(int(d) for d in cq_shape), dtype=cq_dt)
            wrapper_updates.append((path, FermatMTPAdapter(orig_mtp, **mtp_kw)))
            continue
        elif mtype == "HadamardQuantLinear":
            default_pad, _ = _choose_hadamard_dim(meta["in_features"])
            sign_in = (
                mx.zeros((meta["padded_in"],), dtype=mx.float32)
                if meta["padded_in"] != default_pad
                else None
            )
            hq_kw: dict[str, Any] = {
                "bits": meta["bits"],
                "group_size": meta["group_size"],
                "bias": bool(meta.get("bias", False)),
                "two_sided": bool(meta.get("two_sided", False)),
                "pre_rotated_input": bool(meta.get("pre_rotated_input", False)),
                "sign_in": sign_in,
                "compile_safe": bool(meta.get("compile_safe", False)),
            }
            if "full_hadamard" in inspect.signature(HadamardQuantLinear.__init__).parameters:
                hq_kw["full_hadamard"] = bool(meta.get("full_hadamard", False))
            hq = HadamardQuantLinear(
                meta["in_features"],
                meta["out_features"],
                **hq_kw,
            )
            hq.padded_in = int(meta["padded_in"])
            hq.block_dim = int(meta["block_dim"])
            if "rot_slot_id" in meta:
                sid = int(meta["rot_slot_id"])
                slot = slot_pool.get(sid)
                if slot is None:
                    slot = _RotationSlot(total=int(meta.get("rot_slot_total", 1)))
                    slot_pool[sid] = slot
                hq._rot_slot = slot
            mod = hq
        elif mtype == "FermatVectorQuantLinear":
            if FermatVectorQuantLinear is None:
                raise ImportError(
                    "Loading vptq_2bit FermatVectorQuantLinear weights requires xFermat Studio Pro / Private Document Appliance "
                    "(https://xfermat.com/pricing). Standard 3-bit/4-bit checkpoints run natively here."
                )
            vq_dtype = _NAME_TO_DTYPE.get(str(meta.get("dtype", "float16")), mx.float16)
            default_pad, _ = _choose_hadamard_dim(meta["in_features"])
            has_rot = bool(meta.get("apply_input_rotation", False))
            sign_in = (
                mx.zeros((meta["padded_in"],), dtype=vq_dtype)
                if (has_rot and meta["padded_in"] != default_pad)
                else None
            )
            vq = FermatVectorQuantLinear(
                meta["in_features"],
                meta["out_features"],
                group_size=meta["group_size"],
                bias=bool(meta.get("bias", False)),
                apply_input_rotation=has_rot,
                sign_in=sign_in,
                dtype=vq_dtype,
            )
            vq.padded_in = int(meta["padded_in"])
            vq.block_dim = int(meta["block_dim"])
            mod = vq
        elif mtype == "OzakiHadamardTernaryLinear":
            mod = OzakiHadamardTernaryLinear(
                meta["in_features"],
                meta["out_features"],
                num_slices=meta["num_slices"],
                hadamard=bool(meta.get("hadamard", True)),
                bias=bool(meta.get("bias", False)),
            )
        else:
            raise ValueError(f"Unknown saved module type {mtype!r} at {path!r}")
        updates.append((path, mod))

    if wrapper_updates:
        wrapper_updates.sort(key=lambda item: len(item[0].split(".")))
        model.update_modules(tree_unflatten(wrapper_updates))
    if updates:
        model.update_modules(tree_unflatten(updates))

    model.eval()
    model.load_weights(list(weights.items()), strict=True)
    if not lazy:
        mx.eval(model.parameters())

    tokenizer = None
    has_tok = any(
        (save_path / fname).exists()
        for fname in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "vocab.json")
    )
    if has_tok:
        try:
            from mlx_lm.utils import load_tokenizer

            tokenizer = load_tokenizer(
                save_path, eos_token_ids=cfg.get("eos_token_id") if cfg else None
            )
        except ImportError:
            tokenizer = None

    if return_config:
        return model, tokenizer, cfg
    return model, tokenizer
