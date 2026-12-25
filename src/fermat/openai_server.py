"""OpenAI- and Anthropic-compatible local inference server for xFermat Open Runtime.

Exposes ``GET /health``, ``GET /v1/models``, ``POST /v1/chat/completions`` (streaming SSE and
JSON), ``POST /v1/completions``, and ``POST /v1/messages`` over HTTP on localhost so tools such as
Google Antigravity local mode, Codex CLI, Cursor, Continue, Open WebUI, and Claude Code can plug
into xFermat's compressed KIVI KV cache and exact-prefix reuse engine in seconds.

All model execution, KV quantization, and autoregressive decode run on a single dedicated GPU
worker thread so concurrent HTTP handler threads never trigger cross-thread MLX stream errors.
Licensed under Apache-2.0 as part of the pure-source xFermat Open Inference Runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import queue
import re
import signal
import threading
import time
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence
import urllib.parse
import uuid

__all__ = [
    "FermatOpenAIEngine",
    "FermatOpenAIServer",
    "ServerConfig",
    "create_openai_server",
    "serve_openai",
]

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_TOOL_XML_FN_RE = re.compile(
    r"(?:<tool_call>\s*)?<function=([^>\s]+)>(.*?)</function>(?:\s*</tool_call>)?",
    re.DOTALL,
)
_TOOL_XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", re.DOTALL)
_TOOL_OPEN_TAGS = ("<tool_call", "<function=")
_TOOL_CLOSE_TAGS = ("</tool_call>", "</function>")
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def _split_thinking(text: str) -> tuple[str, str]:
    """Separate ``<think>...</think>`` (and prompt-prefilled orphan ``...</think>``) from visible output.

    Returns ``(thinking_text, visible_text)`` with zero literal ``<think>`` or ``</think>`` tags left
    in ``visible_text``.
    """
    if not text or ("<think>" not in text and "</think>" not in text):
        return "", text
    thoughts: list[str] = []
    remaining = text
    # Case 1: Chat template ended with `<think>`, so generation starts inside thinking and emits `</think>`.
    first_close = remaining.find("</think>")
    first_open = remaining.find("<think>")
    if first_close != -1 and (first_open == -1 or first_close < first_open):
        lead = remaining[:first_close].strip()
        if lead:
            thoughts.append(lead)
        remaining = remaining[first_close + len("</think>") :]

    # Case 2: Standard paired `<think>...</think>` blocks.
    def _collect_match(m: re.Match[str]) -> str:
        inner = m.group(1).strip()
        if inner:
            thoughts.append(inner)
        return ""

    remaining = _THINK_BLOCK_RE.sub(_collect_match, remaining)

    # Case 3: Unclosed trailing `<think>...` (e.g., max_tokens hit mid-thought).
    dangling_open = remaining.find("<think>")
    if dangling_open != -1:
        tail = remaining[dangling_open + len("<think>") :].strip()
        if tail:
            thoughts.append(tail)
        remaining = remaining[:dangling_open]

    # Guard against any stray closing tag.
    remaining = remaining.replace("</think>", "").replace("<think>", "")
    return "\n\n".join(thoughts).strip(), remaining.strip()


class _ToolStreamFilter:
    """Suppress raw `<tool_call>`, `<function=...>`, and `<think>` XML across split SSE token boundaries."""

    def __init__(self, *, suppress_tools: bool = True, strip_thinking: bool = True) -> None:
        self._buf: str = ""
        self._in_tag: Optional[str] = None  # "tool_call" | "function" | "think" | None
        self._suppress_tools = bool(suppress_tools)
        self._strip_thinking = bool(strip_thinking)

    def _open_tags(self) -> tuple[str, ...]:
        tags: list[str] = []
        if self._suppress_tools:
            tags.extend(_TOOL_OPEN_TAGS)
        if self._strip_thinking:
            tags.extend(("<think>", "</think>"))
        return tuple(tags)

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buf += chunk
        out: list[str] = []
        open_tags = self._open_tags()
        while self._buf:
            if self._in_tag is not None:
                if self._in_tag == "tool_call":
                    close_tok = "</tool_call>"
                elif self._in_tag == "function":
                    close_tok = "</function>"
                else:
                    close_tok = "</think>"
                end_idx = self._buf.find(close_tok)
                if end_idx == -1:
                    # Wait for closing tag; retain only tail if partial closer is split.
                    return "".join(out)
                self._buf = self._buf[end_idx + len(close_tok) :]
                self._in_tag = None
                continue

            lt_idx = self._buf.find("<")
            if lt_idx == -1:
                out.append(self._buf)
                self._buf = ""
                break
            if lt_idx > 0:
                out.append(self._buf[:lt_idx])
                self._buf = self._buf[lt_idx:]

            matched_open: Optional[str] = None
            could_prefix = False
            for tag in open_tags:
                if self._buf.startswith(tag):
                    matched_open = tag
                    break
                if tag.startswith(self._buf):
                    could_prefix = True
            if matched_open is not None:
                if matched_open == "</think>":
                    # Stray closing tag: drop cleanly without emitting.
                    self._buf = self._buf[len(matched_open) :]
                    continue
                if matched_open == "<think>":
                    self._in_tag = "think"
                elif matched_open == "<tool_call":
                    self._in_tag = "tool_call"
                else:
                    self._in_tag = "function"
                self._buf = self._buf[len(matched_open) :]
                continue
            if could_prefix:
                # Hold incomplete `<`, `<t`, `<tool_`, `<func`, `<think`, `</think` until next delta arrives.
                break
            # Regular prose '<' (e.g. "a < b" or "<b>") — emit immediately.
            out.append(self._buf[0])
            self._buf = self._buf[1:]
        return "".join(out)

    def flush(self) -> str:
        if self._in_tag is not None:
            self._buf = ""
            return ""
        rem = self._buf
        self._buf = ""
        if self._strip_thinking:
            rem = rem.replace("<think>", "").replace("</think>", "")
        return rem


def _estimate_model_param_mb(model: Any) -> float:
    if model is None or not hasattr(model, "parameters") or not callable(model.parameters):
        return 0.0
    try:
        from mlx.utils import tree_flatten

        total_bytes = sum(int(getattr(v, "nbytes", 0)) for _, v in tree_flatten(model.parameters()))
        return round(float(total_bytes) / float(1024**2), 2)
    except Exception:
        return 0.0


def _metal_working_set_mb() -> float:
    try:
        import mlx.core as mx

        info = mx.device_info() if hasattr(mx, "device_info") else {}
        ws = int(info.get("max_recommended_working_set_size") or 0)
        return round(float(ws) / float(1024**2), 1)
    except Exception:
        return 0.0


def _disable_non_hc_blind_prefetch(model: Any) -> int:
    """Disable blind next-layer hot-expert guessing on non-HC MoE models (e.g., Qwen3.5).

    HC-lookahead models (Qwen4) keep ``prefetch_ahead=True`` (0 wasted prefetches), while
    non-HC models waste ~95% of prefetches (+91% NVMe read traffic), starving demand reads.
    """
    disabled = 0
    seen: set[int] = set()
    roots = (
        getattr(model, "model", None),
        getattr(getattr(model, "language_model", None), "model", None),
        model,
    )
    for root in roots:
        if root is None:
            continue
        for lyr in getattr(root, "layers", None) or []:
            mlp_mod = getattr(lyr, "mlp", None)
            sw = getattr(mlp_mod, "switch_mlp", None) if mlp_mod is not None else None
            if sw is None or id(sw) in seen:
                continue
            seen.add(id(sw))
            if (
                hasattr(sw, "prefetch_ahead")
                and not bool(getattr(sw, "_hc_lookahead_active", False))
                and (getattr(sw, "next_gate", None) is None or not bool(getattr(sw, "router_lookahead", False)))
            ):
                if bool(sw.prefetch_ahead):
                    sw.prefetch_ahead = False
                    disabled += 1
    return disabled


def _looks_like_hf_repo_id(model_ref: str) -> bool:
    s = str(model_ref or "").strip()
    if not s or s.startswith(("/", "./", "../", "~")) or s.endswith(".fermat-moe"):
        return False
    if "\\" in s or ".." in s or any(ch.isspace() for ch in s):
        return False
    parts = s.split("/")
    return len(parts) == 2 and all(bool(p) for p in parts)


def _try_resolve_hf_moe_snapshot(model_ref: str, *, force_download: bool = False) -> Optional[Path]:
    """Resolve a Hugging Face repo ID to a local directory if it is a ``.fermat-moe`` bundle."""
    if not _looks_like_hf_repo_id(model_ref):
        return None
    try:
        from huggingface_hub import HfApi, snapshot_download
    except Exception:
        return None
    # Fast path: check already-cached local HF snapshot first (works offline).
    try:
        cached = Path(snapshot_download(model_ref, local_files_only=True))
        if (cached / "moe_streaming_config.json").is_file() or any(cached.glob("*.fermat-moe")):
            return cached
        if force_download:
            return cached
    except Exception:
        pass
    # Online check: only download via snapshot_download here if repo hosts a .fermat-moe bundle
    # (or caller explicitly passed --moe-archive).
    is_moe_repo = bool(force_download)
    if not is_moe_repo:
        try:
            api = HfApi()
            is_moe_repo = bool(api.file_exists(repo_id=model_ref, filename="moe_streaming_config.json"))
        except Exception:
            is_moe_repo = False
    if not is_moe_repo:
        return None
    try:
        snap = Path(snapshot_download(model_ref))
        if (snap / "moe_streaming_config.json").is_file() or any(snap.glob("*.fermat-moe")) or force_download:
            return snap
    except Exception as exc:
        logging.getLogger("fermat.openai_server").warning("HF snapshot_download failed for %s: %s", model_ref, exc)
    return None


def _resolve_moe_bundle(
    model_ref: str,
    explicit_archive: Optional[str],
) -> tuple[str, Optional[str], dict[str, Any]]:
    """Resolve a local or Hugging Face ``.fermat-moe`` bundle dir (self-contained or sidecar)."""
    model_path = Path(model_ref).expanduser()
    if not model_path.exists():
        hf_snap = _try_resolve_hf_moe_snapshot(model_ref, force_download=bool(explicit_archive))
        if hf_snap is not None:
            model_path = hf_snap

    if model_path.is_dir():
        cfg_path = model_path / "moe_streaming_config.json"
        if cfg_path.is_file():
            try:
                loaded_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                moe_cfg: dict[str, Any] = loaded_cfg if isinstance(loaded_cfg, dict) else {}
            except (OSError, json.JSONDecodeError) as exc:
                raise RuntimeError(f"Failed to read {cfg_path}: {exc}") from exc
            if explicit_archive:
                arch_p = Path(explicit_archive).expanduser().resolve()
            else:
                arch_name = str(moe_cfg.get("archive_file") or "experts.fermat-moe").strip()
                if not arch_name or "/" in arch_name or "\\" in arch_name or arch_name in (".", ".."):
                    raise ValueError(f"Invalid archive_file in moe_streaming_config.json: {arch_name!r}")
                raw_arch = model_path / arch_name
                if not raw_arch.is_file():
                    raise FileNotFoundError(f".fermat-moe archive not found: {raw_arch}")
                if raw_arch.is_symlink():
                    resolved_target = raw_arch.resolve()
                    # Allow HF hub blob symlinks; reject arbitrary external symlinks.
                    if "huggingface" not in str(resolved_target) and not str(resolved_target).startswith(str(model_path.resolve())):
                        raise FileNotFoundError(f".fermat-moe archive symlink rejected: {raw_arch}")
                    arch_p = resolved_target
                else:
                    arch_p = raw_arch.resolve()

            src_raw = str(moe_cfg.get("source_model_dir") or "").strip()
            if (model_path / "config.json").is_file() and src_raw in ("", ".", "./"):
                return str(model_path.resolve()), str(arch_p), moe_cfg
            if not src_raw:
                if (model_path / "config.json").is_file():
                    return str(model_path.resolve()), str(arch_p), moe_cfg
                raise ValueError(f"{cfg_path} missing source_model_dir")
            raw_src = Path(src_raw).expanduser()
            if not raw_src.is_absolute():
                raw_src = model_path / raw_src
            if not raw_src.is_dir() or not (raw_src / "config.json").is_file():
                raise FileNotFoundError(f"MoE source model directory with config.json not found: {raw_src}")
            return str(raw_src.resolve()), str(arch_p), moe_cfg
        if not explicit_archive:
            default_arch = model_path / "experts.fermat-moe"
            if default_arch.is_file():
                return str(model_path.resolve()), str(default_arch.resolve()), {}
            found_archives = sorted(model_path.glob("*.fermat-moe"))
            if found_archives:
                return str(model_path.resolve()), str(found_archives[0].resolve()), {}
    return model_ref, explicit_archive, {}


def _materialize_prompt_cache(cache: Any) -> None:
    if not isinstance(cache, list):
        return
    try:
        import mlx.core as mx
    except ImportError:
        return
    to_eval: list[Any] = []

    def _collect(obj: Any) -> None:
        if obj is None:
            return
        if isinstance(obj, mx.array):
            to_eval.append(obj)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _collect(item)

    for entry in cache:
        if entry is None:
            continue
        state = getattr(entry, "state", None)
        if state is not None:
            _collect(state)
            continue
        caches = getattr(entry, "caches", None)
        if isinstance(caches, (list, tuple)):
            for sub in caches:
                _collect(getattr(sub, "state", None))
    if to_eval:
        try:
            mx.eval(*to_eval)
        except Exception:
            pass


_THINKING_TAIL_RE = re.compile(r"<think>(?:\s*</think>)?\s*")


def _find_thinking_checkpoint_rel(tokenizer: Any, suffix_ids: Sequence[int]) -> Optional[int]:
    """Return index right before a trailing chat-template ``<think>`` stub (or ``None``)."""
    n = len(suffix_ids)
    if n < 2:
        return None
    for k in range(min(12, n - 1), 0, -1):
        tail_text = _decode_ids(tokenizer, list(suffix_ids[-k:]))
        if tail_text and _THINKING_TAIL_RE.fullmatch(tail_text):
            return n - k
    return None


def _snapshot_non_trimmable_states(cache: Any) -> dict[int, Any]:
    """Snapshot non-trimmable cache layers (e.g., ``ArraysCache``) losslessly to CPU bytes (0 GPU RAM)."""
    if not isinstance(cache, list):
        return {}
    try:
        import mlx.core as mx
        import numpy as np
    except ImportError:
        return {}

    snaps: dict[int, Any] = {}
    to_eval: list[Any] = []

    def _collect(obj: Any) -> None:
        if isinstance(obj, mx.array):
            to_eval.append(obj)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _collect(item)

    for idx, entry in enumerate(cache):
        if entry is None or bool(getattr(entry, "is_trimmable", lambda: False)()):
            continue
        if not hasattr(entry, "state"):
            continue
        _collect(entry.state)
    if to_eval:
        mx.eval(*to_eval)

    def _encode(obj: Any) -> Any:
        if obj is None:
            return None
        if isinstance(obj, mx.array):
            if obj.dtype == mx.bfloat16:
                arr_np = np.asarray(obj.view(mx.uint16))
                return ("_mx", tuple(int(d) for d in obj.shape), "bf16", arr_np.tobytes())
            arr_np = np.asarray(obj)
            return ("_mx", tuple(int(d) for d in obj.shape), str(arr_np.dtype), arr_np.tobytes())
        if isinstance(obj, list):
            return ("_list", [_encode(x) for x in obj])
        if isinstance(obj, tuple):
            return ("_tuple", [_encode(x) for x in obj])
        return ("_val", obj)

    for idx, entry in enumerate(cache):
        if entry is None or bool(getattr(entry, "is_trimmable", lambda: False)()):
            continue
        if not hasattr(entry, "state"):
            continue
        snaps[idx] = _encode(entry.state)
    return snaps


def _restore_non_trimmable_states(cache: Any, snaps: dict[int, Any]) -> None:
    """Restore non-trimmable cache layers losslessly from CPU bytes created by ``_snapshot_non_trimmable_states``."""
    import mlx.core as mx
    import numpy as np

    def _decode(obj: Any) -> Any:
        if obj is None:
            return None
        tag = obj[0]
        if tag == "_mx":
            _, shape, dt_str, raw = obj
            if dt_str == "bf16":
                arr_np = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
                return mx.array(arr_np).view(mx.bfloat16)
            arr_np = np.frombuffer(raw, dtype=np.dtype(dt_str)).reshape(shape)
            return mx.array(arr_np)
        if tag == "_list":
            return [_decode(x) for x in obj[1]]
        if tag == "_tuple":
            return tuple(_decode(x) for x in obj[1])
        return obj[1]

    to_eval: list[Any] = []

    def _collect(obj: Any) -> None:
        if isinstance(obj, mx.array):
            to_eval.append(obj)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _collect(item)

    for idx, encoded in snaps.items():
        restored = _decode(encoded)
        cache[idx].state = restored
        _collect(restored)
    if to_eval:
        mx.eval(*to_eval)


def _runtime_version() -> str:
    try:
        import fermat

        ver = getattr(fermat, "__version__", None)
        if ver:
            return str(ver)
    except Exception:
        pass
    try:
        from importlib.metadata import version

        return str(version("xfermat"))
    except Exception as exc:
        raise RuntimeError(
            "Unable to resolve xfermat runtime version from fermat.__version__ or package metadata."
        ) from exc


def _extract_text_content(content: Any) -> str:
    """Normalize string or OpenAI/Anthropic multi-part message content to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                kind = str(item.get("type", "text"))
                if kind in ("text", "input_text", "output_text"):
                    parts.append(str(item.get("text", item.get("content", ""))))
                elif kind == "tool_result":
                    parts.append(_extract_text_content(item.get("content", "")))
                elif kind == "tool_use":
                    name = str(item.get("name", ""))
                    if name:
                        parts.append(
                            "<tool_call>"
                            + json.dumps({"name": name, "arguments": item.get("input", {})}, ensure_ascii=False)
                            + "</tool_call>"
                        )
        return "\n".join(p for p in parts if p)
    if isinstance(content, Mapping):
        if "text" in content:
            return str(content["text"])
        if "content" in content:
            return _extract_text_content(content["content"])
    return str(content)


def _normalize_stop(stop: Any) -> list[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop] if stop else []
    if isinstance(stop, Sequence):
        return [str(s) for s in stop if isinstance(s, str) and s]
    return []


def _parse_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract JSON ``<tool_call>{...}</tool_call>`` or Qwen XML ``<function=name>...</function>`` tool calls."""
    calls: list[dict[str, Any]] = []
    json_matches = list(_TOOL_CALL_RE.finditer(text))
    for match in json_matches:
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, Mapping) or "name" not in payload:
            continue
        raw_args = payload.get("arguments", payload.get("parameters", {}))
        args_json = raw_args if isinstance(raw_args, str) else json.dumps(raw_args)
        calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": str(payload["name"]),
                    "arguments": args_json,
                },
            }
        )
    if calls:
        cleaned = _TOOL_CALL_RE.sub("", text).strip()
        return cleaned, calls

    xml_matches = list(_TOOL_XML_FN_RE.finditer(text))
    if not xml_matches:
        return text, []
    for match in xml_matches:
        fn_name = match.group(1).strip()
        if not fn_name:
            continue
        body_xml = match.group(2)
        params: dict[str, Any] = {}
        for pm in _TOOL_XML_PARAM_RE.finditer(body_xml):
            pkey = pm.group(1).strip()
            pval_raw = pm.group(2).strip()
            if not pkey:
                continue
            try:
                params[pkey] = json.loads(pval_raw)
            except (json.JSONDecodeError, ValueError):
                params[pkey] = pval_raw
        calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": json.dumps(params, ensure_ascii=False),
                },
            }
        )
    if not calls:
        return text, []
    cleaned = _TOOL_XML_FN_RE.sub("", text).strip()
    return cleaned, calls


def _openai_calls_to_anthropic_blocks(calls: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI-formatted tool calls into Anthropic ``tool_use`` content blocks."""
    blocks: list[dict[str, Any]] = []
    for c in calls:
        fn = c.get("function") if isinstance(c, Mapping) else None
        if not isinstance(fn, Mapping):
            continue
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                parsed = {"raw": raw_args}
        elif isinstance(raw_args, Mapping):
            parsed = dict(raw_args)
        else:
            parsed = {}
        raw_id = str(c.get("id") or f"toolu_{uuid.uuid4().hex[:12]}")
        tool_id = raw_id.replace("call_", "toolu_", 1) if raw_id.startswith("call_") else raw_id
        blocks.append(
            {
                "type": "tool_use",
                "id": tool_id,
                "name": str(fn.get("name", "")),
                "input": parsed if isinstance(parsed, dict) else {"value": parsed},
            }
        )
    return blocks


def _format_tools_instruction(tools: Sequence[Mapping[str, Any]]) -> str:
    compact: list[dict[str, Any]] = []
    for t in tools:
        fn = t.get("function") if isinstance(t, Mapping) else None
        if isinstance(fn, Mapping):
            compact.append(
                {
                    "name": fn.get("name"),
                    "description": fn.get("description", ""),
                    "parameters": fn.get("parameters", {}),
                }
            )
        elif isinstance(t, Mapping) and "name" in t:
            compact.append(
                {
                    "name": t.get("name"),
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema", t.get("parameters", {})),
                }
            )
    if not compact:
        return ""
    return (
        "Available tools (invoke cleanly via <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>):\n"
        + json.dumps(compact, ensure_ascii=False)
    )


def _normalize_tool_calls_for_template(tool_calls: Sequence[Any]) -> list[dict[str, Any]]:
    """Convert OpenAI JSON-string tool_call arguments to dicts expected by HF chat templates."""
    out: list[dict[str, Any]] = []
    for tc in tool_calls:
        if not isinstance(tc, Mapping):
            continue
        fn = tc.get("function")
        if isinstance(fn, Mapping):
            raw_args = fn.get("arguments", {})
            parsed_args: Any = raw_args
            if isinstance(raw_args, str):
                try:
                    parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                except Exception:
                    parsed_args = raw_args
            out.append(
                {
                    **({"id": str(tc["id"])} if tc.get("id") else {}),
                    "type": str(tc.get("type", "function") or "function"),
                    "function": {
                        "name": str(fn.get("name", "")),
                        "arguments": parsed_args,
                    },
                }
            )
    return out


def _normalize_anthropic_messages_for_chat(messages: Sequence[Any]) -> list[dict[str, Any]]:
    """Convert Anthropic ``tool_use`` / ``tool_result`` blocks into canonical chat-template messages."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, Mapping):
            continue
        role = str(m.get("role", "user") or "user")
        content = m.get("content", "")
        if not isinstance(content, list):
            out.append({"role": role, "content": _extract_text_content(content)})
            continue
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []
        for blk in content:
            if isinstance(blk, str):
                if blk:
                    text_parts.append(blk)
                continue
            if not isinstance(blk, Mapping):
                continue
            btype = str(blk.get("type", "") or "")
            if btype == "text" and blk.get("text") is not None:
                text_parts.append(str(blk["text"]))
            elif btype == "tool_use":
                inp = blk.get("input", {})
                args_str = inp if isinstance(inp, str) else json.dumps(inp if isinstance(inp, Mapping) else {}, ensure_ascii=False)
                tool_calls.append(
                    {
                        "id": str(blk.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                        "type": "function",
                        "function": {"name": str(blk.get("name", "")), "arguments": args_str},
                    }
                )
            elif btype == "tool_result":
                res_txt = _extract_text_content(blk.get("content", ""))
                if blk.get("is_error") and res_txt and not res_txt.startswith("[error]"):
                    res_txt = f"[error] {res_txt}"
                tool_results.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(blk.get("tool_use_id", "")),
                        "content": res_txt,
                    }
                )
        if tool_calls:
            entry: dict[str, Any] = {"role": role, "content": "".join(text_parts), "tool_calls": tool_calls}
            out.append(entry)
        if tool_results:
            out.extend(tool_results)
            if text_parts:
                out.append({"role": role, "content": "".join(text_parts)})
        elif not tool_calls:
            out.append({"role": role, "content": "".join(text_parts)})
    return out


def _format_response_format_instruction(response_format: Any) -> str:
    """Return a concise system instruction for OpenAI ``response_format`` JSON/schema requests."""
    if not isinstance(response_format, Mapping):
        return ""
    rf_type = str(response_format.get("type", "") or "")
    if rf_type == "json_object":
        return "Respond with a single valid JSON object only (no markdown code fences or extra prose)."
    if rf_type == "json_schema":
        spec = response_format.get("json_schema")
        schema = spec.get("schema") if isinstance(spec, Mapping) else None
        if schema is not None:
            return (
                "Respond with a single valid JSON object matching this JSON Schema only "
                "(no markdown code fences or extra prose):\n"
                + json.dumps(schema, ensure_ascii=False)
            )
        return "Respond with a single valid JSON object only (no markdown code fences or extra prose)."
    return ""


def _format_chat_prompt(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Optional[Sequence[Mapping[str, Any]]] = None,
    chat_template_kwargs: Optional[Mapping[str, Any]] = None,
    response_format: Any = None,
) -> str:
    """Apply tokenizer chat template cleanly with graceful fallback for plain/custom tokenizers."""
    normalized: list[dict[str, Any]] = []
    rf_note = _format_response_format_instruction(response_format)
    if rf_note:
        normalized.append({"role": "system", "content": rf_note})
    for msg in messages:
        role = str(msg.get("role", "user") or "user")
        if role == "developer":
            # Codex CLI / OpenAI reasoning clients send role="developer"; map cleanly to system.
            role = "system"
        content_text = _extract_text_content(msg.get("content", ""))
        entry: dict[str, Any] = {
            "role": role,
            "content": content_text,
        }
        if msg.get("reasoning_content") is not None:
            entry["reasoning_content"] = str(msg["reasoning_content"])
        elif role == "assistant" and "</think>" in content_text:
            thought_part, answer_part = content_text.split("</think>", 1)
            if thought_part.startswith("<think>"):
                thought_part = thought_part[len("<think>") :]
            entry["reasoning_content"] = thought_part
            entry["content"] = answer_part
        if msg.get("name"):
            entry["name"] = str(msg["name"])
        if msg.get("tool_call_id"):
            entry["tool_call_id"] = str(msg["tool_call_id"])
        if msg.get("tool_calls"):
            entry["tool_calls"] = _normalize_tool_calls_for_template(msg["tool_calls"])
        normalized.append(entry)

    tpl_kw: dict[str, Any] = dict(chat_template_kwargs) if isinstance(chat_template_kwargs, Mapping) else {}
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_fn):
        if tools:
            for extra in (tpl_kw, {}):
                try:
                    out = apply_fn(
                        normalized,
                        tools=list(tools),
                        tokenize=False,
                        add_generation_prompt=True,
                        **extra,
                    )
                    if isinstance(out, str):
                        return out
                except Exception:
                    if not extra:
                        break
        enriched = normalized
        if tools:
            tool_note = _format_tools_instruction(tools)
            if tool_note:
                enriched = [{"role": "system", "content": tool_note}, *normalized]
        for extra in (tpl_kw, {}):
            try:
                out = apply_fn(enriched, tokenize=False, add_generation_prompt=True, **extra)
                if isinstance(out, str):
                    return out
            except Exception:
                if not extra:
                    break

    lines: list[str] = []
    if tools:
        tool_note = _format_tools_instruction(tools)
        if tool_note:
            lines.append(f"system: {tool_note}")
    for item in normalized:
        role_lbl = item["role"]
        if role_lbl == "tool":
            tcid = item.get("tool_call_id") or item.get("name") or "tool"
            lines.append(f"tool[{tcid}]: {item['content']}")
        elif item.get("tool_calls"):
            tc_json = json.dumps(item["tool_calls"], ensure_ascii=False)
            prefix = f"{item['content']}\n" if item["content"] else ""
            lines.append(f"assistant: {prefix}<tool_call>{tc_json}</tool_call>")
        else:
            lines.append(f"{role_lbl}: {item['content']}")
    lines.append("assistant: ")
    return "\n".join(lines)


def _encode_text(tokenizer: Any, text: str) -> list[int]:
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        ids = tokenizer.encode(text)
    if not isinstance(ids, list):
        ids = list(ids)
    return [int(x) for x in ids]


def _decode_ids(tokenizer: Any, ids: Sequence[int]) -> str:
    if not ids:
        return ""
    try:
        out = tokenizer.decode(list(ids), skip_special_tokens=True)
    except TypeError:
        out = tokenizer.decode(list(ids))
    return str(out)


def _extract_eos_ids(tokenizer: Any) -> set[int]:
    out: set[int] = set()
    raw_multi = getattr(tokenizer, "eos_token_ids", None)
    if raw_multi is not None:
        try:
            for item in raw_multi:
                out.add(int(item))
        except TypeError:
            out.add(int(raw_multi))
    raw_single = getattr(tokenizer, "eos_token_id", None)
    if raw_single is not None:
        out.add(int(raw_single))
    return out


@dataclass
class ServerConfig:
    """Configuration for the local OpenAI-compatible xFermat server."""

    model: str
    host: str = "127.0.0.1"
    port: int = 8421
    kv_preset: Optional[str] = "balanced_3_16b"
    kv_bits: int = 4
    prefill_chunk_size: int = 512
    doc_cache: bool = False
    doc_cache_dir: Optional[str] = None
    api_key: Optional[str] = None
    served_model_name: Optional[str] = None
    default_max_tokens: int = 512
    wrap_linear: bool = False
    moe_archive: Optional[str] = None
    moe_cache_mb: float = 512.0
    moe_cache_auto: bool = False


@dataclass
class _GenJob:
    prompt: str
    max_tokens: int
    temperature: float
    top_p: float
    stop: list[str]
    out_queue: "queue.Queue[tuple[str, Any]]"
    cancel_event: threading.Event = field(default_factory=threading.Event)


class FermatOpenAIEngine:
    """Single-worker-thread inference engine with compressed KIVI KV & exact-prefix reuse."""

    def __init__(
        self,
        config: ServerConfig,
        *,
        model: Any = None,
        tokenizer: Any = None,
    ) -> None:
        self.config = config
        self._injected_model = model
        self._injected_tokenizer = tokenizer
        if model is not None and hasattr(model, "parameters") and callable(model.parameters):
            try:
                import mlx.core as mx

                mx.eval(model.parameters())
            except Exception:
                pass
        self.model: Any = None
        self.tokenizer: Any = None
        self._eos_ids: set[int] = set()
        self._plugin_report: Any = None
        self._moe_handle: Any = None
        self._effective_moe_cache_mb: float = float(config.moe_cache_mb)
        self._model_param_mb: float = 0.0
        self._working_set_mb: float = _metal_working_set_mb()
        self._kv_enabled: bool = not (config.kv_preset in (None, "", "none") or int(config.kv_bits) == 0)

        self._prompt_cache: Any = None
        self._cached_ids: list[int] = []
        self._ssm_checkpoint: Optional[tuple[list[int], dict[int, Any]]] = None
        self._doc_store: Any = None
        if config.doc_cache:
            from fermat.doc_cache import DocumentKVStore, default_cache_dir

            root = config.doc_cache_dir or str(default_cache_dir())
            self._doc_store = DocumentKVStore(root=root)

        self._jobs: "queue.Queue[Optional[_GenJob]]" = queue.Queue()
        self._ready = threading.Event()
        self._init_error: Optional[BaseException] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._created_ts = int(time.time())

        self.stats: dict[str, Any] = {
            "requests": 0,
            "prefix_hits": 0,
            "doc_cache_hits": 0,
            "layer_major_prefills": 0,
            "total_prompt_tokens": 0,
            "total_cached_tokens": 0,
            "total_completion_tokens": 0,
            "last_kv_mb": 0.0,
            "last_prefill_ms": 0.0,
            "last_decode_tok_s": 0.0,
            "peak_gpu_gb": 0.0,
        }

        self._worker = threading.Thread(
            target=self._worker_main,
            name="fermat-openai-worker",
            daemon=True,
        )
        self._worker.start()
        self._ready.wait()
        if self._init_error is not None:
            raise RuntimeError(f"Failed to initialize FermatOpenAIEngine: {self._init_error}") from self._init_error

    @property
    def served_model_id(self) -> str:
        return self.config.served_model_name or self.config.model

    def metadata(self) -> dict[str, Any]:
        with self._lock:
            stats_snap = dict(self.stats)
        report = self._plugin_report
        is_report_dict = isinstance(report, Mapping)
        compressed_layers = 0 if is_report_dict else (int(getattr(report, "n_fermat_kv", 0)) if report is not None else 0)
        total_layers = (
            int(report.get("layers", 0))
            if is_report_dict
            else (int(getattr(report, "n_layers", 0)) if report is not None else 0)
        )
        arch = (
            str(report.get("mode", "unknown"))
            if is_report_dict
            else (str(getattr(report, "architecture", "unknown")) if report is not None else "unknown")
        )
        fused_decode = False if is_report_dict else any(
            bool(getattr(lp, "fused_decode", False)) for lp in (getattr(report, "layers", None) or [])
        )
        return {
            "id": self.served_model_id,
            "source_model": self.config.model,
            "created": self._created_ts,
            "kv_enabled": self._kv_enabled,
            "kv_preset": None if not self._kv_enabled else self.config.kv_preset,
            "kv_bits": int(self.config.kv_bits),
            "compressed_layers": compressed_layers,
            "total_layers": total_layers,
            "architecture": arch,
            "fused_decode": fused_decode,
            "prefix_cache": True,
            "doc_cache": bool(self.config.doc_cache),
            "moe_streaming": bool(self._moe_handle is not None),
            "effective_prefill_chunk_size": self._effective_prefill_chunk_size(),
            "memory_budget_summary": self._memory_budget_summary(),
            "stats": stats_snap,
        }

    def _memory_budget_summary(self) -> str:
        kv_label = "none" if not self._kv_enabled else str(self.config.kv_preset or f"kivi_{self.config.kv_bits}b")
        moe_mb = float(self._effective_moe_cache_mb) if self._moe_handle is not None else 0.0
        return (
            f"params={self._model_param_mb:.1f} MB, "
            f"effective_chunk={self._effective_prefill_chunk_size()}, "
            f"working_set={self._working_set_mb:.1f} MB, "
            f"moe_cache={moe_mb:.0f} MB, "
            f"kv_preset={kv_label}"
        )

    def _auto_expand_low_pinned_moe_cache(self, handle: Any) -> Optional[float]:
        """Auto-size default 512 MB expert cache to 896 MB for low-pinned (<=1400 MB) MoEs on 8 GB Macs.

        Matches Qwen3.5-35B (1315 MB pinned, KIVI KV) while leaving Qwen4-35B (1546.7 MB pinned,
        native CacheList KV) at 512 MB. Both prefill (<=512 MB; <=128 MB at >=40K) and steady-state
        decode (``_dynamic_decode_moe_cache_cap_mb`` 2240 MB budget) remain strictly bounded <2.40 GB.
        """
        if not bool(self.config.moe_cache_auto) or float(self.config.moe_cache_mb) != 512.0:
            return None
        if not (0.0 < float(self._working_set_mb) <= 6000.0):
            return None
        pinned_mb = float(getattr(handle, "pinned_bytes", 0)) / float(1024**2)
        if not (0.0 < pinned_mb <= 1400.0):
            return None
        prev_handle = self._moe_handle
        self._moe_handle = handle
        try:
            cache_obj = self._find_moe_cache_obj()
        finally:
            self._moe_handle = prev_handle
        if cache_obj is None:
            return None
        target_mb = 896.0
        target_bytes = int(round(target_mb * float(1024**2)))
        with cache_obj._lock:
            cur_max = int(cache_obj.max_bytes)
            if cur_max >= target_bytes:
                return None
            cache_obj.max_bytes = target_bytes
        self._effective_moe_cache_mb = target_mb
        logging.getLogger("fermat.openai_server").info(
            "Auto-expanded low-pinned MoE cache %.0f -> %.0f MB (pinned=%.1f MB, prefill capped <=512 MB).",
            cur_max / float(1024**2),
            target_mb,
            pinned_mb,
        )
        return target_mb

    def _find_moe_cache_obj(self) -> Any:
        pf = getattr(self._moe_handle, "prefetcher", None) if self._moe_handle is not None else None
        cand = getattr(pf, "cache", None) if pf is not None else None
        if cand is not None and hasattr(cand, "max_bytes") and hasattr(cand, "_lock") and hasattr(cand, "_evict_until_fit"):
            return cand
        inner = getattr(self.model, "model", self.model)
        for lyr in getattr(inner, "layers", []) or []:
            mlp_mod = getattr(lyr, "mlp", None)
            sw_mod = getattr(mlp_mod, "switch_mlp", None) if mlp_mod is not None else None
            pf_l = getattr(sw_mod, "prefetcher", None) or getattr(mlp_mod, "prefetcher", None)
            cand_l = getattr(pf_l, "cache", None) if pf_l is not None else None
            if cand_l is not None and hasattr(cand_l, "max_bytes") and hasattr(cand_l, "_lock") and hasattr(cand_l, "_evict_until_fit"):
                return cand_l
        return None

    def _dynamic_decode_moe_cache_cap_mb(self, n_total_tokens: int) -> Optional[float]:
        """Keep steady-state pinned + KV + MoE cache comfortably under 2.45 GB on 8 GB Macs."""
        if self._moe_handle is None or not (0.0 < float(self._working_set_mb) <= 6000.0):
            return None
        pinned_mb = float(getattr(self._moe_handle, "pinned_bytes", 0)) / float(1024**2)
        if pinned_mb <= 0.0:
            return None
        cache_obj = self._find_moe_cache_obj()
        if cache_obj is None:
            return None
        cur_max_mb = float(getattr(cache_obj, "max_bytes", 0)) / float(1024**2)
        if cur_max_mb <= 0.0:
            return None
        cur_kv_mb = self._measure_kv_mb()
        rep = self._plugin_report
        compressed_layers = (
            int(rep.get("compressed_layers", rep.get("n_fermat_kv", 0)) or 0)
            if isinstance(rep, Mapping)
            else int(getattr(rep, "n_fermat_kv", None) or getattr(rep, "compressed_layers", 0) or 0)
        )
        if compressed_layers == 0:
            est_kv_mb = max(cur_kv_mb, float(n_total_tokens) * 0.029)
            budget_mb = 2240.0 - pinned_mb - est_kv_mb
        else:
            est_kv_mb = max(cur_kv_mb, min(320.0, float(n_total_tokens) * 0.010))
            # Leave ~100 MB extra headroom below macOS 8 GB swap cliff (~2.38 GB wired) for KIVI MoE decode.
            budget_mb = 2150.0 - pinned_mb - est_kv_mb
        cap_mb = max(128.0, round(budget_mb, 1))
        if cap_mb < cur_max_mb:
            return float(cap_mb)
        return None

    def _dynamic_prefill_cache_cap_mb(self, n_suffix_tokens: int) -> Optional[float]:
        if float(self._working_set_mb) > 6000.0 and float(self.config.moe_cache_mb) > 1024.0:
            return None
        pinned_mb = (
            float(getattr(self._moe_handle, "pinned_bytes", 0)) / float(1024**2)
            if self._moe_handle is not None
            else float(self._model_param_mb)
        )
        if pinned_mb <= 0.0:
            return float(min(256.0, float(self.config.moe_cache_mb)))
        n_total = len(self._cached_ids) + int(n_suffix_tokens)
        kv_est_mb = min(512.0, float(n_total) * 0.032) if n_total >= 40960 else min(320.0, float(n_total) * 0.032)
        act_est_mb = 420.0 if int(n_suffix_tokens) >= 1024 else 256.0
        headroom_mb = 2320.0 - pinned_mb - kv_est_mb - act_est_mb
        cap = float(max(32.0, min(float(self.config.moe_cache_mb), 512.0, round(headroom_mb, 1))))
        if n_total >= 40960:
            # Keep 48K+ hybrid MoE prefill comfortably under 2.45 GB on 8 GB Unified Memory Macs.
            cap = min(cap, 128.0)
        return cap

    def _effective_prefill_chunk_size(self) -> int:
        cfg_chunk = max(16, int(self.config.prefill_chunk_size))
        if (
            self._moe_handle is None
            and cfg_chunk > 128
            and 0.0 < float(self._working_set_mb) <= 6000.0
            and float(self._model_param_mb) >= 1500.0
        ):
            # Auto-cap dense 4B+ models on 8 GB Unified Memory Macs to prevent >2.5 GB prefill spikes.
            return 128
        return cfg_chunk

    def close(self) -> None:
        if not self._stop_event.is_set():
            self._stop_event.set()
            self._jobs.put(None)
            self._worker.join(timeout=5.0)
        if self._moe_handle is not None:
            close_fn = getattr(self._moe_handle, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            self._moe_handle = None
        # Release model weights, prompt cache, and CPU SSM snapshot so back-to-back server
        # restarts never retain the previous instance's Unified Memory footprint.
        self._ssm_checkpoint = None
        self._prompt_cache = None
        self._cached_ids.clear()
        self.model = None
        self.tokenizer = None
        try:
            import gc

            gc.collect()
            import mlx.core as mx

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
        except Exception:
            pass

    def _load_model_and_tokenizer(self) -> tuple[Any, Any]:
        if self._injected_model is not None and self._injected_tokenizer is not None:
            model = self._injected_model
            tokenizer = self._injected_tokenizer
        else:
            moe_model_ref, resolved_archive, moe_cfg = _resolve_moe_bundle(
                self.config.model,
                self.config.moe_archive,
            )
            if resolved_archive:
                from fermat.moe_stream import convert_and_attach_moe_streaming

                moe_kw: dict[str, Any] = {
                    "archive_path": resolved_archive,
                    "max_expert_cache_mb": float(self.config.moe_cache_mb),
                    "kv_preset": (self.config.kv_preset if self._kv_enabled else None),
                    "kv_bits": (int(self.config.kv_bits) if self._kv_enabled else None),
                    "prefetch_ahead": True,
                    "admission_policy": "freq",
                    "prewarm_hot": True,
                    "verify_crc": False,
                    "decode_page_cache": False,
                    "nocache": True,
                }
                if moe_cfg.get("bits") is not None:
                    moe_kw["bits"] = float(moe_cfg["bits"])
                if moe_cfg.get("group_size") is not None:
                    moe_kw["group_size"] = int(moe_cfg["group_size"])
                handle = convert_and_attach_moe_streaming(moe_model_ref, **moe_kw)
                disabled_blind = _disable_non_hc_blind_prefetch(handle.model)
                if disabled_blind:
                    logging.getLogger("fermat.openai_server").info(
                        "Disabled blind non-HC prefetch on %d MoE layers (preserves HC lookahead on Qwen4).",
                        disabled_blind,
                    )
                hooks_fn = getattr(handle, "set_runtime_hooks", None)
                if callable(hooks_fn):
                    hooks_fn(last_token_logits_only=True, hot_only_mode=False)
                self._moe_handle = handle
                self._auto_expand_low_pinned_moe_cache(handle)
                return handle.model, handle.tokenizer

            from fermat.persistence import load_compressed_model

            try:
                model, tokenizer = load_compressed_model(self.config.model)
            except FileNotFoundError:
                try:
                    import mlx_lm
                except ImportError as exc:
                    raise RuntimeError(
                        "mlx-lm is required to serve Hugging Face / MLX models; install with `pip install 'xfermat[llm]'`."
                    ) from exc
                model, tokenizer = mlx_lm.load(self.config.model)
        if self.config.wrap_linear and model is not None:
            try:
                from fermat.mlx_plugin import wrap_linear_with_fermat

                wrap_linear_with_fermat(model)
            except Exception:
                pass
        return model, tokenizer

    def _build_fresh_cache(self) -> tuple[Any, Any]:
        model = self.model
        if self._moe_handle is not None and hasattr(model, "make_cache") and callable(model.make_cache):
            native_cache = model.make_cache()
            if bool(native_cache) and any(type(c).__name__ == "CacheList" for c in native_cache):
                return list(native_cache), {"mode": "native_cachelist", "layers": len(native_cache)}
            if not self._kv_enabled:
                return list(native_cache), None
        if not self._kv_enabled:
            if hasattr(model, "make_cache") and callable(model.make_cache):
                return model.make_cache(), None
            return None, None
        from fermat.mlx_plugin import attach_fermat_kv

        preset = self.config.kv_preset if self.config.kv_preset not in (None, "", "none", "kivi") else None
        try:
            cache, report = attach_fermat_kv(
                model,
                preset=preset,
                bits=int(self.config.kv_bits),
            )
            return cache, report
        except Exception:
            if hasattr(model, "make_cache") and callable(model.make_cache):
                return model.make_cache(), None
            return None, None

    def _doc_key_for_prefix(self, token_ids: Sequence[int]) -> Optional[str]:
        if self._doc_store is None or len(token_ids) < 256:
            return None
        from fermat.doc_cache import make_document_key

        raw = json.dumps(list(token_ids), separators=(",", ":")).encode("utf-8")
        return make_document_key(
            raw,
            model_id=self.served_model_id,
            config={
                "kv_preset": self.config.kv_preset,
                "kv_bits": int(self.config.kv_bits),
            },
        )

    def _try_restore_doc_cache(self, prefix_ids: Sequence[int]) -> Optional[Any]:
        key = self._doc_key_for_prefix(prefix_ids)
        if key is None or self._doc_store is None:
            return None
        loaded = self._doc_store.load(key, backend="auto")
        if loaded is None:
            return None
        tensors, meta = loaded
        try:
            from fermat.doc_cache import DocCacheError, DocCacheSecurityError, restore_prompt_cache

            return restore_prompt_cache(tensors, meta, backend="mlx")
        except Exception as exc:
            logging.getLogger("fermat.openai_server").warning("doc_cache restore failed: %s", exc)
            if isinstance(exc, DocCacheError) and not isinstance(exc, DocCacheSecurityError):
                try:
                    self._doc_store.delete(key)
                except Exception:
                    pass
            return None

    def _save_doc_cache(self, prefix_ids: Sequence[int], cache: Any) -> None:
        key = self._doc_key_for_prefix(prefix_ids)
        if key is None or self._doc_store is None or not isinstance(cache, list):
            return
        try:
            from fermat.doc_cache import snapshot_prompt_cache

            tensors, meta = snapshot_prompt_cache(cache, flush_residual=True)
            self._doc_store.save(key, tensors, meta)
        except Exception as exc:
            logging.getLogger("fermat.openai_server").warning("doc_cache save failed: %s", exc)

    def _prepare_cache_for_prompt(self, prompt_ids: list[int]) -> tuple[list[int], int, bool, bool]:
        """Reuse or trim rolling prompt KV cache cleanly; return (suffix_ids, cached_tokens, prefix_hit, doc_hit)."""
        doc_hit = False
        if self._prompt_cache is not None and self._cached_ids:
            max_match = min(len(self._cached_ids), len(prompt_ids))
            lcp = 0
            while lcp < max_match and self._cached_ids[lcp] == prompt_ids[lcp]:
                lcp += 1
            if lcp == len(prompt_ids) and lcp > 1:
                lcp -= 1

            if lcp == len(self._cached_ids) and lcp > 0 and lcp < len(prompt_ids):
                return prompt_ids[lcp:], lcp, True, False

            min_trim_reuse = min(len(prompt_ids) - 1, 16)
            if (
                lcp > 0
                and lcp >= min_trim_reuse
                and lcp < len(prompt_ids)
                and isinstance(self._prompt_cache, list)
                and all(c is None or bool(getattr(c, "is_trimmable", lambda: False)()) for c in self._prompt_cache)
            ):
                trim_n = len(self._cached_ids) - lcp
                mutated_any = False
                try:
                    ok = True
                    for c in self._prompt_cache:
                        if c is None:
                            continue
                        mutated_any = True
                        if int(c.trim(trim_n)) != trim_n:
                            ok = False
                            break
                        if trim_n >= 256:
                            try:
                                import mlx.core as mx
                                from fermat.kv_quant import _extract_kv_cache_arrays

                                arrs = _extract_kv_cache_arrays([c])
                                if arrs:
                                    mx.eval(*arrs)
                            except Exception:
                                pass
                    if ok:
                        if trim_n >= 256:
                            try:
                                import mlx.core as mx

                                mx.clear_cache()
                            except Exception:
                                pass
                        self._cached_ids = self._cached_ids[:lcp]
                        return prompt_ids[lcp:], lcp, True, False
                    if mutated_any:
                        # Prevent a partially-trimmed cache from falling through to _ssm_checkpoint double-trim.
                        self._prompt_cache = None
                        self._ssm_checkpoint = None
                except Exception:
                    if mutated_any:
                        self._prompt_cache = None
                        self._ssm_checkpoint = None

            # Hybrid SSM / linear-attention models (e.g., Qwen3.5 ArraysCache) cannot call trim().
            # Restore from the CPU-byte checkpoint captured right before the trailing <think> stub.
            if self._ssm_checkpoint is not None and isinstance(self._prompt_cache, list):
                cp_ids, cp_snaps = self._ssm_checkpoint
                cp_len = len(cp_ids)
                if (
                    cp_len > 0
                    and len(prompt_ids) > cp_len
                    and len(self._cached_ids) >= cp_len
                    and prompt_ids[:cp_len] == cp_ids
                    and cp_snaps
                    and all(
                        c is None
                        or bool(getattr(c, "is_trimmable", lambda: False)())
                        or (i in cp_snaps)
                        for i, c in enumerate(self._prompt_cache)
                    )
                ):
                    trim_n = len(self._cached_ids) - cp_len
                    try:
                        import mlx.core as mx

                        ok = True
                        for i, c in enumerate(self._prompt_cache):
                            if c is None or i in cp_snaps:
                                continue
                            if trim_n > 0:
                                if int(c.trim(trim_n)) != trim_n:
                                    ok = False
                                    break
                                if trim_n >= 256:
                                    try:
                                        from fermat.kv_quant import _extract_kv_cache_arrays

                                        arrs = _extract_kv_cache_arrays([c])
                                        if arrs:
                                            mx.eval(*arrs)
                                    except Exception:
                                        pass
                        if ok:
                            _restore_non_trimmable_states(self._prompt_cache, cp_snaps)
                            if hasattr(mx, "clear_cache"):
                                mx.clear_cache()
                            self._cached_ids = list(cp_ids)
                            return prompt_ids[cp_len:], cp_len, True, False
                    except Exception:
                        pass

        self._ssm_checkpoint = None
        self._cached_ids = []
        if len(prompt_ids) > 1:
            restored = self._try_restore_doc_cache(prompt_ids[:-1])
            if restored is not None:
                self._prompt_cache = restored
                self._cached_ids = list(prompt_ids[:-1])
                doc_hit = True
                return [prompt_ids[-1]], len(self._cached_ids), True, True
            cp_rel = _find_thinking_checkpoint_rel(self.tokenizer, prompt_ids)
            if cp_rel is not None and cp_rel >= 256:
                restored_cp = self._try_restore_doc_cache(prompt_ids[:cp_rel])
                if restored_cp is not None:
                    self._prompt_cache = restored_cp
                    self._cached_ids = list(prompt_ids[:cp_rel])
                    snaps = _snapshot_non_trimmable_states(restored_cp)
                    self._ssm_checkpoint = (list(self._cached_ids), snaps) if snaps else None
                    doc_hit = True
                    return prompt_ids[cp_rel:], cp_rel, True, True

        cache, report = self._build_fresh_cache()
        self._prompt_cache = cache
        if report is not None and self._plugin_report is None:
            self._plugin_report = report
        return list(prompt_ids), 0, False, doc_hit

    def _forward_model(self, tokens_arr: Any) -> Any:
        if hasattr(self.model, "forward_with_cache") and callable(self.model.forward_with_cache):
            logits, next_cache = self.model.forward_with_cache(
                tokens_arr,
                cache=self._prompt_cache,
                preallocate_cache=(self._prompt_cache is None),
                kv_bits=int(self.config.kv_bits) if (self._kv_enabled and int(self.config.kv_bits) in (2, 4)) else None,
            )
            self._prompt_cache = next_cache
            return logits
        return self.model(tokens_arr, cache=self._prompt_cache)

    def _prefill_tokens_chunk(
        self,
        tokens: list[int],
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> bool:
        import mlx.core as mx

        used_layer_major = False
        if not tokens:
            return False
        if (
            self._moe_handle is not None
            and len(tokens) >= 31
            and self._prompt_cache is not None
        ):
            from fermat.moe_stream import prefill_moe_layer_major

            cfg_chunk = self._effective_prefill_chunk_size()
            attn_chunk = min(cfg_chunk, 256, max(16, len(tokens) - 1)) if len(tokens) > 16 else max(1, len(tokens) - 1)
            macro_chunk = max(
                attn_chunk,
                4096 if (0.0 < float(self._working_set_mb) <= 6000.0 or float(self.config.moe_cache_mb) <= 1024.0) else 8192,
            )
            prefill_cap_mb = self._dynamic_prefill_cache_cap_mb(len(tokens) + 1)
            try:
                used_layer_major = bool(
                    prefill_moe_layer_major(
                        self.model,
                        tokens,
                        self._prompt_cache,
                        attn_chunk_size=attn_chunk,
                        macro_chunk_size=macro_chunk,
                        prefill_cache_cap_mb=prefill_cap_mb,
                        cancel_event=cancel_event,
                    )
                )
                if used_layer_major:
                    _materialize_prompt_cache(self._prompt_cache)
            except Exception as exc:
                if cancel_event is not None and cancel_event.is_set():
                    raise
                if type(exc).__name__ == "MoEStreamingCancelled":
                    raise
                used_layer_major = False
        if not used_layer_major:
            arr = mx.array(tokens, dtype=mx.int32)[None, :]
            try:
                from fermat.kv_quant import chunked_prefill_with_cache

                _, next_cache = chunked_prefill_with_cache(
                    self.model,
                    arr,
                    cache=self._prompt_cache,
                    chunk_size=self._effective_prefill_chunk_size(),
                )
                self._prompt_cache = next_cache
            except Exception:
                out = self._forward_model(arr)
                mx.eval(out)
        self._cached_ids.extend(tokens)
        return used_layer_major

    def _prefill_suffix(
        self,
        suffix_ids: list[int],
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> tuple[Any, bool]:
        import mlx.core as mx

        used_layer_major = False
        if len(suffix_ids) > 1:
            has_non_trimmable = isinstance(self._prompt_cache, list) and any(
                c is not None and not bool(getattr(c, "is_trimmable", lambda: False)()) and hasattr(c, "state")
                for c in self._prompt_cache
            )
            cp_rel = _find_thinking_checkpoint_rel(self.tokenizer, suffix_ids) if has_non_trimmable else None
            if cp_rel is not None and 0 < cp_rel < len(suffix_ids):
                head_cp = suffix_ids[:cp_rel]
                tail_full = suffix_ids[cp_rel:]
                used_layer_major = self._prefill_tokens_chunk(head_cp, cancel_event=cancel_event)
                if self.config.doc_cache and len(self._cached_ids) >= 256:
                    self._save_doc_cache(self._cached_ids, self._prompt_cache)
                snaps = _snapshot_non_trimmable_states(self._prompt_cache)
                self._ssm_checkpoint = (list(self._cached_ids), snaps) if snaps else None
                # Run the entire trailing <think> stub in a single forward sweep (2 sweeps total instead of 3).
                tail_arr = mx.array(tail_full, dtype=mx.int32)[None, :]
                out_tail = self._forward_model(tail_arr)
                logits = out_tail[:, -1:, :] if (getattr(out_tail, "ndim", 0) == 3 and int(out_tail.shape[1]) > 1) else out_tail
                mx.eval(logits)
                self._cached_ids.extend(tail_full)
                return logits, used_layer_major
            if (
                len(suffix_ids) <= 8
                and self._ssm_checkpoint is not None
                and self._ssm_checkpoint[0] == self._cached_ids
            ):
                tail_arr = mx.array(suffix_ids, dtype=mx.int32)[None, :]
                out_tail = self._forward_model(tail_arr)
                logits = out_tail[:, -1:, :] if (getattr(out_tail, "ndim", 0) == 3 and int(out_tail.shape[1]) > 1) else out_tail
                mx.eval(logits)
                self._cached_ids.extend(suffix_ids)
                return logits, used_layer_major
            head = suffix_ids[:-1]
            used_layer_major = self._prefill_tokens_chunk(head, cancel_event=cancel_event)
            if self.config.doc_cache and len(self._cached_ids) >= 256:
                self._save_doc_cache(self._cached_ids, self._prompt_cache)

        last_arr = mx.array([[suffix_ids[-1]]], dtype=mx.int32)
        logits = self._forward_model(last_arr)
        mx.eval(logits)
        self._cached_ids.append(suffix_ids[-1])
        return logits, used_layer_major

    def _sample_next(self, logits: Any, *, temperature: float, top_p: float) -> int:
        import mlx.core as mx

        step_logits = logits[:, -1, :] if getattr(logits, "ndim", 0) == 3 else logits
        if float(temperature) <= 0.0:
            tok = mx.argmax(step_logits, axis=-1)
            mx.eval(tok)
            return int(tok.item())

        try:
            from mlx_lm.sample_utils import make_sampler

            sampler = make_sampler(temp=float(temperature), top_p=float(top_p))
            tok = sampler(step_logits)
            mx.eval(tok)
            return int(tok.item())
        except Exception:
            scaled = step_logits / max(float(temperature), 1e-5)
            tok = mx.random.categorical(scaled)
            mx.eval(tok)
            return int(tok.item())

    def _measure_kv_mb(self) -> float:
        if not isinstance(self._prompt_cache, list):
            return 0.0
        try:
            from fermat.mlx_plugin import kv_cache_nbytes

            info = kv_cache_nbytes(self._prompt_cache)
            return round(float(info.get("total", 0)) / float(1024**2), 3)
        except Exception:
            return 0.0

    def _worker_main(self) -> None:
        try:
            import mlx.core as mx

            try:
                mx.set_default_device(mx.default_device())
            except Exception:
                pass
            self.model, self.tokenizer = self._load_model_and_tokenizer()
            if self._injected_model is None and hasattr(self.model, "parameters") and callable(self.model.parameters):
                mx.eval(self.model.parameters())
            self._model_param_mb = _estimate_model_param_mb(self.model)
            if (
                self._moe_handle is None
                and 0.0 < float(self._working_set_mb) <= 6000.0
                and float(self._model_param_mb) >= 1500.0
                and hasattr(mx, "set_cache_limit")
            ):
                mx.set_cache_limit(128 * 1024 * 1024)
            self._eos_ids = _extract_eos_ids(self.tokenizer)
            if self._moe_handle is not None and getattr(self._moe_handle, "kv_report", None) is not None:
                self._plugin_report = self._moe_handle.kv_report
                self._prompt_cache = getattr(self._moe_handle, "kv_cache", None)
                self._cached_ids = []
            else:
                _, report = self._build_fresh_cache()
                self._plugin_report = report
                self._prompt_cache = None
        except BaseException as exc:
            self._init_error = exc
            self._ready.set()
            return
        self._ready.set()
        logging.getLogger("fermat.openai_server").info(
            "FermatOpenAIEngine ready (%s)", self._memory_budget_summary()
        )

        while not self._stop_event.is_set():
            job = self._jobs.get()
            if job is None:
                break
            try:
                self._execute_job(job)
            except BaseException as exc:
                job.out_queue.put(("error", f"{type(exc).__name__}: {exc}"))

    def _execute_job(self, job: _GenJob) -> None:
        import mlx.core as mx

        prompt_ids = _encode_text(self.tokenizer, job.prompt)
        if not prompt_ids:
            prompt_ids = [0]

        moe_cache_obj: Any = None
        orig_moe_max_bytes: Optional[int] = None
        decode_cap_mb = self._dynamic_decode_moe_cache_cap_mb(len(prompt_ids) + max(0, int(job.max_tokens)))
        if decode_cap_mb is not None:
            moe_cache_obj = self._find_moe_cache_obj()
            if moe_cache_obj is not None:
                cap_bytes = int(round(decode_cap_mb * float(1024**2)))
                with moe_cache_obj._lock:
                    cur_max = int(moe_cache_obj.max_bytes)
                    if 0 < cap_bytes < cur_max:
                        orig_moe_max_bytes = cur_max
                        moe_cache_obj.max_bytes = cap_bytes
                        moe_cache_obj._evict_until_fit(needed=0)
                if orig_moe_max_bytes is not None and hasattr(mx, "clear_cache"):
                    mx.clear_cache()

        if hasattr(mx, "reset_peak_memory"):
            mx.reset_peak_memory()

        hooks_fn = getattr(self._moe_handle, "set_runtime_hooks", None) if self._moe_handle is not None else None
        if callable(hooks_fn):
            hooks_fn(cancel_event=job.cancel_event, last_token_logits_only=True, hot_only_mode=False)

        try:
            t0 = time.perf_counter()
            suffix_ids, cached_tokens, prefix_hit, doc_hit = self._prepare_cache_for_prompt(prompt_ids)
            logits, used_layer_major = self._prefill_suffix(suffix_ids, cancel_event=job.cancel_event)
            prefill_ms = (time.perf_counter() - t0) * 1000.0

            max_tokens = max(1, int(job.max_tokens))
            stop_seqs = job.stop
            max_stop_len = max((len(s) for s in stop_seqs), default=0)

            generated_ids: list[int] = []
            raw_text = ""
            emitted_len = 0
            finish_reason = "length"
            t_dec_start = time.perf_counter()

            for step in range(max_tokens):
                if job.cancel_event.is_set() or self._stop_event.is_set():
                    finish_reason = "stop"
                    break

                next_id = self._sample_next(
                    logits,
                    temperature=job.temperature,
                    top_p=job.top_p,
                )
                if next_id in self._eos_ids:
                    finish_reason = "stop"
                    break

                generated_ids.append(next_id)
                decoded = _decode_ids(self.tokenizer, generated_ids)
                if "\ufffd" in decoded[emitted_len:]:
                    # Hold incomplete multi-byte UTF-8 boundary until the following token arrives.
                    safe_end = decoded.find("\ufffd", emitted_len)
                elif max_stop_len > 1:
                    safe_end = max(emitted_len, len(decoded) - (max_stop_len - 1))
                else:
                    safe_end = len(decoded)

                raw_text = decoded
                if stop_seqs:
                    cut_idx: Optional[int] = None
                    search_from = max(0, emitted_len - max_stop_len)
                    for s in stop_seqs:
                        idx = raw_text.find(s, search_from)
                        if idx != -1 and (cut_idx is None or idx < cut_idx):
                            cut_idx = idx
                    if cut_idx is not None:
                        raw_text = raw_text[:cut_idx]
                        safe_end = min(safe_end, cut_idx)
                        if cut_idx > emitted_len:
                            chunk = raw_text[emitted_len:cut_idx]
                            emitted_len = cut_idx
                            if chunk:
                                job.out_queue.put(("delta", chunk))
                        finish_reason = "stop"
                        break

                if safe_end > emitted_len:
                    chunk = raw_text[emitted_len:safe_end]
                    emitted_len = safe_end
                    if chunk:
                        job.out_queue.put(("delta", chunk))

                if step + 1 >= max_tokens:
                    finish_reason = "length"
                    break

                step_arr = mx.array([[next_id]], dtype=mx.int32)
                logits = self._forward_model(step_arr)
                mx.eval(logits)
                self._cached_ids.append(next_id)

            if finish_reason != "stop" or emitted_len < len(raw_text):
                tail = raw_text[emitted_len:]
                if tail:
                    emitted_len = len(raw_text)
                    job.out_queue.put(("delta", tail))

            dec_s = max(time.perf_counter() - t_dec_start, 1e-6)
            n_gen = len(generated_ids)
            decode_tok_s = round(float(n_gen) / dec_s, 2) if n_gen > 0 else 0.0
            kv_mb = self._measure_kv_mb()
            peak_gb = (
                round(float(mx.get_peak_memory()) / float(1024**3), 4)
                if hasattr(mx, "get_peak_memory")
                else 0.0
            )
        finally:
            if moe_cache_obj is not None and orig_moe_max_bytes is not None:
                with moe_cache_obj._lock:
                    moe_cache_obj.max_bytes = orig_moe_max_bytes
            if callable(hooks_fn):
                hooks_fn(cancel_event=None, last_token_logits_only=True, hot_only_mode=False)
            if hasattr(mx, "clear_cache") and (
                self._moe_handle is not None or float(self._model_param_mb) >= 1500.0
            ):
                mx.clear_cache()

        with self._lock:
            self.stats["requests"] += 1
            if prefix_hit:
                self.stats["prefix_hits"] += 1
            if doc_hit:
                self.stats["doc_cache_hits"] += 1
            if used_layer_major:
                self.stats["layer_major_prefills"] += 1
            self.stats["total_prompt_tokens"] += len(prompt_ids)
            self.stats["total_cached_tokens"] += cached_tokens
            self.stats["total_completion_tokens"] += n_gen
            self.stats["last_kv_mb"] = kv_mb
            self.stats["last_prefill_ms"] = round(prefill_ms, 2)
            self.stats["last_decode_tok_s"] = decode_tok_s
            self.stats["peak_gpu_gb"] = max(float(self.stats["peak_gpu_gb"]), peak_gb)

        job.out_queue.put(
            (
                "done",
                {
                    "text": raw_text,
                    "finish_reason": finish_reason,
                    "prompt_tokens": len(prompt_ids),
                    "cached_tokens": cached_tokens,
                    "completion_tokens": n_gen,
                    "total_tokens": len(prompt_ids) + n_gen,
                    "prefix_hit": prefix_hit,
                    "doc_hit": doc_hit,
                    "moe_layer_major_prefill": used_layer_major,
                    "kv_mb": kv_mb,
                    "prefill_ms": round(prefill_ms, 2),
                    "decode_tok_s": decode_tok_s,
                    "peak_gpu_gb": peak_gb,
                },
            )
        )

    def stream(
        self,
        prompt: str,
        *,
        max_tokens: Optional[int] = None,
        temperature: float = 0.7,
        top_p: float = 0.95,
        stop: Optional[Sequence[str]] = None,
    ) -> Iterator[tuple[str, Any]]:
        job = _GenJob(
            prompt=prompt,
            max_tokens=int(max_tokens if max_tokens is not None else self.config.default_max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            stop=list(stop or []),
            out_queue=queue.Queue(),
        )
        self._jobs.put(job)
        try:
            while True:
                kind, payload = job.out_queue.get()
                if kind == "error":
                    raise RuntimeError(str(payload))
                yield kind, payload
                if kind == "done":
                    break
        finally:
            job.cancel_event.set()


class FermatOpenAIServer(ThreadingHTTPServer):
    """Threaded HTTP server exposing OpenAI and Anthropic local endpoints backed by FermatOpenAIEngine."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        engine: FermatOpenAIEngine,
        config: ServerConfig,
    ) -> None:
        self.engine = engine
        self.config = config
        super().__init__(server_address, _OpenAIRequestHandler)

    def server_close(self) -> None:
        try:
            super().server_close()
        finally:
            self.engine.close()


def _authorized(headers: Any, expected_key: Optional[str]) -> bool:
    if not expected_key:
        return True
    auth = str(headers.get("Authorization", "") or "").strip()
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
        if hmac.compare_digest(token, expected_key):
            return True
    x_key = str(headers.get("X-API-Key", "") or "").strip()
    if x_key and hmac.compare_digest(x_key, expected_key):
        return True
    return False


class _OpenAIRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: FermatOpenAIServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header(
            "Access-Control-Allow-Headers",
            "Authorization, Content-Type, X-API-Key, anthropic-version, anthropic-beta",
        )
        self.send_header(
            "Access-Control-Expose-Headers",
            "X-Fermat-AirGap, X-Fermat-Version, X-Fermat-KV-MB, X-Fermat-Prefix-Hit, "
            "X-Fermat-Doc-Hit, X-Fermat-Cached-Tokens, X-Fermat-Prefill-Ms, "
            "X-Fermat-Decode-Tok-S, X-Fermat-Peak-GPU-GB",
        )
        self.send_header("X-Fermat-AirGap", "100%-on-device")
        self.send_header("X-Fermat-Version", _runtime_version())

    @staticmethod
    def _fermat_headers(done_meta: Mapping[str, Any]) -> dict[str, str]:
        return {
            "X-Fermat-KV-MB": str(done_meta["kv_mb"]),
            "X-Fermat-Prefix-Hit": "true" if done_meta["prefix_hit"] else "false",
            "X-Fermat-Doc-Hit": "true" if done_meta["doc_hit"] else "false",
            "X-Fermat-Cached-Tokens": str(int(done_meta["cached_tokens"])),
            "X-Fermat-Prefill-Ms": str(done_meta["prefill_ms"]),
            "X-Fermat-Decode-Tok-S": str(done_meta["decode_tok_s"]),
            "X-Fermat-Peak-GPU-GB": str(done_meta["peak_gpu_gb"]),
        }

    def _send_json(
        self,
        code: int,
        payload: Mapping[str, Any],
        *,
        extra_headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self._send_cors_headers()
        if extra_headers:
            for hk, hv in extra_headers.items():
                self.send_header(hk, hv)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, code: int, message: str, err_type: str = "invalid_request_error") -> None:
        self._send_json(
            code,
            {
                "error": {
                    "message": message,
                    "type": err_type,
                    "code": code,
                }
            },
        )

    def _start_sse(self) -> None:
        self.send_response(HTTPStatus.OK)
        self._send_cors_headers()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def _write_sse(self, data: str, *, event: Optional[str] = None) -> None:
        chunk = f"event: {event}\ndata: {data}\n\n" if event else f"data: {data}\n\n"
        self.wfile.write(chunk.encode("utf-8"))
        self.wfile.flush()

    def _read_json_body(self) -> Optional[dict[str, Any]]:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid Content-Length header.")
            return None
        if length <= 0 or length > 32 * 1024 * 1024:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Request body missing or too large.")
            return None
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, f"Malformed JSON body: {exc}")
            return None
        if not isinstance(parsed, dict):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "JSON request body must be an object.")
            return None
        return parsed

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        if not _authorized(self.headers, self.server.config.api_key):
            self._send_error_json(HTTPStatus.UNAUTHORIZED, "Invalid or missing API key.", "authentication_error")
            return
        path = urllib.parse.urlsplit(self.path).path.rstrip("/") or "/"
        meta = self.server.engine.metadata()
        if path in ("/health", "/v1/health"):
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "version": _runtime_version(),
                    "model": meta["id"],
                    "kv_enabled": meta["kv_enabled"],
                    "kv_preset": meta["kv_preset"],
                    "kv_bits": meta["kv_bits"],
                    "compressed_layers": meta["compressed_layers"],
                    "prefix_cache": True,
                    "doc_cache": meta["doc_cache"],
                    "moe_streaming": meta["moe_streaming"],
                    "effective_prefill_chunk_size": meta["effective_prefill_chunk_size"],
                    "memory_budget_summary": meta["memory_budget_summary"],
                    "stats": meta["stats"],
                },
            )
            return
        if path in ("/v1/models", "/models"):
            self._send_json(
                HTTPStatus.OK,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": meta["id"],
                            "object": "model",
                            "created": meta["created"],
                            "owned_by": "xfermat",
                            "x_fermat": {
                                "source_model": meta["source_model"],
                                "kv_preset": meta["kv_preset"],
                                "kv_bits": meta["kv_bits"],
                                "prefix_cache": True,
                                "doc_cache": meta["doc_cache"],
                                "moe_streaming": meta["moe_streaming"],
                            },
                        }
                    ],
                },
            )
            return
        self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}", "not_found_error")

    def do_POST(self) -> None:
        if not _authorized(self.headers, self.server.config.api_key):
            self._send_error_json(HTTPStatus.UNAUTHORIZED, "Invalid or missing API key.", "authentication_error")
            return
        path = urllib.parse.urlsplit(self.path).path.rstrip("/")
        body = self._read_json_body()
        if body is None:
            return
        if path in ("/v1/chat/completions", "/chat/completions"):
            self._handle_chat_completions(body)
            return
        if path in ("/v1/completions", "/completions"):
            self._handle_completions(body)
            return
        if path == "/v1/messages":
            self._handle_anthropic_messages(body)
            return
        self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}", "not_found_error")

    def _resolve_gen_params(self, body: Mapping[str, Any]) -> tuple[int, float, float, list[str], bool]:
        max_raw = body.get("max_completion_tokens", body.get("max_tokens", self.server.config.default_max_tokens))
        max_tokens = max(1, int(max_raw))
        temperature = float(body.get("temperature", 0.7))
        top_p = float(body.get("top_p", 0.95))
        stop = _normalize_stop(body.get("stop", body.get("stop_sequences")))
        stream = bool(body.get("stream", False))
        return max_tokens, temperature, top_p, stop, stream

    @staticmethod
    def _usage_payload(done_meta: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "prompt_tokens": int(done_meta["prompt_tokens"]),
            "completion_tokens": int(done_meta["completion_tokens"]),
            "total_tokens": int(done_meta["total_tokens"]),
            "prompt_tokens_details": {
                "cached_tokens": int(done_meta["cached_tokens"]),
            },
        }

    @staticmethod
    def _fermat_ext(done_meta: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "kv_mb": done_meta["kv_mb"],
            "prefix_hit": bool(done_meta["prefix_hit"]),
            "doc_hit": bool(done_meta["doc_hit"]),
            "moe_layer_major_prefill": bool(done_meta.get("moe_layer_major_prefill", False)),
            "cached_tokens": int(done_meta["cached_tokens"]),
            "prefill_ms": done_meta["prefill_ms"],
            "decode_tok_s": done_meta["decode_tok_s"],
            "peak_gpu_gb": done_meta["peak_gpu_gb"],
        }

    def _handle_chat_completions(self, body: Mapping[str, Any]) -> None:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "`messages` must be a non-empty list.")
            return
        if body.get("n") is not None and int(body["n"]) != 1:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Only `n=1` is supported by this local runtime.")
            return
        tools = body.get("tools")
        tools_active = isinstance(tools, Sequence) and not isinstance(tools, (str, bytes)) and len(tools) > 0
        raw_tpl_kw = body.get("chat_template_kwargs")
        tpl_kw: dict[str, Any] = dict(raw_tpl_kw) if isinstance(raw_tpl_kw, Mapping) else {}
        if "enable_thinking" not in tpl_kw and tools_active and body.get("reasoning_effort") is None:
            tpl_kw["enable_thinking"] = False
        prompt = _format_chat_prompt(
            self.server.engine.tokenizer,
            messages,
            tools=tools if tools_active else None,
            chat_template_kwargs=tpl_kw or None,
            response_format=body.get("response_format"),
        )
        max_tokens, temperature, top_p, stop, stream = self._resolve_gen_params(body)
        req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        model_id = str(body.get("model") or self.server.engine.served_model_id)

        if not stream:
            try:
                done_meta: Optional[dict[str, Any]] = None
                for kind, payload in self.server.engine.stream(
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop=stop,
                ):
                    if kind == "done":
                        done_meta = payload
                assert done_meta is not None
            except Exception as exc:
                self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), "server_error")
                return

            raw_text = str(done_meta["text"])
            thinking_text, visible_text = _split_thinking(raw_text)
            clean_text, tool_calls = _parse_tool_calls(visible_text) if tools_active else (visible_text, [])
            msg_obj: dict[str, Any] = {
                "role": "assistant",
                "content": clean_text if (clean_text or not tool_calls) else None,
            }
            if thinking_text:
                msg_obj["reasoning_content"] = thinking_text
            finish_reason = done_meta["finish_reason"]
            if tool_calls:
                msg_obj["tool_calls"] = tool_calls
                finish_reason = "tool_calls"

            self._send_json(
                HTTPStatus.OK,
                {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": msg_obj,
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": self._usage_payload(done_meta),
                    "x_fermat": self._fermat_ext(done_meta),
                },
                extra_headers=self._fermat_headers(done_meta),
            )
            return

        stream_opts = body.get("stream_options") or {}
        include_usage = bool(stream_opts.get("include_usage", True)) if isinstance(stream_opts, Mapping) else True
        try:
            self._start_sse()
            self._write_sse(
                json.dumps(
                    {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    }
                )
            )
            done_meta = None
            tool_filter = _ToolStreamFilter(suppress_tools=tools_active, strip_thinking=True)
            for kind, payload in self.server.engine.stream(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop,
            ):
                if kind == "delta":
                    out_piece = tool_filter.feed(str(payload))
                    if out_piece:
                        self._write_sse(
                            json.dumps(
                                {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_id,
                                    "choices": [{"index": 0, "delta": {"content": out_piece}, "finish_reason": None}],
                                }
                            )
                        )
                elif kind == "done":
                    done_meta = payload

            rem = tool_filter.flush()
            if rem:
                self._write_sse(
                    json.dumps(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {"content": rem}, "finish_reason": None}],
                        }
                    )
                )

            if done_meta is not None:
                _, visible_done = _split_thinking(str(done_meta["text"]))
                _, tool_calls = _parse_tool_calls(visible_done) if tools_active else ("", [])
                final_delta: dict[str, Any] = {}
                finish_reason = done_meta["finish_reason"]
                if tool_calls:
                    final_delta["tool_calls"] = [
                        {
                            "index": idx,
                            **tc,
                        }
                        for idx, tc in enumerate(tool_calls)
                    ]
                    finish_reason = "tool_calls"
                final_chunk: dict[str, Any] = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": final_delta, "finish_reason": finish_reason}],
                    "x_fermat": self._fermat_ext(done_meta),
                }
                if include_usage:
                    final_chunk["usage"] = self._usage_payload(done_meta)
                self._write_sse(json.dumps(final_chunk))
            self._write_sse("[DONE]")
        except (BrokenPipeError, ConnectionResetError):
            return

    def _handle_completions(self, body: Mapping[str, Any]) -> None:
        raw_prompt = body.get("prompt")
        if raw_prompt is None:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "`prompt` is required.")
            return
        prompt = raw_prompt[0] if isinstance(raw_prompt, list) and raw_prompt else str(raw_prompt)
        max_tokens, temperature, top_p, stop, stream = self._resolve_gen_params(body)
        req_id = f"cmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        model_id = str(body.get("model") or self.server.engine.served_model_id)

        if not stream:
            try:
                done_meta: Optional[dict[str, Any]] = None
                for kind, payload in self.server.engine.stream(
                    str(prompt),
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop=stop,
                ):
                    if kind == "done":
                        done_meta = payload
                assert done_meta is not None
            except Exception as exc:
                self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), "server_error")
                return

            self._send_json(
                HTTPStatus.OK,
                {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "text": done_meta["text"],
                            "finish_reason": done_meta["finish_reason"],
                        }
                    ],
                    "usage": self._usage_payload(done_meta),
                    "x_fermat": self._fermat_ext(done_meta),
                },
                extra_headers=self._fermat_headers(done_meta),
            )
            return

        try:
            self._start_sse()
            done_meta = None
            for kind, payload in self.server.engine.stream(
                str(prompt),
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop,
            ):
                if kind == "delta":
                    self._write_sse(
                        json.dumps(
                            {
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "text": payload, "finish_reason": None}],
                            }
                        )
                    )
                elif kind == "done":
                    done_meta = payload
            if done_meta is not None:
                self._write_sse(
                    json.dumps(
                        {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "text": "", "finish_reason": done_meta["finish_reason"]}],
                            "usage": self._usage_payload(done_meta),
                            "x_fermat": self._fermat_ext(done_meta),
                        }
                    )
                )
            self._write_sse("[DONE]")
        except (BrokenPipeError, ConnectionResetError):
            return

    def _handle_anthropic_messages(self, body: Mapping[str, Any]) -> None:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "`messages` must be a non-empty list.")
            return
        chat_msgs: list[dict[str, Any]] = []
        sys_txt = _extract_text_content(body.get("system"))
        if sys_txt:
            chat_msgs.append({"role": "system", "content": sys_txt})
        chat_msgs.extend(_normalize_anthropic_messages_for_chat(messages))
        tools = body.get("tools")
        tools_active = isinstance(tools, Sequence) and not isinstance(tools, (str, bytes)) and len(tools) > 0
        thinking_cfg = body.get("thinking")
        want_thinking = isinstance(thinking_cfg, Mapping) and str(thinking_cfg.get("type", "")).lower() == "enabled"
        raw_tpl_kw = body.get("chat_template_kwargs")
        tpl_kw: dict[str, Any] = dict(raw_tpl_kw) if isinstance(raw_tpl_kw, Mapping) else {}
        if "enable_thinking" not in tpl_kw:
            tpl_kw["enable_thinking"] = want_thinking
        prompt = _format_chat_prompt(
            self.server.engine.tokenizer,
            chat_msgs,
            tools=tools if tools_active else None,
            chat_template_kwargs=tpl_kw,
        )
        max_tokens, temperature, top_p, stop, stream = self._resolve_gen_params(body)
        req_id = f"msg_{uuid.uuid4().hex[:16]}"
        model_id = str(body.get("model") or self.server.engine.served_model_id)

        if not stream:
            try:
                done_meta: Optional[dict[str, Any]] = None
                for kind, payload in self.server.engine.stream(
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop=stop,
                ):
                    if kind == "done":
                        done_meta = payload
                assert done_meta is not None
            except Exception as exc:
                self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), "server_error")
                return

            thinking_text, visible_text = _split_thinking(str(done_meta["text"]))
            cleaned_text, calls = _parse_tool_calls(visible_text)
            tool_blocks = _openai_calls_to_anthropic_blocks(calls)
            content_blocks: list[dict[str, Any]] = []
            if want_thinking and thinking_text:
                content_blocks.append({"type": "thinking", "thinking": thinking_text})
            if cleaned_text:
                content_blocks.append({"type": "text", "text": cleaned_text})
            content_blocks.extend(tool_blocks)
            if not content_blocks:
                content_blocks.append({"type": "text", "text": ""})
            stop_reason = (
                "tool_use"
                if tool_blocks
                else ("max_tokens" if done_meta["finish_reason"] == "length" else "end_turn")
            )
            self._send_json(
                HTTPStatus.OK,
                {
                    "id": req_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model_id,
                    "content": content_blocks,
                    "stop_reason": stop_reason,
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": int(done_meta["prompt_tokens"]),
                        "output_tokens": int(done_meta["completion_tokens"]),
                        "cache_read_input_tokens": int(done_meta["cached_tokens"]),
                    },
                    "x_fermat": self._fermat_ext(done_meta),
                },
                extra_headers=self._fermat_headers(done_meta),
            )
            return

        try:
            self._start_sse()
            self._write_sse(
                json.dumps(
                    {
                        "type": "message_start",
                        "message": {
                            "id": req_id,
                            "type": "message",
                            "role": "assistant",
                            "model": model_id,
                            "content": [],
                            "usage": {"input_tokens": 0, "output_tokens": 0},
                        },
                    }
                ),
                event="message_start",
            )
            done_meta = None
            if tools_active or want_thinking:
                collected: list[str] = []
                for kind, payload in self.server.engine.stream(
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop=stop,
                ):
                    if kind == "delta":
                        collected.append(str(payload))
                    elif kind == "done":
                        done_meta = payload
                raw_text = done_meta["text"] if done_meta is not None else "".join(collected)
                thinking_text, visible_text = _split_thinking(str(raw_text))
                cleaned_text, calls = _parse_tool_calls(visible_text) if tools_active else (visible_text, [])
                tool_blocks = _openai_calls_to_anthropic_blocks(calls)
                next_idx = 0
                if want_thinking and thinking_text:
                    self._write_sse(
                        json.dumps({"type": "content_block_start", "index": next_idx, "content_block": {"type": "thinking", "thinking": ""}}),
                        event="content_block_start",
                    )
                    self._write_sse(
                        json.dumps(
                            {
                                "type": "content_block_delta",
                                "index": next_idx,
                                "delta": {"type": "thinking_delta", "thinking": thinking_text},
                            }
                        ),
                        event="content_block_delta",
                    )
                    self._write_sse(json.dumps({"type": "content_block_stop", "index": next_idx}), event="content_block_stop")
                    next_idx += 1
                if cleaned_text or (not tool_blocks and not (want_thinking and thinking_text)):
                    self._write_sse(
                        json.dumps({"type": "content_block_start", "index": next_idx, "content_block": {"type": "text", "text": ""}}),
                        event="content_block_start",
                    )
                    if cleaned_text:
                        self._write_sse(
                            json.dumps(
                                {
                                    "type": "content_block_delta",
                                    "index": next_idx,
                                    "delta": {"type": "text_delta", "text": cleaned_text},
                                }
                            ),
                            event="content_block_delta",
                        )
                    self._write_sse(json.dumps({"type": "content_block_stop", "index": next_idx}), event="content_block_stop")
                    next_idx += 1
                for tb in tool_blocks:
                    self._write_sse(
                        json.dumps(
                            {
                                "type": "content_block_start",
                                "index": next_idx,
                                "content_block": {"type": "tool_use", "id": tb["id"], "name": tb["name"], "input": {}},
                            }
                        ),
                        event="content_block_start",
                    )
                    self._write_sse(
                        json.dumps(
                            {
                                "type": "content_block_delta",
                                "index": next_idx,
                                "delta": {"type": "input_json_delta", "partial_json": json.dumps(tb["input"], ensure_ascii=False)},
                            }
                        ),
                        event="content_block_delta",
                    )
                    self._write_sse(json.dumps({"type": "content_block_stop", "index": next_idx}), event="content_block_stop")
                    next_idx += 1
                stop_reason = (
                    "tool_use"
                    if tool_blocks
                    else ("max_tokens" if (done_meta and done_meta["finish_reason"] == "length") else "end_turn")
                )
            else:
                self._write_sse(
                    json.dumps({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
                    event="content_block_start",
                )
                think_filter = _ToolStreamFilter(suppress_tools=False, strip_thinking=True)
                for kind, payload in self.server.engine.stream(
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop=stop,
                ):
                    if kind == "delta":
                        out_piece = think_filter.feed(str(payload))
                        if out_piece:
                            self._write_sse(
                                json.dumps(
                                    {
                                        "type": "content_block_delta",
                                        "index": 0,
                                        "delta": {"type": "text_delta", "text": out_piece},
                                    }
                                ),
                                event="content_block_delta",
                            )
                    elif kind == "done":
                        done_meta = payload
                rem = think_filter.flush()
                if rem:
                    self._write_sse(
                        json.dumps(
                            {
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": {"type": "text_delta", "text": rem},
                            }
                        ),
                        event="content_block_delta",
                    )
                self._write_sse(json.dumps({"type": "content_block_stop", "index": 0}), event="content_block_stop")
                stop_reason = "max_tokens" if (done_meta and done_meta["finish_reason"] == "length") else "end_turn"
            out_tok = int(done_meta["completion_tokens"]) if done_meta else 0
            in_tok = int(done_meta["prompt_tokens"]) if done_meta else 0
            cached_tok = int(done_meta["cached_tokens"]) if done_meta else 0
            delta_evt: dict[str, Any] = {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "cache_read_input_tokens": cached_tok,
                },
            }
            if done_meta is not None:
                delta_evt["x_fermat"] = self._fermat_ext(done_meta)
            self._write_sse(json.dumps(delta_evt), event="message_delta")
            self._write_sse(json.dumps({"type": "message_stop"}), event="message_stop")
        except (BrokenPipeError, ConnectionResetError):
            return


def create_openai_server(
    config: ServerConfig,
    *,
    model: Any = None,
    tokenizer: Any = None,
) -> FermatOpenAIServer:
    """Create (but do not block on) a bound OpenAI-compatible ``FermatOpenAIServer``."""
    engine = FermatOpenAIEngine(config, model=model, tokenizer=tokenizer)
    try:
        return FermatOpenAIServer((config.host, int(config.port)), engine, config)
    except Exception:
        engine.close()
        raise


def serve_openai(
    config: ServerConfig,
    *,
    model: Any = None,
    tokenizer: Any = None,
) -> int:
    """Start the local OpenAI/Anthropic-compatible xFermat server and block until interrupt."""
    server = create_openai_server(config, model=model, tokenizer=tokenizer)
    host, actual_port = server.server_address[:2]
    base_url = f"http://{host}:{actual_port}"
    meta = server.engine.metadata()

    print(f"xFermat Open Runtime Server v{_runtime_version()} (100% on-device · zero telemetry)")
    print(f"  Memory Budget       : {meta['memory_budget_summary']}")
    print(f"  Model               : {meta['id']} ({meta['compressed_layers']}/{meta['total_layers']} KIVI layers, preset={meta['kv_preset']})")
    print(f"  OpenAI Base URL     : {base_url}/v1   (Antigravity / Codex / Cursor / Open WebUI)")
    print(f"  Anthropic Base URL  : {base_url}      (Claude Code: ANTHROPIC_BASE_URL={base_url})")
    print(f"  Endpoints           : GET /v1/models | POST /v1/chat/completions | POST /v1/messages | GET /health")
    print(f"  10-Second Test      : curl -s {base_url}/v1/chat/completions -H 'Content-Type: application/json' -d '{{\"model\":\"{meta['id']}\",\"messages\":[{{\"role\":\"user\",\"content\":\"Say hi.\"}}]}}'")
    sys_flush = getattr(os, "fsync", None)
    del sys_flush
    import sys

    sys.stdout.flush()

    stop_requested = threading.Event()

    def _sig_handler(signum: int, frame: Any) -> None:
        stop_requested.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    old_int = signal.getsignal(signal.SIGINT)
    old_term = signal.getsignal(signal.SIGTERM)
    try:
        signal.signal(signal.SIGINT, _sig_handler)
        signal.signal(signal.SIGTERM, _sig_handler)
    except ValueError:
        pass

    try:
        server.serve_forever(poll_interval=0.25)
    finally:
        server.server_close()
        try:
            signal.signal(signal.SIGINT, old_int)
            signal.signal(signal.SIGTERM, old_term)
        except ValueError:
            pass
    return 0
