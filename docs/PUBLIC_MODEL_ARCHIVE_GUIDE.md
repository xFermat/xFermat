# Public Model & `.fermat-moe` Archive Guide (`xfermat` Apache-2.0 Runtime)

> **License boundary:** Every command and API in this guide belongs to the **Apache-2.0 Open Inference Runtime** (`pip install "xfermat[llm]"`, Python `>= 3.12`, live on PyPI at `2.3.1`). Offline calibration/distillation surgery (`surgery`, `codebook`, `distill`, `speculative`) and the native macOS desktop app (`xFermat Studio Pro`) are separate commercial products and are **not** required here.

---

## 1. Install & Quick Sanity Check

`fermat/__init__.py` imports `mlx`, `numpy`, and `scipy`, so always install with dependencies (not `--no-deps`):

```bash
pip install "xfermat[llm]"
xfermat --version   # prints: xfermat 2.3.1
xfermat info
```

---

## 2. Fastest 35B MoE Start: Self-Contained Hugging Face Bundle

The easiest way to reproduce `Qwen3.5-35B-A3B` on an `8 GB` Apple Silicon Mac is our standalone **Apache-2.0** Hugging Face bundle — **no separate 17–20 GB source snapshot required**:

```bash
xfermat serve xFermat/Qwen3.5-35B-A3B-rrd-2.375bit-moe --port 8421 --kv-preset ultra_1_85b
```

- **Disk footprint:** `11.0 GB` (`8.95 GiB` `experts.fermat-moe` + `1.28 GiB` non-expert `model.safetensors` + tokenizer/config, `"source_model_dir": "."`)
- **Effective bit-width:** **`2.375 bpw effective`** (`hot32@3b + cold224@2b`, `group_size=128`, R-RD Fiedler layout; previously called `2.125b` nominal cold-base)
- **Memory & swap disclosure (`8 GB` M2):** Default **`512 MB`** expert cache keeps Metal GPU peak at **`1.876 GB`** (`7.48 ± 0.81 tok/s` `n=10`, beating `896 MB` in `9/10` pairs — `896 MB` dropped to `6.57 tok/s` under swap pressure). Host macOS swap grew (`5.3–9.1 GB` active) during `35B` runs on an `8 GB` Mac.
- **Quality tradeoff vs 4-bit (Colab `L4`):** `KL = 0.152`, WikiText-2 PPL `9.65 → 11.50` (`+19%`).
- **Actual SSD read throughput:** `142.2 MB/tok × 7.48 tok/s ≈ 1.12 GB/s` (bounded by random-read latency, `~50%` hit rate, and Python dispatch — not raw sequential NVMe bandwidth).

---

## 3. Serving Dense Models (`0.5B`–`4B` on `8 GB` Macs)

Pass any Hugging Face MLX repo ID or local model directory with `config.json`:

```bash
# Default balanced 3.16-bit KIVI KV cache on localhost:8421
xfermat serve mlx-community/Qwen2.5-1.5B-Instruct-4bit --port 8421

# 4B dense model on an 8 GB Mac (auto-caps prefill_chunk_size=128 since v2.2.3)
xfermat serve mlx-community/Qwen3-4B-4bit --port 8421 --kv-preset ultra_1_85b
```

Connect clients immediately:
- **OpenAI-compatible clients (Codex CLI, Cursor, Open WebUI, Antigravity local mode):** `http://127.0.0.1:8421/v1` (API key `local`)
- **Anthropic-compatible clients (Claude Code):** `ANTHROPIC_BASE_URL=http://127.0.0.1:8421 ANTHROPIC_API_KEY=local claude`
- **Thinking-tag behavior:** `<think>...</think>` and prompt-prefilled orphan `...</think>` tags are stripped cleanly from visible `text` by default. OpenAI non-streaming responses expose thoughts under `reasoning_content`; Anthropic `/v1/messages` emits `{"type": "thinking"}` blocks only when `thinking.type="enabled"` is sent.
- **Optional zero-pickle disk KV snapshots:** add `--doc-cache` (defaults to `~/.fermat/doc_kv_cache`, or override with `--doc-cache-dir <dir>`).
- **Optional localhost API key:** add `--api-key <secret>` (accepted via `Authorization: Bearer ...` or `X-API-Key`).

### Choosing `--kv-preset`
- `balanced_3_16b` *(default)*: general long-context serving with low quality drift.
- `ultra_1_85b` / `ultra_1_81b`: tighter KV footprint for `16K–48K` contexts on `8 GB` Macs.
- `high_3_48b`: highest-precision compressed KIVI preset.
- `none`: disables KIVI compression and keeps standard FP16 KV cache.

---

## 4. Benchmarking MoE Streaming Offline (`xfermat moe-bench`)

```bash
# Synthetic offline MoE (zero downloads)
xfermat moe-bench --bits 2.5 --cache-mb 128 --context-len 512 --steps 24 --json

# Local Hugging Face / safetensors MoE directory
xfermat moe-bench --model /path/to/local-moe-model --bits 2.5 --cache-mb 512 --json
```

---

## 5. Packing Your Own `.fermat-moe` Archive (Apache-2.0 Python API)

Use `convert_safetensors_moe_to_fermat_moe` (from `fermat.moe_stream`) to stream routed experts shard-by-shard from a local Hugging Face snapshot containing `.safetensors` + `config.json`:

```python
from pathlib import Path
from fermat.moe_stream import convert_safetensors_moe_to_fermat_moe

src_dir = Path("/path/to/hf-moe-snapshot")  # must contain config.json + *.safetensors
bundle_dir = Path.home() / ".fermat" / "models" / "my-moe-2.5bit"
bundle_dir.mkdir(parents=True, exist_ok=True)

summary = convert_safetensors_moe_to_fermat_moe(
    model_dir=src_dir,
    out_path=bundle_dir / "experts.fermat-moe",
    bits=2.5,           # uniform 2.5, 3.0, or 4.0-bit Hadamard packing
    group_size=256,
    pack_workers=4,
)
print(summary)
```

---

## 6. Supported `.fermat-moe` Bundle Layouts

### Layout A — Self-Contained Bundle *(recommended, used on Hugging Face)*

```text
my-moe-standalone/
├── config.json
├── model.safetensors          # non-expert pinned weights only (~1.3 GB)
├── experts.fermat-moe         # streamed routed experts
├── moe_streaming_config.json  # "source_model_dir": "."
└── tokenizer*.json / vocab.json / chat_template.jinja
```

### Layout B — Sidecar Bundle (references an external HF snapshot)

```json
{
  "archive_file": "experts.fermat-moe",
  "source_model_dir": "/absolute/path/to/hf-moe-snapshot",
  "bits": 2.5,
  "group_size": 256,
  "name": "My MoE 2.5-bit"
}
```

Serve either layout directly with `xfermat serve <bundle_dir_or_hf_repo_id> --port 8421` — or pass `--moe-archive <file>` alongside a base model directory.

---

## 7. Honest Caveats & Boundaries

- **Uniform vs asymmetric R-RD packing:** `convert_safetensors_moe_to_fermat_moe` defaults to uniform `2.5` / `3.0` / `4.0`-bit packing (or accepts custom `hot_experts_by_layer`, `hot_bits`, `cold_bits` calibration). For the tuned `2.375 bpw effective` `Qwen3.5-35B-A3B` layout without running calibration yourself, use the standalone Hugging Face bundle in §2.
- **Single-worker serialization:** `xfermat serve` processes inference on one GPU worker thread (suited for a single developer, not multi-user LAN serving).
- **16 GB+ Macs:** All published MoE numbers were measured on an `8 GB` Apple M2 under active macOS swap. Separate `16 GB+` benchmarks are not yet published.
- **Cold prompt prefill on long coding-agent contexts:** Real `15–25K` agent system prompts take minutes cold; pass `--doc-cache` to persist warm `.safetensors` prefixes across restarts.
- **Pre-flight validation (`exit 2`):** `xfermat serve` validates missing paths, raw `.fermat-moe` files passed as `<model>`, malformed `moe_streaming_config.json`, missing `source_model_dir/config.json` (when not self-contained), invalid numeric flags, and file paths passed to `--doc-cache-dir` before loading weights.
