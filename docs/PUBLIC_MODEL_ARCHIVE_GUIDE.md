# Public Model & `.fermat-moe` Archive Guide (`xfermat` Apache-2.0 Runtime)

> **License boundary:** Every command and API in this guide belongs to the **Apache-2.0 Open Inference Runtime** (`pip install "xfermat[llm]"`, Python `>= 3.12`). Offline calibration/distillation surgery (`surgery`, `codebook`, `distill`, `speculative`) and the native macOS desktop app (`xFermat Studio Pro`) are separate commercial products and are **not** required here.

---

## 1. Install & Quick Sanity Check

`fermat/__init__.py` imports `mlx`, `numpy`, and `scipy`, so always install with dependencies (not `--no-deps`):

```bash
pip install "xfermat[llm]"
xfermat info
```

*(Note: `xfermat --version` / `-V` is available starting after `v2.2.1`; on `v2.2.1` run `python -c "import fermat; print(fermat.__version__)"`.)*

---

## 2. Serving Dense Models (`0.5B`–`4B` on `8 GB` Macs)

Pass any Hugging Face MLX repo ID or local model directory with `config.json`:

```bash
# Default balanced 3.16-bit KIVI KV cache on localhost:8421
xfermat serve mlx-community/Qwen2.5-1.5B-Instruct-4bit --port 8421

# 4B dense model on a memory-contended 8 GB Mac: lower --prefill-chunk-size to 128
xfermat serve mlx-community/Qwen3-4B-4bit --port 8421 --prefill-chunk-size 128
```

Connect clients immediately:
- **OpenAI-compatible clients (Codex CLI, Cursor, Open WebUI, Antigravity local mode):** `http://127.0.0.1:8421/v1`
- **Anthropic-compatible clients (Claude Code):** `ANTHROPIC_BASE_URL=http://127.0.0.1:8421 ANTHROPIC_API_KEY=local claude`
- **Optional disk-backed KV snapshots:** add `--doc-cache` (defaults to `~/.fermat/doc_kv_cache`, or override with `--doc-cache-dir <dir>`).
- **Optional localhost API key:** add `--api-key <secret>` (accepted via `Authorization: Bearer ...` or `X-API-Key`).

### Choosing `--kv-preset` & `--prefill-chunk-size`
- `balanced_3_16b` *(default)*: general long-context serving with low quality drift.
- `ultra_1_85b` / `ultra_1_81b`: tighter KV footprint for `16K–32K` contexts on `8 GB` Macs.
- `high_3_48b`: highest-precision compressed KIVI preset.
- `none`: disables KIVI compression and keeps standard FP16 KV cache.
- On `8 GB` Macs running `4B` dense models, `chunk=512` can push peak Metal GPU above `2.5 GB` (`v2.2.0` measured `2.5988 GiB` on `Qwen3-4B-4bit` under host swap); use `--prefill-chunk-size 128`.

---

## 3. Benchmarking MoE Streaming with Zero Downloads (`xfermat moe-bench`)

Before packing a multi-GB checkpoint, verify `.fermat-moe` expert streaming on an offline synthetic MoE transformer:

```bash
xfermat moe-bench --bits 2.5 --cache-mb 128 --context-len 512 --steps 24 --json
```

To benchmark a local Hugging Face / safetensors MoE directory instead of the synthetic model:

```bash
xfermat moe-bench --model /path/to/local-moe-model --bits 2.5 --cache-mb 512 --json
```

---

## 4. Packing a `.fermat-moe` Archive (Apache-2.0 Python API)

Use `convert_safetensors_moe_to_fermat_moe` (from `fermat.moe_stream`) to stream routed experts shard-by-shard from a local Hugging Face snapshot containing `.safetensors` + `config.json` into a single `.fermat-moe` binary archive:

```python
from pathlib import Path
from fermat.moe_stream import convert_safetensors_moe_to_fermat_moe

src_dir = Path("/path/to/hf-moe-snapshot")  # must contain config.json + *.safetensors
bundle_dir = Path.home() / ".fermat" / "models" / "my-moe-2.5bit"
bundle_dir.mkdir(parents=True, exist_ok=True)

summary = convert_safetensors_moe_to_fermat_moe(
    model_dir=src_dir,
    out_path=bundle_dir / "experts.fermat-moe",
    bits=2.5,           # 2.5, 3.0, or 4.0 (uniform Hadamard packing)
    group_size=256,
    pack_workers=4,
)
print(summary)
```

*(You can also pack and immediately attach in one call with `convert_and_attach_moe_streaming(model_or_dir, archive_path=..., bits=2.5, max_expert_cache_mb=512.0, prefetch_ahead=False)` and run `generate_moe_streaming(...)`.)*

---

## 5. Serving a `.fermat-moe` Bundle (`xfermat serve`)

`xfermat serve` supports **two** layouts:

### Layout A — Bundle directory with `moe_streaming_config.json` *(recommended)*

```text
~/.fermat/models/my-moe-2.5bit/
├── experts.fermat-moe
└── moe_streaming_config.json
```

```json
{
  "archive_file": "experts.fermat-moe",
  "source_model_dir": "/absolute/path/to/hf-moe-snapshot",
  "bits": 2.5,
  "group_size": 256,
  "name": "My MoE 2.5-bit"
}
```

Serve directly by pointing at the bundle directory (`xfermat serve` resolves `experts.fermat-moe` and `source_model_dir` automatically):

```bash
xfermat serve ~/.fermat/models/my-moe-2.5bit --port 8421 --moe-cache-mb 512
```

### Layout B — Base model directory + explicit `--moe-archive`

```bash
xfermat serve /absolute/path/to/hf-moe-snapshot \
  --moe-archive ~/.fermat/models/my-moe-2.5bit/experts.fermat-moe \
  --moe-cache-mb 512 \
  --port 8421
```

*(Do **not** pass the `.fermat-moe` file itself as the positional `<model>` argument — pass its bundle directory or the base model directory with `--moe-archive`.)*

---

## 6. Performance Notes & Honest Caveats

- **`8 GB` Apple M2 vs `16 GB+` Macs:** In `benchmarks/v221_public_moe_serve_results.json` (`8 GB` M2, `512 MB` hot cache, `~9–11 GB` host swap), `Qwen4-35B-A3B-rrd-2.125bit-moe` (`9.10 GB`) reached `145.64 ± 14.12 tok/s` 4K layer-major prefill (`6.89×` vs chunked-512) and `5.52–6.09 tok/s` decode (`2.4133 GB` max peak GPU at `8K`). `Qwen3.5-35B-A3B-2.5bit-moe` (`10.59 GB`, no `hot_experts_by_layer` prewarm metadata) decoded at `2.57 tok/s`. Macs with `16 GB+` unified memory keep more experts resident and avoid swap pressure, though separate `16 GB+` benchmark runs are not yet published.
- **Note on asymmetric R-RD packing:** Asymmetric hot/cold `R-RD` bundles (`2.125-bit`, `hot_experts_by_layer` metadata) rely on offline router statistics generated outside the open runtime; `convert_safetensors_moe_to_fermat_moe` exposes `hot_experts_by_layer`, `hot_bits`, and `cold_bits` if you supply your own calibration mapping, or defaults cleanly to uniform `2.5` / `3.0` / `4.0`-bit packing.
- **Common pre-flight errors (`exit 2`):** Starting with the next release after `v2.2.1`, `xfermat serve` validates missing local paths, raw `.fermat-moe` files passed as `<model>`, malformed `moe_streaming_config.json`, missing `source_model_dir/config.json`, invalid `--port` / `--prefill-chunk-size` / `--max-tokens` / `--moe-cache-mb`, and file paths passed to `--doc-cache-dir` before loading weights.
