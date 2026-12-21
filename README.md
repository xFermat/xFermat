# xFermat (`v2.2.18`) — Run a 35B AI on an 8 GB Mac. Your files never leave.

**6.91 tok/s `Qwen3.5-35B` `4K` A/B (`7.19` HTTP r2, `8.37` `1.2K`) · `398.6×` `48K` zero-pickle restart (`1.36 s` @ `1.90 GB`) · `16K` `Qwen3-4B` `19.8 tok/s` (`2.45 GB`, where `mlx-lm` FP16 swap-aborts) · live 4-step coding-agent tool loops — 100% Apache-2.0.**

**xFermat Open Runtime** (`pip install "xfermat[llm]"`, `Apache-2.0`) combines compressed KIVI KV caching, exact multi-turn/prefix reuse, zero-pickle `.safetensors` doc-cache persistence, and NVMe-to-Metal `.fermat-moe` expert streaming in pure-source Python and runtime-compiled Metal kernels — with zero opaque binaries, zero `pickle`, and zero telemetry.

---

## 60-Second Quickstart (OpenAI & Anthropic Local Server)

```bash
# 1. Install the Apache-2.0 open runtime with dependencies (Apple Silicon, Python >= 3.12).
#    Do NOT use --no-deps: fermat/__init__.py eagerly imports mlx, numpy, and scipy.
pip install "xfermat[llm]"
xfermat --version

# 2. Start the OpenAI + Anthropic compatible local server (dense HF repo OR .fermat-moe bundle dir)
xfermat serve mlx-community/Qwen2.5-1.5B-Instruct-4bit --port 8421

#    Dense 4B on 8 GB Macs auto-caps prefill_chunk_size=128 (zero manual flag needed):
#    xfermat serve mlx-community/Qwen3-4B-4bit --port 8421 --kv-preset ultra_1_85b

#    Packed .fermat-moe bundle dir (auto-sizes moe_cache=896 MB for <=1400 MB pinned MoEs, 512 MB else):
#    xfermat serve ~/.fermat/models/Qwen3.5-35B-A3B-rrd-2.125bit-moe --port 8421 --kv-preset ultra_1_85b
```

Connect coding agents and local tools immediately:

- **OpenAI `/v1` clients (Antigravity, Codex CLI, Cursor, Continue, Open WebUI):**
  - Base URL: `http://127.0.0.1:8421/v1` · API Key: `local`
  ```bash
  curl -s http://127.0.0.1:8421/v1/models
  curl -s http://127.0.0.1:8421/v1/chat/completions     -H "Content-Type: application/json"     -d '{"model":"mlx-community/Qwen2.5-1.5B-Instruct-4bit","messages":[{"role":"user","content":"Say hi."}],"max_tokens":32}'
  ```
- **Anthropic `/v1/messages` clients (Claude Code, supports native Qwen XML `tool_use` + `</think>`):**
  ```bash
  ANTHROPIC_BASE_URL=http://127.0.0.1:8421 ANTHROPIC_API_KEY=local claude
  ```
  ```bash
  curl -s http://127.0.0.1:8421/v1/messages     -H "Content-Type: application/json"     -d '{"model":"mlx-community/Qwen2.5-1.5B-Instruct-4bit","max_tokens":64,"messages":[{"role":"user","content":"Say hi."}]}'
  ```

For packing and serving your own `.fermat-moe` archives using only Apache-2.0 APIs, see [`docs/PUBLIC_MODEL_ARCHIVE_GUIDE.md`](https://github.com/xFermat/xFermat/blob/main/docs/PUBLIC_MODEL_ARCHIVE_GUIDE.md).

---

## Verified Public Benchmarks (`v2.2.18`, 100% Apache-2.0 Path)

All headline MoE and dense numbers below were captured on a base **8 GB Apple M2** (`mlx 0.32.4`, `9–12 GB` host swap active, all strictly `< 2.45 GB` peak GPU) directly via `xfermat serve` — no proprietary extensions. Raw JSON logs and full protocols live in [`WHITEPAPER.md`](https://github.com/xFermat/xFermat/blob/main/WHITEPAPER.md) and [`benchmarks/`](https://github.com/xFermat/xFermat/tree/main/benchmarks).

| Workload (`8 GB` Apple M2) | Baseline | **xFermat Apache-2.0 `xfermat serve`** | Result |
| :--- | :--- | :--- | :--- |
| **`Qwen3.5-35B-A3B` `4K`** (`R-RD 2.125b`, `8.95 GiB`, auto-`896 MB`) | `v2.2.10` `2.5b` blind prefetch (`3.28 tok/s`); `512 MB` (`6.16 t/s`, `183 MB/tok`) | **`6.910 ± 2.654 tok/s`** `n=3` A/B (`7.19` HTTP r2; `8.37` @ `1.2K`), `148.53 MB/tok` SSD, `0.48–0.51` decode hit rate, **`2.275 GB`** peak | **`2.1×` faster since `v2.2.10` (`-18.8%` SSD vs `512 MB`)** |
| **`Qwen3.5-35B-A3B` `32K` & `48K` Restart** (`ultra_1_85b`, zero `.pkl`) | Cold `32K` (`317 s`); cold `48K` (`540.45 s` @ `2.410 GB`) | `32K`: **`3.30` cold / `3.98` T2 tok/s** (`4.23 s`, `1.869 GB`); `48K` restart: **`1.356 s`** (`210.4 MB` `.safetensors`, `0` `.pkl`, **`1.902 GB`**) | **`398.58×` faster `48K` restart** |
| **Live 4-Step Coding-Agent Loop** (`Qwen3.5-35B` subprocess) | — | OpenAI SSE `list_files → read_file → edit_file → stop` (`6.54/6.36/5.19/5.08 t/s`, **`≤ 2.247 GB`**, `0` XML leaks, `SIGTERM rc=0`) | **Verified real CLI + Anthropic 6-event SSE** |
| **`Qwen4-35B-A3B` `4K / 8K / 16K`** (`R-RD 2.125b`, `9.10 GB`, `512 MB`) | Chunked-512 `4K`: `21.15 tok/s` (`194.06 s` TTFT) | `4K` **`145.64 t/s`** (`6.08 t/s` dec, `2.31 GB`); `8K` **`6.11/6.30 t/s`** (`2.235 GB`); `16K` **`3.83/6.06 t/s`** (`2.409 GB`, `0` wasted HC) | **`6.89×` `4K` prefill · `0` wasted HC** |
| **`Qwen3-4B-4bit` `8K & 16K`** (`ultra_1_85b`, auto-`chunk=128`) | `mlx-lm` FP16 `8K`: `3.62 GB`, `1,152 MB` KV; `16K`: **swap-abort** (`28.8 s`, `+3.89 GB` swap) | `8K` **`20.56 tok/s`** (`139.8 MB` KV, `2.335 GB`, `852 ms` T2); `16K` **`19.79 tok/s`** (`276.2 MB` KV, **`2.445 GB`**, **`736 ms`** T2, HIT) | **`8.03×` leaner `8K` KV · survives `16K`** |
| **Dense `xfermat serve` (`v2.2.0`, `n=3`)** | Cold prefill (`1.5B 4K` `21.17 s`; `0.5B 2K` `2.63 s`) | `1.5B 4K` Turn-2 **`438.1 ms`** (`1.13 GB` GPU, `/v1/messages` `425.0 ms`); `0.5B 2K` **`151.2 ms`** (`0.44 GB`) | **`48.32×` / `17.41×` prefix reuse** |
| **Radix Prefix Tree & `doc_cache` (`16K–32K`)** | Cold FP16 (`LFM2.5 32K` `83.96 s`; `1.5B 32K` `188.82 s`) | `LFM2.5 32K` **`1.68 s`** (`50.03×`); `1.5B 32K` **`4.13 s`** (`45.72×`, `19.44×` KV); `doc_cache` **`4.5–56.8 ms`** | **`21.6×–50.0×` branch switches** |

*(OpenAI `role: "developer"` + `tool_calls` + `response_format: json_object` + `stream_options.include_usage` and Anthropic `/v1/messages` 6-event SSE `tool_use → tool_result` verified live via real `xfermat serve` subprocess.)*

---

## Honest Caveats & Boundaries

| Topic | Exact Status & Guidance |
| :--- | :--- |
| **`Qwen3.5-35B-A3B` decode & NVMe ceiling** | Reaches **`6.91 tok/s`** (`4K` A/B, **`8.37 tok/s`** at `1.2K`, **`3.30–3.98 tok/s`** at `32K`) on `8 GB` M2, bounded by `~148.5 MB/tok` SSD reads at `~2.7 GB/s`. `1024 MB` cache approaches `2.40 GB` and `1152 MB` hits `2.518 GB`, so auto-expansion caps cleanly at `896 MB`. |
| **`Qwen4` `compressed_layers` reporting** | Honestly reports **`0`** on `Qwen4`'s native `CacheList` (main + sparse indexer KV caches), whereas `Qwen3.5` reports **`10`** KIVI `balanced_3_16b` layers. |
| **`16 GB+` Apple Silicon Macs** | All MoE numbers above were captured on an **`8 GB` M2** under `~9–12 GB` host swap. `16 GB+` unified-memory Macs keep more experts resident without swap and will run natively faster — we do **not** publish unmeasured `16 GB+` `tok/s` claims here until benchmarked directly. |
| **Dense `4B` models on `8 GB` Macs** | Automatically caps `prefill_chunk_size=128` on `<= 6 GB` working-set Macs since `v2.2.3` (`Qwen3-4B 16K` peaks at `2.445 GB` with `ultra_1_85b`). |
| **Installation (`--no-deps`)** | `fermat/__init__.py` eagerly imports `mlx`, `numpy`, and `scipy`; always install with `pip install "xfermat[llm]"` (not `--no-deps`). |
| **When plain `mlx-lm` / `ollama` is enough** | If a 1.5B–3B model with short prompts already fits comfortably in RAM, stock runtimes work well. xFermat helps when you stream 35B MoEs on `8 GB`, run long `16K–48K` KIVI contexts, or loop on shared coding-agent prefixes. |

---

## Python Adapter (`mlx-lm`) & Local Self-Tests

Drop compressed KIVI KV into any existing `mlx-lm` script in two lines:

```python
from mlx_lm import load, generate
from fermat.mlx_plugin import attach_fermat_kv

model, tokenizer = load("mlx-community/Qwen3-4B-4bit")
prompt_cache, report = attach_fermat_kv(model, preset="balanced_3_16b")
print(generate(model, tokenizer, prompt="Summarize the key obligations.", prompt_cache=prompt_cache))
```

Quick offline checks:

```bash
xfermat info && xfermat bench --json
xfermat moe-bench --bits 2.5 --cache-mb 128 --json
pytest -q
```

---

## Runtime Modules (`src/fermat/`)

- **MoE & Model Streaming:** [`moe_stream.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/moe_stream.py) (`.fermat-moe` NVMe-to-Metal `pread`/`F_NOCACHE` streaming, layer-major prefill & hot-expert cache) · [`persistence.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/persistence.py) (sub-second `.safetensors` loading) · [`model.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/model.py) (`FermatModel`)
- **KV Cache & Prefix Serving:** [`openai_server.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/openai_server.py) (`xfermat serve` OpenAI/Anthropic local server) · [`kv_quant.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/kv_quant.py) (`FermatKIVICache`, `SharedPrefixKVCache`, `RHT-LM`, `KVTuner`, Split-H `GQA-8`) · [`mlx_plugin.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/mlx_plugin.py) (`attach_fermat_kv`, `RadixPrefixKVTree`, `ChainedPrefixKVCache`, `ContinuousBatchEngine`) · [`doc_cache.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/doc_cache.py) (`DocumentKVStore` `.safetensors` KV snapshots)
- **Metal Kernels & Autotuning:** [`engine.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/engine.py) (`FermatEngine` persistent autotuner) · [`io_algebra.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/io_algebra.py) (`flash_tiled_attention` / Split-KV `FlashDecode`) · [`structured.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/structured.py) (register-unpacking GEMV, zero-barrier FWHT, `fused_swiglu_rht`)
- **Experimental Algebra Labs (`fermat.labs`):** [`labs.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/labs.py) · [`bilinear.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/bilinear.py) · [`rns_ozaki.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/rns_ozaki.py) · [`ternary.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/ternary.py) · [`ssd_mamba.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/ssd_mamba.py)

---

## Licensing & Commercial Offerings ([`LICENSE`](https://github.com/xFermat/xFermat/blob/main/LICENSE) · [`NOTICE`](https://github.com/xFermat/xFermat/blob/main/NOTICE) · [`SECURITY.md`](https://github.com/xFermat/xFermat/blob/main/SECURITY.md))

- **xFermat Open Inference Runtime (`pip install "xfermat[llm]"`):** Licensed under the **Apache License 2.0** (`€0`, free for personal, academic, and internal corporate evaluation and use). Automated GitHub Releases & PyPI publishing workflows live in [`.github/workflows/`](https://github.com/xFermat/xFermat/tree/main/.github/workflows).
- **Commercial Products ([`aopas software development`](https://xfermat.com/pricing)):** **`xFermat Studio Pro`** (native macOS desktop app — `€19/mo` or `€149/yr` per Mac, excl. VAT), the proprietary offline compression & distillation toolchain (`surgery`, `codebook`, `distill`, `speculative`), and **Private Document Appliance** deployments (`€4,900/yr` single office · `From €750/mo` multi-site fleet, excl. VAT) are proprietary commercial software not included in this repository.
