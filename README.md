# xFermat (`v2.2.11`) — Run a 35B AI on an 8 GB Mac. Your files never leave.

**5.5–6.1 tok/s public `xfermat serve` decode · 145.6 tok/s `4K` prefill (`6.89×` faster) · 3.59 s Turn-2 reuse · 2.20 GB peak GPU (`2.41 GB` at `8K`) · live Anthropic XML `tool_use` — 100% Apache-2.0 reproducible.**

**xFermat Open Runtime** (`pip install "xfermat[llm]"`, `Apache-2.0`) combines compressed KIVI KV caching, exact multi-turn/prefix reuse, and NVMe-to-Metal `.fermat-moe` expert streaming in pure-source Python and runtime-compiled Metal kernels — with zero opaque binaries, zero `pickle`, and zero telemetry.

---

## 60-Second Quickstart (OpenAI & Anthropic Local Server)

```bash
# 1. Install the Apache-2.0 open runtime with dependencies (Apple Silicon, Python >= 3.12).
#    Do NOT use --no-deps: fermat/__init__.py eagerly imports mlx, numpy, and scipy.
pip install "xfermat[llm]"
xfermat --version

# 2. Start the OpenAI + Anthropic compatible local server (dense HF repo OR .fermat-moe bundle dir)
xfermat serve mlx-community/Qwen2.5-1.5B-Instruct-4bit --port 8421

#    Tip for 4B dense models on memory-contended 8 GB Macs: lower chunk size to 128
#    xfermat serve mlx-community/Qwen3-4B-4bit --port 8421 --prefill-chunk-size 128

#    Or serve a packed .fermat-moe bundle directory (auto-resolves moe_streaming_config.json)
#    xfermat serve ~/.fermat/models/Qwen4-35B-A3B-rrd-2.125bit-moe --port 8421 --moe-cache-mb 512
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

## Verified Public Benchmarks (`v2.2.11`, 100% Apache-2.0 Path)

All headline MoE numbers below were captured on a base **8 GB Apple M2** (`mlx 0.32.4`, `512 MB` hot expert cache, `9.2–11.3 GB` host swap active, `max_peak_gpu_gb = 2.4133 GB < 2.50 GB`) directly via `xfermat serve` — no proprietary extensions. Raw JSON logs and full protocols live in [`WHITEPAPER.md`](https://github.com/xFermat/xFermat/blob/main/WHITEPAPER.md) and [`benchmarks/`](https://github.com/xFermat/xFermat/tree/main/benchmarks).

| Workload (`8 GB` Apple M2) | Baseline | **xFermat Apache-2.0 `xfermat serve`** | Result |
| :--- | :--- | :--- | :--- |
| **`Qwen4-35B-A3B` `4K` cold** (`2.125-bit`, `9.10 GB`, `n=3`) | Chunked-512: `21.15 tok/s` (`194.06 s` TTFT, `4.91 tok/s` dec) | **`145.64 ± 14.12 tok/s`** prefill (**`28.17 ± 3.01 s`** TTFT), **`5.52 ± 1.07 tok/s`** decode, `167.80 MB` KV, **`2.200 GB`** GPU | **`6.89×` faster `4K` prefill** |
| **`Qwen4-35B-A3B` `4K` Turn-2 reuse** (`n=3`, `4,106` cached) | Cold `4K` (`28.17 s`) / chunked-512 (`194.06 s`) | **`3.59 ± 0.17 s`** TTFT, **`6.09 ± 0.26 tok/s`** decode, **`2.218 GB`** GPU | **`7.85×` vs cold** (`54×` vs baseline) |
| **`Qwen4-35B-A3B` `8K` cold / Turn-2** (`n=2`, `8,047` tok) | — | Cold **`123.24 tok/s`** (`66.27 s`, `4.41 tok/s`, **`2.4133 GB`** GPU); Turn-2 **`4.10 s`** (`5.31 tok/s`) | **Fits `8K` 35B MoE `< 2.42 GB`** |
| **`Qwen3.5-35B-A3B` `4K` cold / Turn-2** (`2.5-bit`, `10.59 GB`, `n=2`) | — | Cold **`95.35 tok/s`** (`45.71 s`, **`2.57 tok/s`** decode, **`79.31 MB`** KIVI KV, `1.986 GB`); Turn-2 **`1.55 s`** | **`10` KIVI layers · `tool_use` HTTP `200`** |
| **Dense `xfermat serve` (`v2.2.0`, `n=3`)** | Cold prefill (`1.5B 4K` `21.17 s`; `0.5B 2K` `2.63 s`) | `1.5B 4K` Turn-2 **`438.1 ms`** (`1.13 GB` GPU, `/v1/messages` `425.0 ms`); `0.5B 2K` **`151.2 ms`** (`0.44 GB`) | **`48.32×` / `17.41×` prefix reuse** |
| **`OLMoE-1B-7B` Streaming (`v2.0`, `640 MB` cache)** | Sync lookahead: `4.651 tok/s` | **`7.877 ± 1.309 tok/s`** (`0.930 GiB` GPU, `44.7%` hit rate) | **`+69.4%` decode under `0.95 GiB`** |
| **Radix Prefix Tree & `doc_cache` (`16K–32K`)** | Cold FP16 (`LFM2.5 32K` `83.96 s`; `1.5B 32K` `188.82 s`) | `LFM2.5 32K` **`1.68 s`** (`50.03×`); `1.5B 32K` **`4.13 s`** (`45.72×`, `19.44×` KV); `doc_cache` **`4.5–56.8 ms`** | **`21.6×–50.0×` branch switches** |

*(Anthropic `/v1/messages` `tool_use` verified live HTTP `200`, `stop_reason: "tool_use"` on both `Qwen4-35B-A3B` JSON+SSE and `Qwen3.5-35B-A3B` JSON.)*

---

## Honest Caveats & Boundaries

| Topic | Exact Status & Guidance |
| :--- | :--- |
| **`Qwen3.5-35B-A3B` public decode speed** | **`2.57 tok/s`** on `8 GB` M2 (vs `5.52–6.09 tok/s` on `Qwen4-35B-A3B`) because its `2.5-bit` archive is larger (`10.59 GB` vs `9.10 GB`) and lacks `hot_experts_by_layer` prewarm metadata. |
| **`Qwen4` `compressed_layers` reporting** | Honestly reports **`0`** on `Qwen4`'s native `CacheList` (main + sparse indexer KV caches), whereas `Qwen3.5` reports **`10`** KIVI `balanced_3_16b` layers. |
| **`16 GB+` Apple Silicon Macs** | All MoE numbers above were captured on an **`8 GB` M2** under `~9–11 GB` host swap, so decode is bound by NVMe cold-expert bandwidth. `16 GB+` unified-memory Macs keep more experts resident without swap and will run natively faster — we do **not** publish unmeasured `16 GB+` `tok/s` claims here until benchmarked directly. |
| **Dense `4B` models on contended `8 GB` Macs** | `Qwen3-4B-4bit` with `prefill_chunk_size=512` peaked at `2.5988 GiB` under swap (`v2.2.0`); pass **`--prefill-chunk-size 128`**. |
| **Installation (`--no-deps`)** | `fermat/__init__.py` eagerly imports `mlx`, `numpy`, and `scipy`; always install with `pip install "xfermat[llm]"` (not `--no-deps`). |
| **When plain `mlx-lm` / `ollama` is enough** | If a 1.5B–3B model with short prompts already fits comfortably in RAM, stock runtimes work well. xFermat helps when you stream 35B MoEs on `8 GB`, run long `16K–32K` KIVI contexts, or loop on shared coding-agent prefixes. |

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
