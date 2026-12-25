# xFermat (`v2.3.2`) — Run a 35B AI on an 8 GB Mac. Your files never leave.

**Standalone Hugging Face bundle (`11.0 GB` disk, `2.375 bpw effective`) · `8.55 ± 0.44 tok/s` `Qwen3.5-35B` `4K` (`n=10`, `10/10` wins @ `1.88 GB` Metal GPU; `v2.3.2` `k=8` cuts SSD `−16.1%` & lifts `800 MB` `+5.3%`; macOS swap active on 8 GB Macs) · `1.62×–1.68×` faster cold agent-turn prefill (`L2` active-slot `gather_qmm`) · `−23.6%` `32K` KIVI SSD reads · `16K` warm restart `1.19 s` + `3.1K` tool suffix `137.0 tok/s` · `Qwen3-4B 16K` `20.5 tok/s` (`2.39 GB`, `45 ms` T2) — 100% Apache-2.0.**

**xFermat Open Runtime** (`pip install "xfermat[llm]"`, `Apache-2.0`) combines compressed KIVI KV caching, exact multi-turn/prefix reuse, zero-pickle `.safetensors` doc-cache persistence, and NVMe-to-Metal `.fermat-moe` expert streaming in pure-source Python and runtime-compiled Metal kernels — with zero opaque binaries, zero `pickle`, and zero telemetry.

---

## 60-Second Quickstart (OpenAI & Anthropic Local Server)

```bash
# 1. Install the Apache-2.0 open runtime from PyPI (Apple Silicon, Python >= 3.12).
#    Do NOT use --no-deps: fermat/__init__.py eagerly imports mlx, numpy, and scipy.
pip install "xfermat[llm]"
xfermat --version

# 2. Option A — Dense model (fastest first test, ~1 GB download):
xfermat serve mlx-community/Qwen2.5-1.5B-Instruct-4bit --port 8421

#    Dense 4B on 8 GB Macs auto-caps prefill_chunk_size=128 (zero manual flag needed):
#    xfermat serve mlx-community/Qwen3-4B-4bit --port 8421 --kv-preset ultra_1_85b

# 3. Option B — Standalone 35B MoE bundle (~10.9 GB download, NO 17 GB source snapshot needed):
#    xfermat serve xFermat/Qwen3.5-35B-A3B-rrd-2.375bit-moe --port 8421 --kv-preset ultra_1_85b
```

Connect coding agents and local tools immediately:

- **OpenAI `/v1` clients (Antigravity, Codex CLI, Cursor, Continue, Open WebUI):**
  - Base URL: `http://127.0.0.1:8421/v1` · API Key: `local`
  ```bash
  curl -s http://127.0.0.1:8421/v1/models
  curl -s http://127.0.0.1:8421/v1/chat/completions     -H "Content-Type: application/json"     -d '{"model":"mlx-community/Qwen2.5-1.5B-Instruct-4bit","messages":[{"role":"user","content":"Say hi."}],"max_tokens":32}'
  ```
- **Anthropic `/v1/messages` clients (Claude Code, supports native Qwen XML `tool_use` + thinking stripping):**
  ```bash
  ANTHROPIC_BASE_URL=http://127.0.0.1:8421 ANTHROPIC_API_KEY=local claude
  ```
  ```bash
  curl -s http://127.0.0.1:8421/v1/messages     -H "Content-Type: application/json"     -d '{"model":"mlx-community/Qwen2.5-1.5B-Instruct-4bit","max_tokens":64,"messages":[{"role":"user","content":"Say hi."}]}'
  ```

For the self-contained Hugging Face bundle layout and packing custom `.fermat-moe` archives, see [`docs/PUBLIC_MODEL_ARCHIVE_GUIDE.md`](https://github.com/xFermat/xFermat/blob/main/docs/PUBLIC_MODEL_ARCHIVE_GUIDE.md).

---

## Verified Public Benchmarks (`v2.3.2`, 100% Apache-2.0 Path)

All headline MoE and dense numbers below were captured on a base **8 GB Apple M2** (`mlx 0.32.4`, `9–12 GB` macOS swap active, all strictly `< 2.45 GB` Metal GPU peak) directly via `xfermat serve` — no proprietary extensions. Raw JSON logs and full protocols live in [`WHITEPAPER.md`](https://github.com/xFermat/xFermat/blob/main/WHITEPAPER.md) and [`benchmarks/`](https://github.com/xFermat/xFermat/tree/main/benchmarks).

| Workload (`8 GB` Apple M2) | Baseline | **xFermat Apache-2.0 `xfermat serve`** | Result |
| :--- | :--- | :--- | :--- |
| **`Qwen3.5-35B-A3B` `4K`** (`R-RD 2.375 bpw eff`, `11.0 GB` standalone, **`512 MB` default**) | `v2.3.0` no-lookahead (`7.79 ± 0.54 t/s`, `1.19 GB/s`); `v2.2.10` `2.5b` (`3.28 t/s`) | **`8.55 ± 0.44 tok/s`** `n=10` AB/BA (**`10/10` wins**), `231.0 MB/tok` SSD (**`2.07 GB/s`**), **`1.884 GB`** Metal GPU peak (`identical=True`) | **`+9.7%` decode (`2.61×` since `v2.2.10`)** |
| **Cold Agent-Turn Prefill (`341–1,024` tok)** (`F_NOCACHE` + sorted `gather_qmm`) | `341` tok: `7.71 s` (`44.2 t/s`); `1,024` tok: `10.16 s` (`100.8 t/s`) | `341` tok: **`5.50 s` (`62.0 t/s`, `1.784 GB`)**; `1,024` tok: **`6.06 s` (`169.0 t/s`, `2.053 GB`)** (`KL 0.0010–0.0029`, greedy-exact `341`) | **`1.40×` (`−28.7%`) / `1.68×` (`−40.4%`)** |
| **`16K` Warm Agent Prefix + `3.1K` Tool Suffix** (`--doc-cache`, `0` `.pkl`) | Cold `11,277` tok (`65.9 s` @ `2.152 GB`) | Restart reopen **`1.185 s`** (`55.6×`, `97.5 MB` `.safetensors`, `2.034 GB`); `3,125`-tok tool suffix **`22.8 s` (`137.0 t/s` layer-major, `1.989 GB`)** | **`55.6×` restart · `137 t/s` tool suffix** |
| **Live 4-Step Coding-Agent Loop** (`Qwen3.5-35B` subprocess, `512 MB`) | — | OpenAI SSE `list_files → read_file → edit_file → stop` (**`7.11/7.04/6.01/7.35 t/s`**, **`≤ 2.013 GB`**, `0` XML / `</think>` leaks, `SIGTERM rc=0`) | **`all_agent_checks_ok=true` + Anthropic `end_turn`** |
| **`Qwen4-35B-A3B` `4K / 8K / 16K`** (`R-RD 2.125b`, `9.10 GB`, `512 MB`) | Chunked-512 `4K`: `21.15 tok/s` (`194.06 s` TTFT) | `4K` **`145.64 t/s`** (`6.08 t/s` dec, `2.31 GB`); `8K` **`6.11/6.30 t/s`** (`2.235 GB`); `16K` **`3.83/6.06 t/s`** (`2.409 GB`, `0` wasted HC) | **`6.89×` `4K` prefill · `0` wasted HC** |
| **`Qwen3-4B-4bit` `8K & 16K`** (`ultra_1_85b`, auto-`chunk=128`) | `mlx-lm` FP16 `8K`: `3.62 GB`, `1,152 MB` KV; `16K`: **swap-abort** (`28.8 s`, `+3.89 GB` swap) | `8K` **`23.83 tok/s`** (`103.1 MB` KV, `2.295 GB`, `48 ms` T2); `16K` **`20.48 tok/s`** (`201.2 MB` KV, **`2.389 GB`**, **`45 ms`** T2, T1+T2 HIT) | **`8.03×` leaner `8K` KV · survives `16K`** |
| **Dense `xfermat serve` (`v2.2.0`, `n=3`)** | Cold prefill (`1.5B 4K` `21.17 s`; `0.5B 2K` `2.63 s`) | `1.5B 4K` Turn-2 **`438.1 ms`** (`1.13 GB` GPU, `/v1/messages` `425.0 ms`); `0.5B 2K` **`151.2 ms`** (`0.44 GB`) | **`48.32×` / `17.41×` prefix reuse** |
| **Radix Prefix Tree & `doc_cache` (`16K–32K`)** | Cold FP16 (`LFM2.5 32K` `83.96 s`; `1.5B 32K` `188.82 s`) | `LFM2.5 32K` **`1.68 s`** (`50.03×`); `1.5B 32K` **`4.13 s`** (`45.72×`, `19.44×` KV); `doc_cache` **`4.5–56.8 ms`** | **`21.6×–50.0×` branch switches** |

*(OpenAI `role: "developer"` + `tool_calls` + `response_format: json_object` + `stream_options.include_usage` and Anthropic `/v1/messages` 6-event SSE `tool_use → tool_result → end_turn` verified with thinking stripped by default unless `thinking.type="enabled"` is passed.)*

---

## Honest Caveats & Boundaries

| Topic | Exact Status & Guidance |
| :--- | :--- |
| **Memory, Swap & Disk Disclosure (`8 GB` M2)** | Peak **`2.275–2.29 GB`** counts **Metal GPU memory only**. Host macOS swap grew (`~9.4–12.1 GB` active) during `35B` runs on an `8 GB` M2. The standalone `Qwen3.5-35B-A3B` bundle occupies **`11.0 GB` on disk** (`8.95 GiB` experts + `1.28 GiB` non-expert weights/tokenizer). |
| **Effective Bit-Width & Quality Tradeoff** | The `Qwen3.5-35B-A3B` R-RD bundle mixes `hot32@3b + cold224@2b` (**`2.375` effective bpw**), measured on Colab at **`KL 0.152`** and WikiText-2 PPL **`9.65 → 11.50` (`+19%`)** vs 4-bit. |
| **Actual SSD Throughput & `512` vs `896 MB`** | Rebinding live quantized gates (`_rebind_streaming_gates`) unlocks zero-shot staged `L1` lookahead (`v2.3.1` `512 MB`: **`8.55 ± 0.44 tok/s`, `2.07 GB/s`, `10/10` wins**, `1.884 GB` peak; `v2.3.2` calibrates default `k=8`, cutting `800 MB` SSD **`−16.1%`** and lifting decode **`+5.3%`**, `identical=True`). `512 MB` remains default (`--moe-cache-mb` overrides for 16–64 GB Macs). `L2` active-slot `gather_qmm` (`1.88×` 1L `0.0` diff, `1.62×` E2E `712` tok) is scoped to `64–1,536` tok (`FERMAT_MOE_L2_GATHER=0` disables). |
| **Single-Worker Server & Long Agent Prompts** | `xfermat serve` serializes inference on one GPU worker thread (good for a single developer, not multi-user office serving). Cold `15–25K` agent system prompts currently take minutes before first token; use `--doc-cache` to persist warm prefixes. |
| **`16 GB+` Apple Silicon Macs** | All MoE numbers above were captured on an **`8 GB` M2**. `16 GB+` Macs avoid swap pressure and keep more experts resident — we do **not** publish unmeasured `16 GB+` `tok/s` claims here until benchmarked directly. |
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
