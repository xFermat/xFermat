# xFermat (`v2.2.0`) — Run 35B Models & 32K Contexts on an 8 GB Mac

**Run larger local models and long documents on an ordinary Mac, and plug them into Google Antigravity, Codex, Cursor, or Claude Code in 10 seconds with `xfermat serve` — with zero bytes leaving your machine.**

**xFermat Open Runtime** (`Apache-2.0`) combines compressed KIVI KV caching, exact multi-turn/prefix reuse, and NVMe-to-Metal Mixture-of-Experts streaming in pure-source Python and Metal kernels so your local coding agent doesn't crash on memory walls or re-prefill your repository on every turn.

---

## 10-Second Plug-In Quickstart (OpenAI & Anthropic Local Server)

```bash
# 1. Install the Apache-2.0 open runtime (Apple Silicon, Python >= 3.12; e.g. uv venv --python 3.12)
pip install "xfermat[llm]"

# 2. Start the OpenAI + Anthropic compatible local server (with compressed KIVI KV + prefix cache)
xfermat serve mlx-community/Qwen3-4B-4bit
```

Point any coding agent or desktop tool at your Mac in 10 seconds:

- **Google Antigravity / Codex CLI / Cursor / Continue / Open WebUI (OpenAI `/v1`):**
  - Base URL: `http://127.0.0.1:8421/v1` · Model: `mlx-community/Qwen3-4B-4bit` · API Key: `local`
- **Claude Code / Anthropic SDKs (`/v1/messages`):**
  ```bash
  ANTHROPIC_BASE_URL=http://127.0.0.1:8421 ANTHROPIC_API_KEY=local claude
  ```
- **10-Second Verification Test (`curl`):**
  ```bash
  curl -s http://127.0.0.1:8421/v1/models
  curl -s http://127.0.0.1:8421/v1/chat/completions     -H "Content-Type: application/json"     -d '{"model":"mlx-community/Qwen3-4B-4bit","messages":[{"role":"user","content":"Say hi."}],"max_tokens":32}'
  ```

---

## What Problem xFermat Solves (And When You Actually Need It)

If a 1.5B–3B model with a short prompt fits easily in your Mac's RAM, plain `mlx-lm` or `ollama` already works well. You hit a wall — and need xFermat — in three concrete cases:

1. **You want to run a 35B MoE model on an 8 GB Mac (`< 2.4 GB` peak GPU):** NVMe-to-Metal `.fermat-moe` streaming keeps hot experts on GPU and streams cold experts on demand (`pread`/`F_NOCACHE`). Honest speed expectation: `Qwen4-35B-A3B` decodes at **`6.8 tok/s`** reading speed inside **`2.29 GB`** GPU on an 8 GB M2 (where stock runtimes OOM), and `15–30+ tok/s` when RAM-resident on 16 GB+ Macs.
2. **You paste long PDFs, codebases, or 16K–32K prompts without blowing up RAM or recall:** Sensitivity-aware `KVTuner` + `RHT-LM` KIVI compression fits `16K–32K` contexts on an 8 GB Mac with **`100%` Passkey recall** where plain 4-bit KV scores `0%`, reopens saved prompt caches in **`4.5–56.8 ms`** (`fermat.doc_cache`), and cuts `Qwen3-4B 8K` TTFT **`2.24×`** vs FP16.
3. **Your agent loops on multi-turn context (`Antigravity` / `Codex` / `Claude Code`):** Rolling prefix reuse (`xfermat serve`) and `RadixPrefixKVTree` skip re-prefilling unchanged system prompts and documents (`up to 50×` faster context switching & `18.7×–35.9×` smaller multi-doc KV).
4. **100% Pure Source & Zero Telemetry:** Distributed as `py3-none-any` Python plus runtime-compiled Metal kernels — zero opaque binaries, zero `pickle`, and zero network calls ([`SECURITY.md`](https://github.com/xFermat/xFermat/blob/main/SECURITY.md)).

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

Or run a one-shot CLI generation or quick local self-check:

```bash
xfermat run Qwen/Qwen2.5-0.5B-Instruct --kv-bits 4 --prompt "Explain Fermat's principle."
xfermat info && xfermat bench --json
pytest -q
```

---

## Measured Benchmark Highlights (`v2.2.0`, Apple Silicon M2 8 GB & A100)

Full reproducible protocols, `median ± IQR` metrics, null-result boundaries, and raw JSON logs live in [`WHITEPAPER.md`](https://github.com/xFermat/xFermat/blob/main/WHITEPAPER.md) and [`benchmarks/`](https://github.com/xFermat/xFermat/tree/main/benchmarks):

| Workload | Strongest Baseline | **xFermat `v2.2.0`** | Verified Advantage |
| :--- | :--- | :--- | :--- |
| **10-Second Local Server (`xfermat serve`)** | Cold multi-turn re-prefill (`1.5B` `4K` `21.17 s`; `0.5B` `2K` `2.63 s`) | `1.5B` `4K` SSE Turn-2 **`438.1 ms`** (`1.13 GB` GPU, `/v1/messages` `425.0 ms`); `0.5B` `2K` **`151.2 ms`** (`0.44 GB`, `/v1/messages` `132.8 ms`) | **`48.32×`** (`1.5B 4K`) / **`17.41×`** (`0.5B 2K`) prefill speedup across OpenAI & Claude Code |
| **`32K` & `16K` Zero-Mat KIVI (`Qwen4-35B`)** | Full-mat `16K` KIVI (`3.74 tok/s`, `16.40 s` Turn-2, `172.0 MB` KV) | `_get_kivi_gather_kv_kernel`: **`16K` `7.084 tok/s`** (`6.39 s` = `50.7×`, `100.8 MB` KV, `2.17 GB`); **`32K` `100%` Passkey** (`201.2 MB`, **`2.244 GB`**, `66.1×–91.7×`) | **`1.89×` faster `16K` decode**, **`100%` `32K` recall under `2.25 GB`**, **`-71.2 MB` KV** |
| **`35B` MoE SSD Streaming** (`Qwen4-35B-A3B`, M2 8 GB) | Chunked `512`-tok prefill (`64.9 tok/s`, `55.1 s` TTFT, `45.96 GiB` read); unpipelined `17,928` sync loads | `2.125-bit` `R-RD` (`9.10 GB`): up to **`9.13 tok/s`** Adaptive Turbo (`11.86` peak, `63.9 MB/tok` SSD); default `2.29 GB` **`6.8 tok/s`**; `128.8 t/s` 4K prefill | **`6.8–9.13 tok/s` `35B` MoE inside `< 2.3 GB` on 8 GB Mac**, **`2.23×` TTFT**, **`-59.3%` SSD reads** |
| **`7B` MoE Streaming** (`OLMoE-1B-7B`, M2 8 GB) | Synchronous lookahead: `4.651 tok/s` | `640 MB` hot cache (`2.5b`): **`7.877 ± 1.309 tok/s`** (`0.930 GiB` GPU, `44.7%` hit), **`-52.83%` NVMe I/O** | **`+69.4%` decode speed** under `0.95 GiB` GPU |
| **Long-Context KIVI & Frontier (`16K–32K`)** | `mlx-lm FP16` `Qwen3-4B 8K` TTFT `126.5s`; `kv4` `0/3` Passkey | `Qwen3-4B 8K` **`56.52s` (`2.24×`)**, `16K` **`5/5` Passkey** (`2.46 GiB`); A100 `Qwen3-30B 2.0b VQ4` `17.01` PPL (`KL 0.236`, `3/3 32K`); `doc_cache` **`4.5–56.8 ms`** | **Up to `3.06×` batched vs SDPA**, **`100%` `16K–32K` recall**, **`929×–6,649×` doc reopen** |
| **Multi-Level Radix Tree & Prefix Batching (`16K–32K`)** | Cold FP16 (`LFM2.5 32K` `83.96s`; `1.5B 32K` `188.82s`; serialized `B=4+1` `261.36s`) | `RadixPrefixKVTree`: `LFM2.5 32K` **`1.68s` (`50.03×`)**, `1.5B 32K` **`4.13s` (`45.72×`, `19.44×` KV)**; `SharedPrefixKVCache`: up to **`48.26×`** makespan & **`35.91×` KV** | **`21.6×–50.0×` branch switches** & **`18.7×–35.9×` KV cuts** |
| **Dense Model Footprint (`0.5B–3B`)** | `mlx_lm.awq` (`0.5B 3b`: `23.27` WT2 PPL; `3B` BF16 `5.75 GiB` OOM) | `0.5B 4b` **`15.20` WT2 (`181.8 tok/s`)**; `0.5B 3b` **`17.99` WT2**; `3B 3b` **`1,474 MB` (`10.42` WT2)** | **Fits `3B` inside 8 GB Macs** with `-22.7%` lower 3b PPL vs AWQ |

### Honest Boundaries & Trade-Offs

- **Recommended Quantization Tiers:** `3-bit` and `4-bit` remain the recommended production weight tiers; `k_outlier_ratio=0.625` KIVI KV uses `~3.16` effective bits per element while `k_outlier_ratio=0.0` runs pure `2-bit` KV.
- **Autotuned Dispatch (`mode="auto"`):** `FermatEngine` profiles shapes once into `~/.fermat/autotune_cache.json` (`107×–614×` lookup) and falls back cleanly to native Apple GEMM/BLAS whenever native GEMM is faster.
- **Isolated Research Kernels (`fermat.labs`):** Sub-cubic bilinear/Strassen, CRT-Ozaki FP64, ternary LUTs, and standalone Mamba-2 SSD labs stay lazily isolated in `fermat.labs`, off the LLM serving path by default.

---

## Runtime Modules (`src/fermat/`)

- **MoE & Model Streaming:** [`moe_stream.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/moe_stream.py) (`.fermat-moe` NVMe-to-Metal `pread`/`F_NOCACHE` streaming & hot-expert cache) · [`persistence.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/persistence.py) (sub-second `.safetensors` loading) · [`model.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/model.py) (`FermatModel`)
- **KV Cache & Prefix Serving:** [`openai_server.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/openai_server.py) (`xfermat serve` OpenAI/Anthropic local server) · [`kv_quant.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/kv_quant.py) (`FermatKIVICache`, `SharedPrefixKVCache`, `RHT-LM`, `KVTuner`, Split-H `GQA-8`) · [`mlx_plugin.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/mlx_plugin.py) (`attach_fermat_kv`, `RadixPrefixKVTree`, `ChainedPrefixKVCache`, `ContinuousBatchEngine`) · [`doc_cache.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/doc_cache.py) (`DocumentKVStore` `.safetensors` KV snapshots)
- **Metal Kernels & Autotuning:** [`engine.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/engine.py) (`FermatEngine` persistent autotuner) · [`io_algebra.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/io_algebra.py) (`flash_tiled_attention` / Split-KV `FlashDecode`) · [`structured.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/structured.py) (register-unpacking GEMV, zero-barrier FWHT, `fused_swiglu_rht`)
- **Experimental Algebra Labs (`fermat.labs`):** [`labs.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/labs.py) · [`bilinear.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/bilinear.py) · [`rns_ozaki.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/rns_ozaki.py) · [`ternary.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/ternary.py) · [`ssd_mamba.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/ssd_mamba.py)

---

## Licensing & Commercial Offerings ([`LICENSE`](https://github.com/xFermat/xFermat/blob/main/LICENSE) · [`NOTICE`](https://github.com/xFermat/xFermat/blob/main/NOTICE))

- **xFermat Open Inference Runtime (`pip install xfermat`):** Licensed under the **Apache License 2.0** (`€0`, free for personal, academic, and internal corporate evaluation and use). Automated GitHub Releases & PyPI publishing workflows live in [`.github/workflows/`](https://github.com/xFermat/xFermat/tree/main/.github/workflows).
- **Commercial Products ([`aopas software development`](https://xfermat.com/pricing)):** **`xFermat Studio Pro`** (native macOS desktop app — `€19/mo` or `€149/yr` per Mac, excl. VAT), the proprietary offline compression & distillation toolchain (`surgery`, `codebook`, `distill`, `speculative`), and **Private Document Appliance** deployments (`€4,900/yr` single office · `From €750/mo` multi-site fleet, excl. VAT) are proprietary commercial software not included in this repository.
