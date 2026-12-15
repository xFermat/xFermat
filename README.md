# xFermat (`v2.1.0`) — Apple Silicon Open Inference Runtime

**xFermat Open Runtime** is an **Apache-2.0** Metal GPU and KV-cache inference engine designed to run large language models on everyday Macs without running out of unified memory. It streams 35B Mixture-of-Experts models on an 8 GB MacBook inside `< 2.4 GB` peak GPU memory, shrinks long-context (`16K–32K`) KV cache by `4×–36×` with 100% Passkey recall, and cuts multi-document serving latency by up to `50×` — all in pure-source Python and runtime-compiled Metal shaders.

---

## Why xFermat?

- **Run 35B MoE Models on an 8 GB Mac:** NVMe-to-Metal `.fermat-moe` streaming keeps hot experts resident in Metal GPU memory and streams cold experts on demand (`pread`/`F_NOCACHE`). `Qwen4-35B-A3B` reaches **`6.8 tok/s`** decode inside **`2.29 GB`** peak GPU memory, with **`2.23×`** faster long-document prefill and **`-59.3%`** fewer prefill SSD reads.
- **4×–36× Smaller Long-Context Memory (`16K–32K`):** Sensitivity-aware `KVTuner` + `RHT-LM` KIVI KV quantization fits `16K–32K` contexts on `8 GB` Macs with **`100%` Passkey recall** (`5/5` on `Qwen3-4B 16K`, `3/3` on `8K–32K` `35B`), up to **`3.06×`** faster batched decode than Apple FP16 SDPA, and **`4.5–56.8 ms`** document reopen via content-addressed `.safetensors` KV snapshots (`fermat.doc_cache`).
- **Up to 50× Faster Multi-Document & Shared-Prefix Serving:** `RadixPrefixKVTree`, `ChainedPrefixKVCache`, and `SharedPrefixKVCache` share Tenant -> Corpus -> SubDoc prefixes across concurrent requests without dense compaction copies — achieving **`22×–50×`** faster `16K–32K` switching and **`18.7×–19.4×`** smaller KV memory.
- **Drop-In `mlx-lm` Acceleration Across 9 Architectures:** Attach compressed KV caches and fused decode kernels to Qwen, Llama, Mistral, OLMoE, Granite, LFM2.5, and 3:1 Mamba-2 hybrids in one call (`attach_fermat_kv`), with pure-MLX CUDA fallbacks included.
- **100% Pure Source & Zero Telemetry:** Distributed as `py3-none-any` Python plus source Metal kernels — zero opaque `.dylib`/`.so` binaries, zero `pickle` deserialization, and zero network telemetry ([`SECURITY.md`](https://github.com/xFermat/xFermat/blob/main/SECURITY.md)).

---

## 60-Second Quickstart

```bash
# 1. Install the Apache-2.0 open runtime (includes Hugging Face / mlx-lm support)
pip install "xfermat[llm]"

# 2. Run any Hugging Face or mlx-lm model with compressed 4-bit KIVI KV cache
xfermat run Qwen/Qwen2.5-0.5B-Instruct --kv-bits 4 --prompt "Explain Fermat's principle."

# 3. Inspect package integrity & verify local Metal / shared-prefix performance
xfermat info
xfermat bench --json
xfermat moe-bench --bits 2.5 --cache-mb 128 --json
xfermat radix-bench --prefix-lens 1024,3072,4096 --async --threads 4 --batch-size 4 --max-cached-nodes 8 --json

# 4. Run the open runtime test suite
pytest -q
```

Drop into any `mlx-lm` model in Python:

```python
from mlx_lm import load, generate
from fermat.mlx_plugin import attach_fermat_kv

model, tokenizer = load("Qwen/Qwen2.5-3B-Instruct")
prompt_cache, report = attach_fermat_kv(model, bits=4, preset="balanced_3_16b")
print(generate(model, tokenizer, prompt="Summarize the key obligations.", prompt_cache=prompt_cache))
```

---

## Measured Benchmark Highlights (`v2.1.0`, Apple Silicon M2 8 GB & A100)

Full reproducible protocols, `median ± IQR` metrics, null-result boundaries, and raw JSON logs live in [`WHITEPAPER.md`](https://github.com/xFermat/xFermat/blob/main/WHITEPAPER.md) and [`benchmarks/`](https://github.com/xFermat/xFermat/tree/main/benchmarks):

| Workload | Strongest Baseline | **xFermat `v2.1.0`** | Verified Advantage |
| :--- | :--- | :--- | :--- |
| **`35B` MoE SSD Streaming** (`Qwen4-35B-A3B`, M2 8 GB) | Chunked `512`-tok prefill (`64.9 tok/s`, `55.1 s` TTFT, `45.96 GiB` read); unpipelined `17,928` sync loads | `2.125-bit` `R-RD` (`9.10 GB`, `512 MB` cache): **`6.8 ± 0.05 tok/s`** inside **`2.29 GB` GPU**; `24.72 s` TTFT; `3K` PDF **`153.4 tok/s` prefill / `6.3 tok/s` decode** (`2.36 GB`); A100 WT2 `16.83` (`2.125b`) | **`6.8 tok/s` `35B` MoE inside `< 2.36 GB` on 8 GB Mac**, **`2.23×` TTFT**, **`-59.3%` SSD reads** |
| **`7B` MoE Streaming** (`OLMoE-1B-7B`, M2 8 GB) | Synchronous lookahead: `4.651 tok/s` | `640 MB` hot cache (`2.5b`): **`7.877 ± 1.309 tok/s`** (`0.930 GiB` GPU, `44.7%` hit), **`-52.83%` NVMe I/O** | **`+69.4%` decode speed** under `0.95 GiB` GPU |
| **Long-Context KIVI (`16K–32K`)** | `mlx-lm FP16` `Qwen3-4B 8K` TTFT `126.5s`; `35B 32K` KV `706.41 MB`; `kv4` `0/3` Passkey | `Qwen3-4B 8K` **`56.52s` TTFT (`2.24×`)**, `16K` **`5/5` Passkey** (`2.46 GiB`); `35B 32K` KV **`162.02 MB` (`4.36×`, `3/3` Passkey)**; `GQA-4 32K` **`3.06×` vs SDPA**; `doc_cache` **`4.5–56.8 ms`** reopen | **Up to `3.06×` batched vs SDPA**, **`100%` `16K` recall**, **`929×–6,649×` doc reopen** |
| **Multi-Level Radix Tree (`16K–32K`)** | Cold 3-level FP16 (`LFM2.5 32K` `83.96s` / `1,537 MB`; `1.5B 32K` `188.82s` / `3,587 MB`) | `RadixPrefixKVTree`: `LFM2.5 32K` disk `1.68s` (**`50.03×`**), **`18.88×` KV** (`1.39 GiB`); `1.5B 32K` LRU `4.13s` (**`45.72×`**), **`19.44×` KV** (`1.28 GiB`); `4/4` tenant isolation | **`21.6×–50.0×` prefix switching** & **`18.7×–19.4×` KV cuts** |
| **Shared-Prefix Batching (`4K–16K`)** | Serialized `mlx-lm FP16` `B=4+1` (`1.5B 8K` `115.42s`; `3B 8K` `261.36s`; `LFM2.5 16K` `216.45s`) | `SharedPrefixKVCache`: `1.5B 8K` `3.24s` (**`35.63×`**); `3B 8K` `8.58s` (**`30.45×`**, `5/5` @ `1.80 GiB`); `LFM2.5 16K` `4.49s` (**`48.26×`**, `18.65×` KV) | **`30.45×–48.26×` makespan** & up to **`35.91×` KV reduction** |
| **Dense Model Footprint (`0.5B–3B`)** | `mlx_lm.awq` (`0.5B 3b`: `23.27` WT2 PPL; `3B` BF16 `5.75 GiB` OOM) | `0.5B 4b` **`15.20` WT2 (`181.8 tok/s`)**; `0.5B 3b` **`17.99` WT2**; `3B 3b` **`1,474 MB` (`10.42` WT2)** | **Fits `3B` inside 8 GB Macs** with `-22.7%` lower 3b PPL vs AWQ |

### Honest Boundaries & Trade-Offs

- **Recommended Quantization Tiers:** `3-bit` and `4-bit` remain the recommended production weight tiers; `k_outlier_ratio=0.625` KIVI KV uses `~3.16` effective bits per element while `k_outlier_ratio=0.0` runs pure `2-bit` KV.
- **Autotuned Dispatch (`mode="auto"`):** `FermatEngine` profiles shapes once into `~/.fermat/autotune_cache.json` (`107×–614×` lookup) and falls back cleanly to native Apple GEMM/BLAS whenever native GEMM is faster.
- **Isolated Research Kernels (`fermat.labs`):** Sub-cubic bilinear/Strassen, CRT-Ozaki FP64, ternary LUTs, and standalone Mamba-2 SSD labs stay lazily isolated in `fermat.labs`, off the LLM serving path by default.

---

## Runtime Modules (`src/fermat/`)

- **MoE & Model Streaming:** [`moe_stream.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/moe_stream.py) (`.fermat-moe` NVMe-to-Metal `pread`/`F_NOCACHE` streaming & hot-expert cache) · [`persistence.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/persistence.py) (sub-second `.safetensors` loading) · [`model.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/model.py) (`FermatModel`)
- **KV Cache & Prefix Serving:** [`kv_quant.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/kv_quant.py) (`FermatKIVICache`, `SharedPrefixKVCache`, `RHT-LM`, `KVTuner`, Split-H `GQA-8`) · [`mlx_plugin.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/mlx_plugin.py) (`attach_fermat_kv`, `RadixPrefixKVTree`, `ChainedPrefixKVCache`, `ContinuousBatchEngine`) · [`doc_cache.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/doc_cache.py) (`DocumentKVStore` `.safetensors` KV snapshots)
- **Metal Kernels & Autotuning:** [`engine.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/engine.py) (`FermatEngine` persistent autotuner) · [`io_algebra.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/io_algebra.py) (`flash_tiled_attention` / Split-KV `FlashDecode`) · [`structured.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/structured.py) (register-unpacking GEMV, zero-barrier FWHT, `fused_swiglu_rht`)
- **Experimental Algebra Labs (`fermat.labs`):** [`labs.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/labs.py) · [`bilinear.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/bilinear.py) · [`rns_ozaki.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/rns_ozaki.py) · [`ternary.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/ternary.py) · [`ssd_mamba.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/ssd_mamba.py)

---

## Licensing & Commercial Offerings ([`LICENSE`](https://github.com/xFermat/xFermat/blob/main/LICENSE) · [`NOTICE`](https://github.com/xFermat/xFermat/blob/main/NOTICE))

- **xFermat Open Inference Runtime (`pip install xfermat`):** Licensed under the **Apache License 2.0** (`€0`, free for personal, academic, and internal corporate evaluation and use). Automated GitHub Releases & PyPI publishing workflows live in [`.github/workflows/`](https://github.com/xFermat/xFermat/tree/main/.github/workflows).
- **Commercial Products ([`aopas software development`](https://xfermat.com/pricing)):** **`xFermat Studio Pro`** (native macOS desktop app — `€19/mo` or `€149/yr` per Mac, excl. VAT), the proprietary offline compression & distillation toolchain (`surgery`, `codebook`, `distill`, `speculative`), and **Private Document Appliance** deployments (`€4,900/yr` single office · `From €750/mo` multi-site fleet, excl. VAT) are proprietary commercial software not included in this repository.
