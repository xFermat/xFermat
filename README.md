# xFermat (`v2.0.0`) — Apple Silicon Open Inference Runtime

**xFermat Open Runtime** provides Apple Silicon Metal GPU kernels, pure-MLX CUDA fallbacks, native-speed Safetensors loading, hardware-keyed persistent shape & Split-K autotuning (`~/.fermat/autotune_cache.json`), register-unpacking 2/3-bit & online-R4 GEMV kernels (`M=1..8`, `float16`/`bfloat16`), **`.fermat-moe` NVMe-to-Metal MoE streaming (`pread`/`F_NOCACHE`, hot-expert Metal residency + LRU cache, PLE `Conv1d` adapters, `generate_moe_streaming`)**, **TurboQuant `RHT-LM` rotated Values (`v_quant_mode="rht_lm"`)**, **`KVTuner` sensitivity-aware KV bit allocation (`balanced_3_16b` / `ultra_1_81b`)**, **Split-H `GQA-8`** & `half`-SRAM `D=128` Split-K (**`1.52×–3.06×` batched vs Apple FP16 SDPA**), **generalized multi-level `RadixPrefixKVTree` (`depth >= 3` `Tenant -> Corpus -> SubDoc`, flush-aligned splits, leaf-first byte LRU, `ContinuousBatchEngine.submit_radix`), two-level `ChainedPrefixKVCache`, one-level `SharedPrefixKVCache` (`flush_residual()`, fused LSE merge, adaptive `SharedPrefixSlotScheduler`)**, **unquantized attention sinks (`sink_tokens=4`) + variance Key salience**, fused Metal K/V block quantize+pack prefill with zero-materialization **Flash-KIVI `32K` chunked prefill**, drop-in **`mlx-lm` adapter (`fermat.mlx_plugin`)**, SHA-256 content-addressed **document KV cache (`fermat.doc_cache`, `make_radix_path_key`)**, **3:1 Mamba-2 SSD + SDPA** hybrid layers (`FermatModel`), and isolated **Experimental Algebra Labs (`fermat.labs`)** ([`FermatEngine`](https://github.com/xFermat/xFermat/blob/main/src/fermat/engine.py)).

> **Open-Core Architecture:** This public repository and PyPI runtime distribute the transparent, pure-source, **Apache-2.0-licensed** inference engine (`xfermat info`, `xfermat bench`, `xfermat shared-bench`, `xfermat chain-bench`, `xfermat radix-bench`, `xfermat moe-bench`, `xfermat run`, `load_compressed_model`, `MoEStreamingHandle`, `MoEResidencyPlanner`, `convert_safetensors_moe_to_fermat_moe`, `convert_and_attach_moe_streaming`, `generate_moe_streaming`, `FermatKIVICache`, `SharedPrefixKVCache`, `ChainedPrefixKVCache`, `RadixPrefixKVTree`, `RadixPrefixNode`, `ContinuousBatchEngine`, `MultiDocChainedScheduler`, `make_kvtuner_prompt_cache`, `split_kivi_cache_segment`, `make_radix_path_key`, `attach_fermat_kv`, `DocumentKVStore`, `chunked_prefill_with_cache`, `FermatRegisterQuantLinear`, `FermatEngine` persistent autotuner, and Experimental Labs). Proprietary offline weight compression & QAT (`surgery`, `codebook`: `Clip-GPTQ`, Cayley `R1` + blockwise STE QAT, Hessian `attn4_mlp3` bit allocation, `4D VPTQ`, `PV-Tuning`), `MOHAWK` distillation (`distill`), `speculative` decoding, and `xFermat Studio` / Private Document Appliance remain commercial software under [`aopas software development`](https://xfermat.com/pricing).

---

## Measured Apple Silicon & Cross-Backend Summary (`0.5B`–`35B MoE`, `v2.0.0` Median ± IQR)

Full evaluations, null-result boundaries, and reproducible JSON logs live in [`WHITEPAPER.md`](https://github.com/xFermat/xFermat/blob/main/WHITEPAPER.md), [`benchmarks/v20_m2_moe_e2e_results.json`](https://github.com/xFermat/xFermat/blob/main/benchmarks/v20_m2_moe_e2e_results.json), [`benchmarks/v20_35b_moe_colab.json`](https://github.com/xFermat/xFermat/blob/main/benchmarks/v20_35b_moe_colab.json), [`benchmarks/v110_m2_hybrid_cli_results.json`](https://github.com/xFermat/xFermat/blob/main/benchmarks/v110_m2_hybrid_cli_results.json), [`benchmarks/v110_m1_radix_32k_results.json`](https://github.com/xFermat/xFermat/blob/main/benchmarks/v110_m1_radix_32k_results.json), and [`benchmarks/`](https://github.com/xFermat/xFermat/tree/main/benchmarks):

| Capability Area (`Apple Silicon M2 8 GB`, `Tesla T4 mlx[cuda]`, & `A100 80 GB`) | Strongest Baseline | **xFermat `v2.0.0`** | Verified Advantage |
| :--- | :--- | :--- | :--- |
| **NVMe `.fermat-moe` Streaming & `35B` MoE (`v2.0.0`)** | Synchronous lookahead `prefetch_ahead=True`: `4.651 tok/s` (`OLMoE-7B`); FP16 `32K` KV: `706.41 MB` (`Qwen3.5-35B`); RTN-2b `12.2865` WT2 | `OLMoE-1B-7B` `2.5b` `640 MB` hot cache (`prefetch_ahead=False`): **`7.877 ± 1.309 tok/s` (`0.930 GiB`, `44.7%` hit)**, 2L cos `0.960` (`2.5b`) / `0.978` (`3.0b` `5/5`); `Qwen4` PLE `Conv1d` `5.22×–6.55×` KV; A100 `Qwen3.5-35B` `32K` KV `162.02 MB` (`4.36×`, `3/3` Passkey), WT2 `10.18` (`3.0b`) / `11.01` (`2.5b`) | **`+69.4%` decode vs lookahead `< 0.95 GiB`** on `8 GB` M2; **`-52.83%` NVMe I/O** (`8 GB` trace); **`4.36×` `35B` `32K` KV** |
| **Multi-Level `RadixPrefixKVTree` & `32K` (`v1.10.0`)** | Cold 3-level `32K`/`16K` FP16 (`LFM2.5 32K` `83.96s`, `1,537 MB`; `1.5B 32K` `188.82s`, `3,587 MB`; `3B 16K` `112.27s`, `2,308 MB`) | `ContinuousBatchEngine.submit_radix`: `LFM2.5 32K` disk `1.68s` (**`50.03×`**), LRU `1.71s` (**`49.21×`**, `37.5 t/s`, `18.88×` KV) @ `1.39 GiB`; `1.5B 32K` LRU `4.13s` (**`45.72×`**, `19.44×` KV) @ `1.28 GiB`; `3B 16K` reload `5.09s` (**`22.04×`**), **`4/4` doc isolation** @ `2.10 GiB`; `radix-bench` async CLI | **`21.6×–50.0×` `16K`/`32K` radix switching**, **`18.7×–19.4×` KV `< 2.10 GiB`**, `3.12×` vs Pure-MLX, `1.90×` LCP split |
| **Async `16K` Chaining & Hybrid `LFM2.5` (`v1.9.0`)** | Cold `16K` 2-level unshared FP16 (`LFM2.5` `48.05s`, `769 MB`; `3B` `109.67s`, `2,308 MB`; `1.5B` `74.03s`, `1,795 MB`) | `ContinuousBatchEngine.submit_chained`: `LFM2.5 16K` disk `1.12s` (**`42.74×`**), LRU `1.17s` (**`41.10×`**, `41.1 t/s`, `18.31×` KV) @ `1.04 GiB`; `1.5B 16K` LRU `2.16s` (**`34.24×`**, `18.86×` KV, `4/4`) @ `1.17 GiB`; `3B 16K` reload `3.96s` (**`27.67×`**), `122.1 MB` (**`18.91×` KV**, `4/4`) @ **`2.02 GiB`** | **`27.7×–42.7×` `16K` switching**, **`18.9×` KV `< 2.02 GiB`**, `0`-compact async CLI (`LFM2.5` honest `3/4` vs `B=1` tie boundary) |
| **Two-Level `ChainedPrefix` & Adaptive Slot Pool** | Cold unshared 2-doc FP16 (`1.5B` `26.58s` / `1,792 MB`; `3B` `52.03s` / `2,304 MB`) | `MultiDocChainedScheduler` (`2K Sys + 6K Doc`): `1.5B` LRU `2.56s` (**`10.38×`**), `3B` `5.67s` (**`9.18×`**, **`22.15×` KV** @ `2.05 GiB`); Adaptive churn `compacts=0` (`1.5B 8K` `7.47s` = `1.153×`, `12/12`; `LFM2.5 4K` seam `4/4`) | **`9.18×–10.38×` LRU switching**, **`22.15×–22.83×` two-level KV**, & `0` dense compaction copies |
| **Shared-Prefix Continuous Batching (`4K`–`16K`)** | Serialized `mlx-lm FP16` `B=4+1` (`1.5B 8K`: `115.42s`; `3B 8K`: `261.36s`; `LFM2.5 16K`: `216.45s`) | `SharedPrefixKVCache` + fused LSE (`1.22×–1.67×`): `D=128 B=8 8K` **`35.91×` KV**; `1.5B 8K` `3.24s` (**`35.63×`**); `3B 8K` `8.58s` (**`30.45×`**, `5/5` @ `1.80 GiB`); `LFM2.5 16K` `4.49s` (**`48.26×`**, `18.65×` KV, `5/5`) | **`30.45×–48.26×` makespan** & **`16.96×–35.91×` KV** (`LFM2.5 4K` honest `-18.6%` vs unshared KIVI) |
| **Hybrid & Sparse MoE `mlx-lm` Plugin** | Stock `mlx-lm FP16` (`OLMoE` `512 MB`; `Granite-micro` `3.77–3.99 GiB` peak) | `0`-warning fused decode (`OLMoE`/`LFM2Moe`/`GraniteMoeHybrid` `cos >= 0.9999`, `6.31×–6.62×` KV); `LFM2.5 16K` **`65.62 t/s` (`1.14×`)**; `Granite-micro 8K` **`22.64 t/s` (`1.42×`) @ `<=2.25 GiB`**; `Qwen3.5-0.8B 8K` `1.76×` TTFT (`3/3`) | **`9` architectures**, **`4.8×–6.6×` KV cuts**, `< 2.25 GiB` Granite (`0/5 vs 0/5` stock Passkey parity) |
| **Long-Context KIVI (`RHT-LM`, `KVTuner`, `doc_cache`)** | `mlx-lm FP16` (`126.5s` `Qwen3-4B 8K` TTFT); `kv4` (`0/3` Passkey on `1.5B/3B 16K`) | `Qwen3-4B 8K` **`56.52s` TTFT (`2.24×`)**, `16K` **`5/5` Passkey** @ `2.46 GiB`; `1.5B/3B 16K` `3/3`; `GQA-4 32K` **`3.06×`** & `GQA-8` **`1.67×`** batched vs SDPA; `3B` `65K WT2` `8.81–8.95`; `doc_cache` **`4.5–56.8 ms`** reopen; CUDA KLD **`-84%`** | **Up to `3.06×` batched vs SDPA**, **`100%` `16K` recall**, **`929×–6,649×` doc reopen** |
| **Weight Compression (`0.5B`–`3B`, `Clip-GPTQ`)** | `mlx_lm.awq` (`0.5B 3b`: `23.27` WT2 PPL; `3B` BF16 `5.75 GiB` OOM) | `0.5B 4b` **`15.20` WT2 (`181.8 t/s`)**; `0.5B 3b` **`17.99` WT2 (`-22.7%` vs AWQ)**; `1.5B 3b` `11.48` & `VPTQ 2b` `16.63` (`589 MB`); `3B 3b` **`1,474 MB` (`10.42` WT2)** / `1,193 MB` mixed | **Unlocks `3B` inside `8 GB`** with `-11.8%` to `-22.7%` lower 3b WT2 PPL than AWQ |
| **Experimental Labs (`fermat.labs`, Isolated)** | Unregularized 120-bit CRT (`p >= 28` error) & pow2 ternary pad (`40.6%`) | Signed **150-bit Garner CRT** + GPU sliced (**`0.0` rel err** on `κ=1e12`); shuffle FWHT **`4.60×`**; SwiGLU+RHT **`2.14×`**; VQ4 **`3.81×`** (`M=1`); zero-pad ternary **`0.0%` pad**; persistent autotuner **`107×–614×`** | Bit-exact modular FP64 & structured kernels isolated cleanly outside LLM serving |
| **Real `0.5B` 3:1 Hybrid Conversion (`v0.7.0`, Pro/Ent.)** | Student init: `129.96` PPL | **`14.46` final PPL (`0.575` KL, `6,618 MB` peak)** | **-24.56% 8K KV cache** with near-teacher generation quality |

*(Honest engineering caveat: 3-bit and 4-bit remain the recommended production PTQ tiers; `k_outlier_ratio=0.625` KIVI KV uses ~`3.16` effective bits/element while `k_outlier_ratio=0.0` provides pure 2-bit KV. Under `mode="auto"`, sub-cubic Winograd–Strassen, AlphaEvolve rank-48, ternary LUTs, and CRT FP64 stay opt-in where native Apple GEMM/BLAS wins.)*

---

## Runtime Modules Included (`src/fermat/`)

| Module | Capability |
| :--- | :--- |
| [`src/fermat/moe_stream.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/moe_stream.py) | `.fermat-moe` v1 NVMe-to-Metal `pread`/`F_NOCACHE` streaming (`2.5b`/`3.0b`/`4.0b`), hot-expert residency + LRU cache, PLE `Conv1d` adapters, `generate_moe_streaming` |
| [`src/fermat/kv_quant.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/kv_quant.py) | `QuantizedKVCache`, `FermatKIVICache` (`flush_residual()`, `partial_tail`), `SharedPrefixKVCache`, `merge_flash_lse`, fused LSE decode, `make_kvtuner_prompt_cache`, `v_quant_mode="rht_lm"`, Split-H `GQA-8` + pure-MLX fallbacks, SWA & `O(1)` `trim`/`rewind` |
| [`src/fermat/mlx_plugin.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/mlx_plugin.py) | Drop-in `mlx-lm` adapter (`inspect_mlx_model`, `attach_fermat_kv`, `wrap_linear_with_fermat`, `make_shared_prefix_cache`, `ChainedPrefixKVCache`, adaptive `SharedPrefixSlotScheduler`, `MultiDocChainedScheduler`, `ContinuousBatchEngine`) across dense, Sparse MoE, and hybrid stacks |
| [`src/fermat/doc_cache.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/doc_cache.py) | `DocumentKVStore` SHA-256 content-addressed zero-pickle `.safetensors` KV snapshots + `load_shared_prefix_cache` with `< 1s` (`4.5–57 ms`) reopen |
| [`src/fermat/labs.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/labs.py) | Lazy `Experimental Algebra Labs` isolation facade for non-LLM research modules (`bilinear`, `rns_ozaki`, `ternary`, `ssd_mamba`) |
| [`src/fermat/persistence.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/persistence.py) | Sub-second sharded `.safetensors` serialization & `load_compressed_model` |
| [`src/fermat/engine.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/engine.py) | `FermatEngine(mode="auto")` per-shape median + 10% hysteresis autotuner (`reg_sg1`/`reg_sg2`/`reg_sg4` + `native`) |
| [`src/fermat/io_algebra.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/io_algebra.py) | `flash_tiled_attention` (SDPA auto-routing + Split-KV Metal `FlashDecode`) & `WinogradConv2d` |
| [`src/fermat/ssd_mamba.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/ssd_mamba.py) | Chunked `Q_c=64` Mamba-2 State Space Duality Metal forward + reverse-VJP scan |
| [`src/fermat/structured.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/structured.py) | `HadamardQuantLinear`, `FermatRegisterQuantLinear`, `register_quantized_matmul`, `FermatFinalNorm`, `MonarchLinear`, zero-barrier shuffle FWHT, `fused_swiglu_rht` |
| [`src/fermat/bilinear.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/bilinear.py) | AlphaEvolve `<4,4,4>`, AlphaTensor, Gauss 3M, Winograd-Strassen + bundled `.npz` tables |
| [`src/fermat/rns_ozaki.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/rns_ozaki.py) | Explicit 150-bit Garner CRT-Ozaki II GPU FP64 reconstruction & sliced IEEE-754 path |
| [`src/fermat/ternary.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/ternary.py) | `OzakiHadamardTernaryLinear` (`T-MAC` Metal SRAM LUTs) |

---

## Quickstart & Security Verification

```bash
# Install runtime (add [llm] to load & stream Hugging Face / mlx-lm models with KIVI)
pip install "xfermat[llm]"

# Verify pure-source package integrity & Metal GPU / shared-prefix runtime
xfermat info
xfermat bench --json
xfermat shared-bench --batch-size 4 --threads 4 --json
xfermat chain-bench --mode two-level --async --threads 4 --batch-size 4 --sys-len 512 --doc-len 1024 --max-cached-bytes-mb 12 --json
xfermat radix-bench --prefix-lens 1024,3072,4096 --async --threads 4 --batch-size 4 --max-cached-nodes 8 --json
xfermat moe-bench --bits 2.5 --cache-mb 128 --json

# Stream any Hugging Face / mlx-lm model with fused 4-bit KIVI KV cache
xfermat run Qwen/Qwen2.5-0.5B-Instruct --kv-bits 4 --prompt "Explain Fermat's principle."

# Or load a saved compressed xFermat safetensors checkpoint in ~0.7s
xfermat run ./path-to-compressed-model --kv-bits 4 --prompt "Explain Fermat's principle."

# Verify runtime suite
pytest -q
```

- **Supply-Chain Transparency ([`SECURITY.md`](https://github.com/xFermat/xFermat/blob/main/SECURITY.md)):** Pure `py3-none-any` source Python + runtime-compiled Metal shaders (zero compiled `.dylib`/`.so` blobs, zero `pickle` checkpoint loading, zero telemetry).
- **Licensing ([`LICENSE`](https://github.com/xFermat/xFermat/blob/main/LICENSE) · [`NOTICE`](https://github.com/xFermat/xFermat/blob/main/NOTICE)):** The xFermat Open Inference Runtime is licensed under the **Apache License 2.0** (`€0`, free for personal, academic, and internal corporate evaluation and use at work). Proprietary **`xFermat Studio`** (`€19/mo` or `€149/yr` per Mac as `xFermat Studio Pro`), the offline compression compiler (`surgery`, `codebook`, `distill`, `speculative`), and **Private Document Appliance** deployments (`€4,900/yr` single office · `From €750/mo` multi-site fleet; prices excl. VAT) are commercial software of aopas software development and are not part of this repository — see [xfermat.com/pricing](https://xfermat.com/pricing).
