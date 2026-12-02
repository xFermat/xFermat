# Changelog

Release notes for the **xFermat (`fermat`)** Python package, custom Metal GPU kernels, LLM quantization surgery engine, and CLI.

---

## `v1.4.1` — 2026-12-02

**Sink-Fused `D=128` Split-K Speedups Over Apple SDPA (`1.52×–1.90×` Batched), `Qwen3-4B` `8K` `5/5` Passkey (`2.42 GiB < 2.48 GiB`), `Qwen2.5-1.5B` `32K` `+46%` (`30.63 t/s`) & Continuous `65K` WT2 `8.8060` (`-0.5451`)**

*(SemVer `PATCH` qualification per `AGENTS.md §2.7` Rule 1/4: optimizes existing KIVI Split-K Metal kernels, `reserve_blocks` / `chunked_prefill_with_cache` buffer footprints, and `v_bits=3` group sizing with **zero new public APIs and zero new mathematical/research primitives**; retains all 18 foundational research works unchanged.)*

- **`D=128` Split-K `half`-SRAM Kernel & Persistent Plan Cache (`src/fermat/kv_quant.py`, `tests/test_kivi_v15.py`, `benchmarks/v15_kivi_results.json`, `benchmarks/v141_rigorous_results.json`):**
  - Rewrote `fermat_kivi_gqa_stage1_v15_*` (`bfloat`/`half` `sh_q` + `half` shared SRAM) and single-warp barrier-free Stage-2 `fermat_kivi_reduce_res_v15_*` with cached `_decode_fast_plan` metadata and `deq+SDPA` `>=8K BH_kv<=2` prefill routing, flipping `D=128` `GQA-4` (`32/8`, `vb2_gs64`) ahead of Apple FP16 SDPA across `8K/16K/32K`: **`1.267× / 1.153× / 1.202×`** single and **`1.589× / 1.506× / 1.581×`** batched (`bf16`), **`1.160× / 1.237× / 1.336×`** single and **`1.554× / 1.788× / 1.683×`** batched (`fp16`), and up to **`1.553×` single / `1.900×` batched** at `32K` (`v15_kivi_results.json`, `0.2810 GiB`); `GQA-8` batched reaches **`1.029×–1.087×`** (`0.0146–0.0739 GiB`), `vb3_gs128` `GQA-4` hits **`1.035×–1.152×`** single / **`1.341×–1.398×`** batched (`cos >= 0.999994`), `sink=4` `16K–32K` KV updates run **`3.561×–4.385×`** (`31.69–59.74 ms`, `0.0683 GiB`), and warm `kivi_splitk` reload hits **`459.19×`** (`498.22 → 1.085 ± 0.065 ms`).
- **`Qwen3-4B-4bit` `8K` `5/5` Passkey Strictly `< 2.48 GiB` & Continuous `65K` WT2 (`benchmarks/v15_kivi_results.json`):**
  - Exact `reserve_blocks` sizing and tighter temporary lifecycle in `chunked_prefill_with_cache` resolve `v1.3`'s `2.5414 GiB` `Qwen3-4B` `8K` boundary: **`5/5` (`100%`) Passkey** at **`8,192` tokens** in **`2.4223 GiB`** peak GPU (`235.03 MB` KV, `29.84 ± 3.25 tok/s` pref, `8.77 ± 2.03 tok/s` dec; `vb3_vr` `depth=0.5` `1/1` @ `2.435 GiB`).
  - Continuous `65,536`-token `WikiText-2` evaluation (`Qwen2.5-3B` `hadamard_3bit`, `16 × 4,096` retained KV windows, `chunk=512`) with `v_bits=3, v_group_size=128` drops PPL **`-0.5451`** vs `v1.4` `vb2_gs64`: **`8.8060`** vs `9.3511` (`511.38 MB` KV, `2.4708 GiB` peak; disjoint-window `v1.4.0` baseline remains `10.8053`). `Qwen2.5-3B` `32K` `vb3_gs128` also achieves **`5/5` (`100%`) Passkey** inside **`2.2215 GiB`** (`256.53 MB` KV = `4.49×`, `56.45 ± 12.56 tok/s` pref; default `vb2_gs64` keeps `5/5` in `229.58 MB` = `5.02×` @ `14.54 t/s`).
- **Delta Verification & Multi-Family Live Context Runs (`benchmarks/v141_rigorous_results.json`, `< 2.50 GiB` peak):**
  - Uncontended `--delta` smoke verification (`4K` `Qwen2.5-1.5B` `498.46 tok/s` prefill / **`48.53 ± 0.40 tok/s`** sustained 64-tok decode, `23.55 MB` KV, `1.2639 GiB` pk, `GQA-4` `16K`/`32K` `1.520×`/`1.653×` batched) + verified multi-family sweep: `Qwen2.5-1.5B` holds **`5/5` Passkey across `4K`, `8K`, `16K`, and `32K` (`20/20`)**, accelerating **`32K` decode `+46.4%` (`20.92 → 30.63 ± 1.05 tok/s`, `178.56 MB` KV = `5.02×`, `1.5239 GiB` pk)** and `TinyLlama-1.1B` `32K` peak down to **`1.1829 GiB`** (`140.32 MB` KV = `5.02×`, `2K` `3/3` Passkey @ `1.0553 GiB`); `Qwen2.5-3B` `4K–16K` holds **`3/3`** at `1.9467–2.0831 GiB` (`19.70–20.88 tok/s` sustained warm batch vs `32.14–20.37` uncontended `v1.4.0` baseline); `Qwen2.5-0.5B` `4b` clocks **`143.89 vs 64.21 tok/s BF16 = 2.241×`** (`0.4177 vs 0.9991 GiB` = `2.39×` RAM cut; `v1.4.0` uncontended `159.9 vs 69.2 = 2.312×`).

---

## `v1.4.0` — 2026-12-01

**Unquantized Attention Sinks (`sink=4`), Variance Key Salience, Crest Clipping, Factored `Q·Ks`/`Q·Kb` Split-K (`2.03×–2.60×` Live `4K–16K`) & Full `5/5` (`100%`) `Qwen2.5-3B` `32K` Recall**

- **Attention Sinks, Variance Salience & Factored Split-K (`src/fermat/kv_quant.py`, `tests/test_kivi_v14.py`):**
  - Added native-precision attention-sink preservation (`sink_tokens=4` default in `make_kivi_prompt_cache`, routed via `k_sink`/`v_sink` in `QuantizedKVCache`/`FermatKIVICache` and fused into both Stage-2 Split-K reduction `_get_kivi_reduce_and_residual_kernel` and Flash-KIVI prefill kernels `_get_kivi_flash_prefill_kernel` / `_get_kivi_flash_simd_prefill_kernel`).
  - Upgraded Key channel promotion to `k_salient_metric="var"` (paired with `k_hi_crest_limit=6.5` crest-ratio clipping and configurable `v_group_size` / `v_bits`), preventing constant-offset rotary channels from displacing high-variance outlier channels or over-clipping sparse spikes.
  - Factored `Q*Ks` and `Q*Kb` dot products out of the inner 16-token Split-K loop once per `k_group_size` (`32`/`64`) inside `_get_kivi_gqa_decode_stage1_kernel` (`fermat_kivi_gqa_stage1_v14_*`), cutting repeated inner-loop address/bias math during long-context decode.
- **`5/5` (`100%`) `Qwen2.5-3B` `32K` Passkey & `-0.33` `65K` WikiText-2 PPL (`benchmarks/v14_kivi_salient_results.json`, `benchmarks/v14_rigorous_results.json`, `< 2.5 GiB` peak):**
  - **`Qwen2.5-3B` (`hadamard_3bit`, `32K`, `3.189 bpw`):** Fixes `v1.3`'s `depth=0.7` miss to achieve **`5/5` (`100%`) Passkey recall** across all 5 depths `[0.1..0.9]` in **`229.58 MB` KV (`5.02×` vs `1,152 MB` FP16)** while cutting peak GPU RAM `2.3916 →` **`2.2692 GiB`** and lifting sustained `32K` 64-tok decode **`+55.0%`** vs `v1.3` (`9.3773 →` **`14.5363 ± 1.8159 tok/s`**, `79.44 ± 26.57 tok/s` prefill).
  - **Fair `65K` (`65,520` evaluated tok) `WikiText-2` PPL (`Qwen2.5-3B`):** Drops **`-0.3308` PPL** vs `v1.3`: `11.1361 →` **`10.8053`** (`567.62 s`, **`2.1816 GiB`** peak vs `10.0352` FP16 ref @ `2.425 GiB`).
- **Live `4K–16K` End-to-End Speedups (`2.03×–2.60×` vs `v1.3.0`) & Multi-Family Rigorous Suite (`benchmarks/v14_rigorous_results.json`, `< 2.5 GiB` peak):**
  - **`Qwen2.5-3B` live sweep (`k_gs=64`, `sink=4`, `var`, `n=3`, `chunk=512`):** `4K` **`219.19 ± 32.22`** pref / **`32.14 ± 10.18 tok/s`** dec (`2.60×` vs `v1.3`'s `12.36`, `30.28 MB` KV, `2.0739 GiB` pk); `8K` **`169.37 ± 4.97`** pref / **`27.02 ± 0.95 tok/s`** dec (`2.53×` vs `10.69`, `58.76 MB` KV, `2.1021 GiB` pk); `16K` **`142.7 ± 14.0`** pref / **`20.37 ± 3.31 tok/s`** dec (`2.03×` vs `10.05`, `115.71 MB` KV, `2.1576 GiB` pk).
  - **`Qwen2.5-1.5B` (`hadamard_4bit`) & `TinyLlama-1.1B`:** `1.5B` `16K` **`255.44 ± 14.75`** pref / **`34.78 ± 3.34 tok/s`** dec (`2.07×` vs `16.78`, `90.0 MB` KV, `1.5247 GiB` pk); `1.5B` `32K` **`5/5` Passkey**, **`207.83`** pref / **`20.9212 ± 0.2531 tok/s`** dec (`178.56 MB` KV = `5.02×`, `1.5757 GiB` pk); `TinyLlama-1.1B` `32K` **`3/3` `2K` Passkey**, **`238.65`** pref / **`33.7713 ± 1.1165 tok/s`** dec (`140.32 MB` KV = `5.02×`, `1.3361 GiB` pk).
  - **`Qwen2.5-0.5B` `4b` vs `BF16` & Microkernels:** `0.5B` **`159.9 ± 4.46 tok/s`** (`0.4177 GiB` pk) vs **`69.17 ± 2.45 tok/s`** (`0.9991 GiB` pk) = **`2.312×` vs BF16** (`2.39×` smaller RAM); `16K–32K` `sink=4` KV updates **`2.799×–4.322×`** (`23.56–81.62 ms`, `0.0683 GiB` pk); `sink=4` Split-K `16K`/`32K` `0.769`/`1.214 ms` (`0.782×`/`0.749×` vs `0.601`/`0.909 ms` FP16 SDPA, `6.39 MB` KV) with **`301.46×`** persistent `kivi_splitk` reload (`420.24 → 1.394 ms`).

---

## `v1.3.0` — 2026-12-01

**Fused Metal K/V Block Quantize+Pack Prefill (`4.11×–5.10×`), Pre-Reserved Chunked Prefill, Live `4K–32K` & Multi-Family `65K` KIVI Scaling**

- **Fused Metal K/V Block Quantize+Pack & Pre-Reserved Chunked Prefill ([`src/fermat/kv_quant.py`](src/fermat/kv_quant.py), [`tests/test_kivi_v13.py`](tests/test_kivi_v13.py))**:
  - Added `_get_kivi_quant_pack_k_mixed_kernel` (unit-stride coalesced along `D <= 256` directly from un-transposed `(N_k_blk, k_gs, D)` blocks, handling both pure 2-bit and mixed 2/4-bit outlier promotion without `take_along_axis`/`put_along_axis` scatters) and `_get_kivi_quant_pack_v_kernel` (register-resident SIMDgroup 2-bit quantize+pack, `group_size=64`, `crest_limit=6.5`), delivering `>= 99.5%` exact packed-word parity against `_quant_opt_affine + _pack_bits_u32` and **`4.113×`** (`k_gs=32`: `123.01 ± 18.29 → 29.91 ± 5.14 ms`) / **`5.095×`** (`k_gs=64`: `161.27 ± 35.61 → 31.65 ± 0.70 ms`) speedup on `16K` (`32 × 512`) KV updates (`3.119×–4.392×` across `16K–32K` in `v13_rigorous_results.json` at `0.0703 GiB` peak).
  - Added `QuantizedKVCache.reserve_blocks` / `FermatKIVICache.reserve_blocks`, bounded geometric capacity growth in `_grow_block_capacity` (preserving `+block_step` tail growth for decode past `cap_blocks >= 64`), and chunk-0 pre-reservation in `chunked_prefill_with_cache` (eliminating `O(N^2)` buffer concatenation copies), lifting live `Qwen2.5-3B` `4K` (`chunk=512`) warm prefill to **`245.45 tok/s`** (`16.688 s`, `2.1907 GiB` peak GPU) while preserving `kivi_splitk` persistence (`608.27 → 1.205 ms` = **`504.79×`** warm reload).
- **Rigorous End-to-End `0.5B` + `4K–32K` Context Sweeps ([`benchmarks/v13_rigorous_results.json`](benchmarks/v13_rigorous_results.json), `< 2.5 GiB` peak GPU)**:
  - **`Qwen2.5-0.5B-Instruct` `hadamard_4bit` vs `BF16` (`128` tok ABBA `n=5`):** **`160.63 ± 16.23 tok/s`** (`0.4177 GiB` pk, `0.3224 GiB` weights) vs **`73.44 ± 7.14 tok/s`** (`0.9991 GiB` pk) = **`2.187×` speedup** (`2.39×` smaller RAM).
  - **Live `Qwen2.5-3B` (`hadamard_3bit`, `k_gs=64`, `n=3` `chunk=512`):** `4K` **`97.24 ± 17.21` pref / `12.36 ± 3.37 t/s` dec** (`28.48 MB` KV, `2.1963 GiB`), `8K` **`84.87 ± 3.51` pref / `10.69 ± 2.74 t/s` dec** (`56.95 MB` KV, `2.2245 GiB`), `16K` **`65.91 ± 1.12` pref / `10.05 ± 0.68 t/s` dec** (`113.91 MB` KV, `2.2800 GiB`).
  - **Live `Qwen2.5-1.5B` (`hadamard_4bit`, `k_gs=64`, `n=3`):** `16K` **`119.96 ± 2.91` pref / `16.78 ± 3.96 t/s` dec** (`88.59 MB` KV = `5.06×` leaner, **`1.5330 GiB` pk**); `32K` **`83.67 ± 4.36` pref / `16.97 ± 4.99 t/s` dec** (`+44.1%` vs `11.78` `k_gs=32`, **`5/5` Passkey**, `178.56 MB` KV, `1.6198 GiB` pk).
- **Calibrated `Qwen2.5-3B` `65K` WikiText-2 PPL & Multi-Family Long-Context Boundaries ([`benchmarks/v13_kivi_multifamily_32k_results.json`](benchmarks/v13_kivi_multifamily_32k_results.json), `< 2.5 GiB` peak GPU)**:
  - **Fair `65,536`-Token WikiText-2 PPL (`Qwen2.5-3B` `hadamard_3bit`, `16 × 4,096` windows, `65,520` evaluated tokens, `chunk=256`):** `FP16 KV Ref` = **`10.0352`** (`687.08 s`, `2.425 GiB`), `KIVI 3.414 bpw (k_gs=32)` = **`11.0529`** (`716.25 s`, `2.2327 GiB`), and `KIVI 3.164 bpw (k_gs=64)` = **`11.1361`** (`565.38 s`, **`+26.7%` faster eval** vs `k_gs=32` at `+0.0832` PPL, `2.2297 GiB`).
  - **Multi-Family `32K` / `6K` Split-K Coverage (`< 2.5 GiB` peak):** `Qwen2.5-3B` `32K` (`[0.1..0.9]`) scores **`4/5` (80%) Passkey** at `k_gs=64` (`229.58 MB` `5.02×`, `60.83 t/s` pref, `9.38 t/s` dec, `2.3916 GiB`, `depth=0.70` queued for `v1.4-M1`) vs `3/5` (`60%`) at `k_gs=32` (`247.55 MB`, `14.30 t/s` dec); `TinyLlama-1.1B` (`D=64`, `hadamard_4bit`) hits **`3/3` `2K` Passkey** and **`28.36 ± 1.37 t/s`** (`k_gs=32`, `150.22 MB`, `4.69×`) / **`139.22 MB` (`5.06×`)** (`k_gs=64`, `20.09 t/s`, `1.3361 GiB`) at `32K`; `Qwen3-4B-4bit` (`D=128`, `QK-norm`, `6K` `chunk=32`) hits **`1/1` Passkey (`"47013"`)** at **`9.21 t/s`** (`k_gs=32`, `2.4815 GiB`) / `8.41 t/s` (`k_gs=64`, `170.86 MB`, `2.4673 GiB`), with `8K` hitting the `2.5414 GiB` `8 GB` hardware boundary.

---

## `v1.2.0` — 2026-11-30

**Autotuned `16K–32K` Split-K KIVI GQA Decode + `float` SRAM `bfloat16` Kernels + `k_gs=64` Sustained `32K` Speedup**

- **Long-Context (`16K–32K`) Split-K KIVI Metal Kernel Optimization & Persistent Autotuning ([`src/fermat/kv_quant.py`](src/fermat/kv_quant.py), [`src/fermat/engine.py`](src/fermat/engine.py), [`tests/test_kivi_v12.py`](tests/test_kivi_v12.py))**:
  - Upgraded `_get_kivi_gqa_decode_stage1_kernel(..., dtype_tag)` to keep `sh_q`, `sh_ks`, `sh_kb` in threadgroup `float` SRAM (`bfloat4` loads for `bf16`/`fp32`, eliminating inner-loop `vec<T,4>` `bfloat16` conversions while preserving native `half`/`half4` on `fp16`), upgraded `_get_kivi_reduce_and_residual_kernel` to single-pass online softmax with native vectorized loads, and eliminated `.transpose(0, 2, 1, 3)` overhead in `_kivi_call` when `B == 1 and L == 1`.
  - Added ABBA Split-K autotuning (`8, 16, 24, 32, 48, 64`, plus `96` at `n_blocks >= 192`; `>= 10%` speedup hysteresis over `default_splits`, skipped for `n_blocks < 48`) to `QuantizedKVCache.decode_attention` / `FermatKIVICache.decode_attention`, keyed by `(chip, BH_kv, gqa_ratio_or_neg_bhq, D, bits, k_group_size, top_c, block_bucket, dt_tag)`.
  - Wired `"kivi_splitk"` persistence into `FermatEngine` (`~/.fermat/autotune_cache.json`, `kivi_splitk_cache_stats()`, `clear_autotune_cache()`, `FERMAT_TESTING=1` isolated) while preserving all 5 keys of `autotune_cache_stats()`.
- **Microbenchmarks & Sustained `32K` Multi-Token Live Benchmarks ([`benchmarks/v12_kivi_32k_decode_results.json`](benchmarks/v12_kivi_32k_decode_results.json), `< 2.5 GB` peak GPU)**:
  - **Split-K Microbenchmarks (`54` rows across `D=128` `Hq=12,16` `bf16/fp16` + `D=64` `Hq=14/2, 32/4` `bf16` at `8K/16K/32K`, `< 0.93 GB` peak):**
    - `bf16` `D=128` `32K` kernel latency dropped from `5.532 ms` (pre-`v1.2` `vec<T,4>`) down to `0.772–0.933 ms` (`1.202×–1.231×` over fixed `sp=32`, up to **`1.088×` faster than Apple SDPA** on `Hq=16 4b k_gs=64`: `0.772 ms` vs `0.840 ms`).
    - `fp16` `D=128`: up to **`1.764×`** vs fixed32 (`Hq=16 16K 2b k_gs=64`, `sp=64`, `1.325 → 0.751 ms`), **`1.579×`** (`16K 2b k_gs=32`), and **`1.254×`** (`32K 2b k_gs=64`, `sp=96`, `1.092 → 0.871 ms`, matching SDPA `0.869 ms`).
    - `D=64` `bf16`: up to **`1.608×` faster than SDPA** (`Hq=32/4 16K 4b k_gs=64`, `0.527 ms` vs `0.848 ms`) and **`1.387×`** vs fixed32 (`Hq=14/2 8K 2b k_gs=32`, `0.575 ms`, `1.424×` faster than SDPA).
  - **Live `32,768`-Token Sustained `64`-Token Decode (`chunk_size=512`, `3` post-warmup trials):**
    - `Qwen/Qwen2.5-3B-Instruct` (`hadamard_3bit`, `1.4389 GB` weights, `2.026 GB` peak GPU): `k_gs=64` (`3.164 bpw`, `227.81 MB` KV) delivers **`15.1048 ± 0.7682 tok/s`** vs **`6.8033 ± 4.6049 tok/s`** at `k_gs=32` (`245.81 MB` KV) = **`2.22×` faster sustained `32K` decode** (`92.81 tok/s` prefill, Passkey `1/1` at `depth=0.5`).
    - `Qwen/Qwen2.5-1.5B-Instruct` (`hadamard_4bit`, `0.9181 GB` weights, `1.5739 GB` peak GPU): `k_gs=64` (`3.164 bpw`, `177.19 MB` KV) reaches **`21.8971 ± 5.4042 tok/s`** vs **`17.6718 ± 0.738 tok/s`** at `k_gs=32` (`191.19 MB` KV, **`+23.9%`**) while preserving **`5/5` (`100%`) Passkey recall** across all 5 canonical depths.

---

## `v1.1.0` — 2026-11-30

### Highlights
- **Speculative-Verify `M=5..8` & `bfloat16` Register-GEMV Autotuning (`structured.py`, `engine.py`):** Extended `FermatRegisterQuantLinear` dispatch (`10%` hysteresis + `register_quantized_matmul`) across `M=5..8` batch sizes and `bfloat16` inputs (`bfloat4` SIMD vectorization up to `1.318×`, `reg_sg2` up to `1.196×` on `online_r4 3b M=5` / `1.190× reg_sg4` and `1.168× scalar 3b M=5 8960->1536`).
- **Live End-to-End `M=5` & `0.5B` Runtime Rigorous Re-Verification (`benchmarks/v11_rigorous_results.json`):**
  - `Qwen2.5-3B` scalar `3b` `M=5`: **`68.34 ± 1.08 ms -> 63.22 ± 0.62 ms`** (**`1.081×`**, `greedy_parity=True`, `1.5583 GB` peak; full `v11_specverify` harness `159.32 -> 149.71 ms` [`1.064×`], `1.6395 GB`).
  - `Qwen2.5-1.5B` scalar `3b` `M=5`: **`35.43 ± 0.40 ms -> 32.97 ± 0.29 ms`** (**`1.074×`**, `greedy_parity=True`, `0.8362 GB` peak; `v11_specverify` `35.89 -> 33.11 ms` [`1.084×`] lifting `K=4` speculative generation `41.57 -> 46.67 tok/s`, `1.0007 GB`), plus `online_r4 3b M=5` `41.41 -> 39.28 ms` (`1.054×`, `1.340 GB`).
  - `Qwen2.5-0.5B` `hadamard_4bit` vs `BF16`: **`169.0 ± 2.41 tok/s`** (`0.4187 GB`) vs **`80.7 ± 1.06 tok/s`** (`0.9956 GB`) = **`2.094×` vs BF16**.
- **Calibrated `Qwen2.5-3B` 3-Bit `32K` Long-Context Recovery (`kv_quant.py`, `benchmarks/v11_32k_calib_results.json`):** Disjoint-calibrated `Qwen2.5-3B` `hadamard_3bit` (`16,384` `downstream_samples_v07.json` tokens, `1.4389 GB` weights) holds **`5/5 (100%)` Passkey recall at `32,768` tokens** in **`245.81 MB` KV** (**`4.69×` leaner** vs `1,152 MB` FP16, `k_gs=32`, `chunk=512`) inside **`2.0187 GB` peak inference GPU RAM** (`50.30 ± 8.73 tok/s` prefill).

### `v1.1-M2` (On `v1.0.0`) — 2026-11-30

**Streamed-Calibrated `Qwen2.5-3B` 3-Bit `32K` Long-Context Recovery & `bfloat16` GEMV Vectorization**

- **Calibrated `Qwen2.5-3B` 3-Bit `32,768`-Token Passkey Recovery ([`benchmarks/v11_32k_calib_results.json`](benchmarks/v11_32k_calib_results.json), [`tests/test_kivi_v11.py`](tests/test_kivi_v11.py))**:
  - Compressed `Qwen/Qwen2.5-3B-Instruct` via streamed Clip-GPTQ (`method="hadamard_3bit"`, `16,384` disjoint NLP tokens in `16×1024` blocks from `downstream_samples_v07.json`, `damp=0.05`, `embed_bits=8`, `fold_r1=True`, `fold_r2=True`, `online_r4=True`, `lazy_weights=True`, `1.4389 GB` saved weights / `3.50` linear bpw; offline compression took `2251.64 s` at `3.1589 GB` compression peak).
  - Reloaded cleanly and evaluated `32,768`-token Passkey recall across all 5 canonical depths `[0.10, 0.30, 0.50, 0.70, 0.90]` with chat template, `chunk_size=512`, and SIMD Flash-KIVI (`kv_bits=2, k_group_size=32, k_outlier_ratio=0.625`, `245.81 MB` KV cache):
    - **Uncalibrated `3B` 3-bit RTN (`v0.9-M2`):** `0/1` Passkey (repetition degeneration, `2.326 GB` peak).
    - **Streamed-calibrated `3B` `hadamard_3bit` (`v1.1-M2`):** **`5/5` (100%)** exact 5-digit Passkey recall (`37923`, `26746`, `47013`, `93118`, `82991`, `0` extra tokens before `<|im_end|>`) at **`2.0187 GB`** peak inference GPU RAM (`< 2.5 GB` budget, `50.30 ± 8.73 tok/s` prefill, `1.77 ± 5.45 tok/s` short-stop decode).
- **`bfloat16` Register GEMV Native `bfloat4` Vectorization ([`src/fermat/structured.py`](src/fermat/structured.py), [`tests/test_kivi_v11.py`](tests/test_kivi_v11.py))**:
  - Replaced `vec<T, 4>` scalar unpacking in `_emit_x_loads_global` with native Metal `bfloat4` loads + vectorized `float4` tree-sums on `mx.bfloat16` (and native `float4` on `mx.float32`), keyed by `dtype_tag` in `_REG_GEMV_KERNEL_CACHE`.
  - Across `24` `bfloat16` ABBA `5×20` microbenchmarks (`2/3-bit`, `M=1,2,4,5`, `1536->8960`, `2048->11008`, `11008->2048`), vectorized kernels match native precision (`cosine = 1.0`, `max_err <= 0.003906`) with peak un-gated wins up to `1.318×` (`3b M=5 1536->8960`, `reg_sg4`), while MLX native `bfloat16` `qmv`/`qmm` remains within the 10% hysteresis margin on **23/24** shapes (autotuner retains `native` cleanly without `M=1` regressions, picking `reg_sg4` on `3b M=4 1536->8960`).

---

## `v1.1-M1` (In Progress on `v1.0.0`) — 2026-11-30

**Batched `M=5..8` Speculative-Verify Register GEMV & Online-R4 Microkernels**

- **4-Row Register-Tiled `M=5..8` Metal GEMV & Fused Online-R4 Dispatch ([`src/fermat/structured.py`](src/fermat/structured.py), [`src/fermat/engine.py`](src/fermat/engine.py), [`tests/test_quant_v11.py`](tests/test_quant_v11.py), [`benchmarks/v11_specverify_results.json`](benchmarks/v11_specverify_results.json))**:
  - Extended `_get_register_quant_gemv_kernel`, `_get_fused_r4_register_gemv_kernel`, `register_quantized_matmul`, `FermatRegisterQuantLinear`, and `HadamardQuantLinear` cleanly from `M=1..4` to **`M=1..8`** using 4-row activation sub-tiling inside weight-loaded register blocks (`_emit_x_loads_global` + `_build_16w_dot_body(..., m_range=...)`, halving live `half4`/`float4` registers at `M=5..8` while preserving FP32 `qs`/`xsum` intra-group accumulation and `cos >= 0.9999`).
  - Updated `_deserialize_quant_key` in `src/fermat/engine.py` (`1 <= m_rows <= 8`) so persisted `M=5..8` shape autotune winners reload from `~/.fermat/autotune_cache.json` with zero re-probing.
  - **Shape microbenchmarks (`float16`, interleaved ABBA `median ± IQR`):** At `M=5` (`K=4` speculative verification batch), autotuned register GEMV wins **`1.196×`** on online-R4 3-bit `(1536→8960)` (`1.4627 → 1.2234 ms`, `reg_sg2`), **`1.190×`** on `(8960→1536)` (`reg_sg4`), **`1.159×`** / **`1.150×`** on scalar 3-bit `(1536→8960)` / `(8960→1536)`, **`1.085×`** on R4 3-bit `(11008→2048)`, and **`1.086×`** on R4 2-bit `(1536→8960)` (`cos = 1.000000`, `max_err <= 0.007812`). At `M=8`, MLX native `qmm` reaches near-peak tiled MMA throughput (`0.97×–1.02×`) and the 10% hysteresis autotuner cleanly retains `native` on 18/20 `M=8` shapes without regression.
  - **Live `M=5` forward & dual-model `K=4` speculative re-benchmark (`< 1.65 GB` peak GPU):** `M=5` batched forward speeds up on `Qwen2.5-1.5B` scalar 3b (`35.89 → 33.11 ms`, **`1.084×`**, `1.001 GB`), `Qwen2.5-1.5B` R4 3b (`41.41 → 39.28 ms`, **`1.054×`**, `1.340 GB`), and `Qwen2.5-3B` scalar 3b (`159.32 → 149.71 ms`, **`1.064×`**, `1.640 GB`, `greedy_parity=True`); end-to-end `0.5B_4b + 1.5B_scalar_3b` `K=4` dual speculative lifts from `41.57 → 46.67 tok/s` (`+12.3%`, `37.5%` accept), while overall dual-model `0.5B→1.5B/3B` still trails direct `M=1` (`77.22` / `20.99 tok/s`) on low-acceptance prompts.

---

## `v1.0.0` — 2026-11-30

**Persistent Hardware-Keyed Shape Autotuner Cache, Multi-Family HF & Mistral Sliding-Window Verification, and Production Engine Cut**

- **`v1.0-M1` Persistent Shape Autotuner Cache ([`src/fermat/engine.py`](src/fermat/engine.py), [`tests/test_engine_v10.py`](tests/test_engine_v10.py))**:
  - Persists `FermatEngine` shape autotuner winners (`_real_autotune_cache`, `_complex_autotune_cache`, `_fp64_autotune_cache`, `_quant_gemv_autotune_cache`) to atomic JSON (`tempfile` + `os.replace`, default `~/.fermat/autotune_cache.json`, configurable via `FermatEngine(..., cache_path=...)` or `FERMAT_AUTOTUNE_CACHE`), keyed by `(chip_name, mlx_version, fermat_version)` with canonical `mx.Dtype` serialization (`float16`, `bfloat16`, `float32`).
  - Added `FERMAT_TESTING=1` test-suite isolation (skips `~/.fermat/autotune_cache.json` unless `cache_path` or `FERMAT_AUTOTUNE_CACHE` is explicitly set), corrupt/unreadable JSON resilience, `save_autotune_cache()`, `load_autotune_cache()`, `clear_autotune_cache()`, and `autotune_cache_stats()`.
  - Eliminates first-run micro-probe overhead across fresh processes (`675.91 ± 43.16 ms` cold first call across three `2048/5504` R4 3-bit shapes $\rightarrow$ **`1.10 ± 0.05 ms`** warm reload + call, **`614.13×`** faster startup, `0` re-probes, `0.284 GB` peak GPU).
- **Multi-Family Hugging Face & Mistral Sliding-Window Verification ([`src/fermat/speculative.py`](src/fermat/speculative.py), [`tests/test_engine_v10.py`](tests/test_engine_v10.py), [`benchmarks/v10_multifamily_results.json`](benchmarks/v10_multifamily_results.json), [`benchmarks/v10_rigorous_results.json`](benchmarks/v10_rigorous_results.json))**:
  - Hardened `_infer_backbone` (`language_model` fallback for Mistral3 wrappers) and layer-level `use_sliding` / `sliding_window` mask dispatch in `speculative.py`, verifying `make_kivi_prompt_cache`, `chunked_prefill_with_cache`, `compress_pretrained_model`, and `speculative_generate` across Qwen2.5, Qwen3 (QK-norm), Llama (`TinyLlama-1.1B` GQA), and Mistral sliding-window (`sliding_window < L_prompt`) configurations.
  - Rigorous uncontended `v1.0.0` verification (`benchmarks/v10_rigorous_results.json`, all `< 2.5 GB` peak GPU): `832.25 ± 31.20 ms → 7.78 ± 8.33 ms` 4-shape cold/warm persistent autotune (**`106.97×`**, `0` warm reprobes, `0.305 GB`, alongside `614.13×` on `v10_multifamily_results.json`); `Qwen2.5-0.5B` KIVI-2b (`52.48 ± 2.93 t/s`, `1.111 GB`), `TinyLlama-1.1B` KIVI-4b (`36.40 ± 0.87 t/s`, `0.9990` cos, `2.292 GB`), `Qwen3-4B-4bit` KIVI-4b (`21.53 ± 2.44 t/s`, `0.9990` cos, `2.479 GB`), synthetic Mistral SWA (`303.90`/`318.71 t/s`, `0.239 GB`); plus flagship `Qwen2.5-0.5B` 4b vs BF16 (`139.15 ± 23.63` vs `65.48 ± 8.46 t/s`, **`2.125×`**, `0.419 GB`), `Qwen2.5-3B` scalar 3b `M=4` (**`1.187×`**, `53.98 ms`, `1.583 GB`), and `Qwen2.5-1.5B` 4b `32K` Flash-KIVI (**`5/5` Passkey**, `191.32 MB` KV = `4.68×`, `123.65 t/s` prefill, `18.85 ± 0.51 t/s` decode, `1.637 GB`).

---

## `v0.9.0` — 2026-11-30

**Fused Metal 2/3-Bit & R4 Register GEMV Microkernels, Zero-Materialization SIMD Flash-KIVI `32K` Chunked Prefill, and Hybrid SSD-Attention Scaling**

- **`v0.9-M1` Fused Metal 2/3-Bit & R4 Register GEMV Microkernels with `FermatEngine` Autotuning ([`src/fermat/structured.py`](src/fermat/structured.py), [`src/fermat/engine.py`](src/fermat/engine.py), [`benchmarks/v09_rigorous_results.json`](benchmarks/v09_rigorous_results.json), [`tests/test_quant_v09.py`](tests/test_quant_v09.py))**:
  - Added custom `mx.fast.metal_kernel` register-unpacking 2-bit and 3-bit (`group_size=64`) GEMV microkernels for `M=1..4` (`_get_register_quant_gemv_kernel`, `_get_fused_r4_register_gemv_kernel`) with FP32 intra-group accumulation (`qs`, `xsum`), `half4` native ALU loads (`float16`), and zero-barrier SIMD reductions.
  - Added `register_quantized_matmul`, `FermatRegisterQuantLinear`, `FermatEngine.quantized_matmul`, and `FermatEngine.optimize_quantized_model` using interleaved ABBA paired autotuning with 10% hysteresis (`15%` margin at unfused `M=1`) so MLX native `qmv`/`qmm` never regresses (`max_err <= 0.003906` / `cos = 1.0` on `float16`).
  - Verified rigorous 7-trial ABBA shape speedups (`float16`, `1.116 GB` peak GPU): `(11008→2048)` 3-bit `M=2` **`1.401×`** (`0.9966 → 0.7112 ms`), `M=4` **`1.217×`** (`0.7959 → 0.6539 ms`), `(2048→11008)` 3-bit `M=4` **`1.275×`** (`1.0597 → 0.8313 ms`), `(8960→1536)` 3-bit `M=4` **`1.212×`**, `(3584→18944)` 3-bit `M=4` **`1.175×`**, and fused online-R4 `M=4` `(8960→1536)` **`1.188×`** / `(1536→8960)` **`1.186×`** / `(3584→18944)` **`1.170×`**.
  - Live compressed LLM `M=4` forward speedups (`< 1.59 GB` peak GPU, `greedy_parity=True` across 48 tokens): `Qwen2.5-3B` scalar 3b **`1.193×`** (`63.67 → 53.36 ms`, `48`-tok E2E `28.46 → 33.22 tok/s`, `1.583 GB`), `Qwen2.5-1.5B` `HadamardQuantLinear` online-R4 3b **`1.147×`** (`0.868 GB`), `Qwen2.5-1.5B` scalar 3b **`1.139×`** (`0.867 GB`), `Qwen2.5-1.5B` `mixed_2_3bit` **`1.126×`** (`50.53 → 57.57 tok/s`, `0.729 GB`), and `Qwen2.5-0.5B` `hadamard_4bit` **`180.64 ± 10.82 tok/s`** vs `76.91 ± 0.97` BF16 (**`2.349×`**, `0.419 GB` peak).
  - Moved differentiable `_cayley_from_skew` / `cayley_orthogonal` out of runtime `structured.py` into private `surgery.py` per IP boundary policy, and resolved Core `#91` P1/P2 findings in `speculative.py`.

- **`v0.9-M2` Zero-Materialization SIMD Flash-KIVI `32K` Chunked Prefill & Hybrid Scaling ([`src/fermat/kv_quant.py`](src/fermat/kv_quant.py), [`src/fermat/model.py`](src/fermat/model.py), [`src/fermat/speculative.py`](src/fermat/speculative.py), [`src/fermat/cli.py`](src/fermat/cli.py), [`benchmarks/v09_rigorous_results.json`](benchmarks/v09_rigorous_results.json), [`tests/test_kivi_v09.py`](tests/test_kivi_v09.py))**:
  - Implemented `_get_kivi_flash_simd_prefill_kernel` (`simdgroup_half8x8` tensor core `BQ=32, BK=32` Flash-KIVI prefill for `L_q >= 8`, `float16`/`bfloat16`) and `_get_kivi_flash_prefill_kernel` (`BQ=4`, `1 < L_q < 8` / `float32`) directly over packed `uint32` KIVI blocks + residual tails, eliminating full-sequence FP16 KV materialization during chunked prefill (`chunked_prefill_with_cache(..., chunk_size=512)` + `--prefill-chunk-size 512`).
  - **`8K` Single-Shot vs. Chunked Ablation (`Qwen2.5-1.5B` 3-bit, `v09_rigorous_results.json`):** Single-shot FP16 KV spikes to **`4.611 GB`** (`597.2 tok/s`, `v0.9-M2`); `chunk=512` FP16 cuts peak to **`1.7935 GB`** (`644.74 tok/s`, `224.0 MB` KV); `chunk=512` SIMD Flash-KIVI cuts peak **`3.00×`** down to **`1.5360 GB`** (`44.3 MB` KV at `3.164 bpw` / `353.10 tok/s`, or `47.8 MB` at `3.414 bpw` / `274.71 tok/s`).
  - **Live `32,768`-Token Passkey & Sustained Decode (`chunk_size=512`, `k_group_size=32`, `k_outlier_ratio=0.625`, `3.416 bpw` KV):**
    - `Qwen2.5-1.5B-Instruct` calibrated `hadamard_4bit` (chat template): **`5/5` (100%)** Passkey recall across `[0.10, 0.30, 0.50, 0.70, 0.90]` depths (`29470`, `54364`, `55951`, `21121`, `18170`) at **`1.6372 GB`** peak GPU RAM (`191.32 MB` KV vs `896 MB` FP16 = **`4.68×` cut**, `105.75 ± 25.05 tok/s` prefill, **`26.81 ± 1.01 tok/s`** sustained `32K` decode / `13.45 ± 1.71 tok/s` short-stop).
    - `Qwen2.5-1.5B-Instruct` uncalibrated 3-bit RTN: honest `0/5` Passkey (repetition degeneration at `32K`) in **`1.5361 GB`** (`191.62 MB` KV, `129.24` prefill / `14.49 ± 2.94` sustained decode).
    - `mlx-community/Qwen3-4B-4bit`: `1/1` Passkey recall at `8K` (`32.5` pref / `2.9` dec, `248.5 MB` KV) at **`2.825 GB`** peak GPU RAM (`> 2.5 GB` budget due to `2.1 GB` static 4-bit weights).
    - `FermatModel` 3:1 Hybrid SSD+Flash (`8` layers, `32K + 16`): **`0.1159 GB`** peak GPU RAM with KIVI `3.16b` (`1,569.91 tok/s`), **`0.1609 GB`** KIVI `4b` (`1,791.98 tok/s`), vs `0.3820 GB` FP16 KV.

---

## `v0.8.0` — 2026-11-30

**Fused `D=128` SIMDgroup KIVI GQA Kernels, Learned Cayley R1 + Blockwise STE QAT, Lossless Speculative & Self-Speculative Decoding, and Core Audit #83 / #87 Hardening**

- **`v0.8-M1` Fused `D=128` SIMDgroup Mixed-KIVI GQA Decode Kernel ([`src/fermat/kv_quant.py`](src/fermat/kv_quant.py), [`benchmarks/v08_rigorous_results.json`](benchmarks/v08_rigorous_results.json), [`tests/test_kivi_v08.py`](tests/test_kivi_v08.py))**:
  - Upgraded `QuantizedKVCache` GQA decode with vectorized `float4` loads, SIMDgroup `simd_sum` reductions, and tight residual accumulation (`1.73×–2.30×` faster than `v0.7` on `G=6, D=128` and `1.46×–2.03×` on `G=7, D=64`):
    - `G=6, D=128, L=4096`: Mixed `3.16b` `0.1627 → 0.0940 ms` (`1.73×` vs `v0.7`, `1.20×` vs SDPA `0.1124 ms`); `4-bit` `0.0879 ms` (`1.28×` vs SDPA).
    - `G=6, D=128, L=8192`: Mixed `3.16b` `0.2686 → 0.1396 ms` (`1.92×` vs `v0.7`, `1.02×` vs SDPA `0.1422 ms`); `4-bit` `0.1242 ms` (`1.14×` vs SDPA).
    - `G=6, D=128, L=16384`: Mixed `3.16b` `0.5421 → 0.2359 ms` (**`2.30×` vs `v0.7`**, `1.10×` vs SDPA `0.2587 ms`); `4-bit` `0.1997 ms` (`1.30×` vs SDPA).
    - `G=7, D=64, L=16384`: Mixed `3.16b` `0.3628 → 0.1785 ms` (`2.03×` vs `v0.7`, `1.23×` vs SDPA `0.2189 ms`); `4-bit` `0.1505 ms` (`1.45×` vs SDPA).
    - Live `Qwen2.5-1.5B-Instruct` `16K` (`4K–16K`): `16K` Mixed `3.16b` decode jumps **`+52.5%` vs `v0.7`** (`18.13 → 27.64 ± 0.58 tok/s`) and **`+20.1%` vs uncompressed FP16 KV (`23.02 ± 5.43 tok/s`)**, while holding **`5/5` (`100%`) Passkey** recall at `88.59 MB` (`5.06×` cut vs `448.0 MB`, `1,561.3 MB` peak); `8K` Mixed rises `29.81 → 33.77 tok/s` (`1.133×`); `0.5B` `8K` rises `63.37 → 73.42 tok/s` (`1.159×`).

- **`v0.8-M2` Learned Cayley R1 Rotation + Memory-Bounded Blockwise STE QAT & Audit #87 Remediation ([`src/fermat/structured.py`](src/fermat/structured.py), [`src/fermat/surgery.py`](src/fermat/surgery.py), [`tests/test_quant_v08.py`](tests/test_quant_v08.py))**:
  - Added `optimize_cayley_r1` (block-diagonal skew-symmetric Cayley orthogonal rotation tuning `R1 = R_H @ Q`) and `finetune_ste_qat_blocks` (memory-bounded blockwise STE QAT over latent codes, scales/biases/centroids, and `RMSNorm`s with monotonic MSE rollback safety).
  - Remediated Audit #87 P0/P1/P2 findings: `_STEVQ4LinearProxy` cleanly slices `(256, 4)` antipodal codebooks (`cb_half = target.codebook[:128]`), locks row 0 & row 128 to zero when `vq_zero_entry=True`, exports `[cb_half, -cb_half]` (`256, 4`) with `uint8` indices `< 256` and Metal GEMV parity, restores `orig_norms` when `best_snap is None`, and releases temporary proxy/optimizer state before `mx.clear_cache()`.
  - Verified on full WikiText-2 test corpus (`301,680` tokens on `0.5B`, `65,504` on `1.5B`) & held-out KL:
    - `0.5B vptq_2bit_cayley_qat` (`2.26/3.98 bpw`, `237.7 MB`, `1709.6 MB` peak): **`93.0 ± 5.9 tok/s`** (`+25.0%` vs `74.4 t/s` `v0.7`), `0.64 s` reload, `29.36` full-WT2 PPL, `1.604` KL (`ARC-C 25%`; `-36.1%` on `8K` slice `63.80 → 40.74`).
    - `0.5B mixed_2_3bit_cayley_qat` (`2.65/4.26 bpw`, `254.4 MB`, `1709.6 MB` peak): **`35.05` full-WT2 PPL** (`-14.8%` vs `41.16` `v0.7`), `2.121` KL (`-12.7%`), `ARC-C 29%` (`+6 pts`), `122.2 tok/s`.
    - `0.5B hadamard_3bit_cayley_qat` (`3.50/4.88 bpw`, `290.7 MB`): **`17.59` full-WT2 PPL** (`-2.2%` vs `17.99` `v0.7`, `-24.4%` vs `23.27` AWQ), `0.554` KL (`-8.5%`), `129.9 tok/s`.
    - `0.5B hadamard_4bit_cayley_qat`: `15.18` full-WT2 PPL (`0.150` KL, `PIQA 77%`, `HellaSwag 58%`); `hadamard_4bit_ste_qat`: `15.20` WT2, `0.148` KL, `166.9 tok/s`, `0.55 s` reload.
    - `1.5B mixed_2_3bit_cayley_qat` (`660.1 MB`, `4.46×`): **`18.85` WT2 PPL** (`-7.0%` vs `20.27`), **`1.825` KL** (`-27.0%`), **`66.9 tok/s`** (`+14.8%`); `1.5B hadamard_3bit_cayley_qat` (`792.9 MB`): `11.55` WT2 (`ARC-C 40%`, `+4 pts`), **`75.3 tok/s`** (`+39.5%` vs `54.0 tok/s`).

- **Core Audit #83 Hardening & SWA Masking ([`src/fermat/kv_quant.py`](src/fermat/kv_quant.py), [`src/fermat/surgery.py`](src/fermat/surgery.py), [`tests/test_kivi_v08.py`](tests/test_kivi_v08.py))**:
  - Enforced `float4` `sh_qs_o_buf` alignment in `_get_kivi_decode_stage1_kernel`, `simdgroup_barrier(mem_flags::mem_threadgroup)` on `sh_warp_u`, `causal=(L_q > 1)` bottom-right causal masking and `H_q % H_kv == 0` validation in `QuantizedKVCache.decode_attention`, `window_size` SWA handling in `FermatKIVICache.make_mask` (`N == 1` & multi-token) plus fused-decode bypass when `offset >= window_size`, streamed chunk views (`_HiddenChunkView`), explicit identity-Hessian VQ4 fallback for uncalibrated `vptq_2bit`, and `B=2` / `float32` KIVI GQA parity tests.

- **`v0.8-M3` Lossless Speculative & Self-Speculative Decoding ([`src/fermat/speculative.py`](src/fermat/speculative.py), [`src/fermat/model.py`](src/fermat/model.py), [`src/fermat/cli.py`](src/fermat/cli.py), [`tests/test_speculative_v08.py`](tests/test_speculative_v08.py))**:
  - Implemented `O(1)` / block-boundary KV rollback (`is_trimmable()`, `trim()`, `rewind()`, `truncate()`) across `PreallocatedKVCache`, `QuantizedKVCache`, and `FermatKIVICache`.
  - Added `speculative_generate` / `speculative_decode_tokens` and `xfermat run --speculative [--draft-model ...] [--draft-steps K] [--self-draft-layers N]` with `mx.async_eval` draft pipelining, `wired_limit`, exact greedy verification, and Leviathan/Chen stochastic rejection sampling.
  - Normalized `v0.8` structured code (`0.5B_4b -> 1.5B_4b`, `K=5`, `lossless_greedy_parity=True`, `80.0%` accept, `5.00` tok/step, `1,517.1 MB` peak): **`53.28 ± 1.46 tok/s`** dual vs **`71.19 ± 2.78 tok/s`** vanilla `mlx_lm` (`0.748×` due to `applegpu_g14g` `M=1` GEMV leading `M=6` GEMM) and `16.65 tok/s` untrained half-depth `self_speculative` (`3.20×` over self-spec); `1.5B_BF16` (`K=5`, `3.59 GB` peak) reaches `1.004×` (`20.69` vs `20.61 tok/s`, beating `mlx_lm` `18.68 tok/s`).

---

## `v0.7.0` — 2026-11-26

**Camera-Ready Rigorous Benchmark Suite, Signed 150-Bit Garner CRT, 16K GQA-Packed KIVI KV-Cache, 3B Swap-Cliff Recovery & 3-Stage MOHAWK Hybrid Distillation**

- **Rigorous Empirical Verification Suite & Full-Rank Streamed Calibration ([`scripts/bench_v07_rigorous.py`](scripts/bench_v07_rigorous.py), [`benchmarks/v07_rigorous_results.json`](benchmarks/v07_rigorous_results.json))**:
  - Expanded calibration corpus to $16,384 > D_{\text{max}}$ streamed tokens (`--calib-tokens 16384`, `n_gt_d_verified=True`, `damp=0.05`), ensuring full-rank Cholesky Hessian across all 4 models ($D_{\text{max}} \le 11,008$ on `Qwen2.5-3B`).
  - Replaced 3,064-token evaluation slices with full $301,680$-token WikiText-2 test splits on 0.5B and $65,504$-token splits on 1.1B, 1.5B, and 3B models across 2048-token contexts (`wikitext2_ctx: 2048`).
  - Standardized all timings and throughput onto 5-run median $\pm$ IQR statistics (5 trials post-warmup) and instituted transparent dual bit-width accounting (`linear_bpw` and `model_bpw`).
  - Integrated 4 standardized downstream multiple-choice reasoning benchmarks ($n=100 \pm \text{stderr}$): ARC-Easy, ARC-Challenge, PIQA, and HellaSwag.
  - Expanded automated unit and integration tests from 36/36 to **59/59 passing tests** across 6 dedicated suites (`test_academic_fixes_v07.py`, `test_api_v07.py`, `test_kivi_v07.py`, `test_quant_v07.py`, `test_surgery_v07.py`, and `test_fermat.py`).

- **Pillar 1: Exact Signed 150-Bit Garner CRT & GPU Sliced GEMM ([`src/fermat/rns_ozaki.py`](src/fermat/rns_ozaki.py))**:
  - Upgraded modular FP64 GEMM from unguarded 120-bit limbs to signed 150-bit Garner CRT ($3 \times 50$-bit integer limbs with Knuth two-sum combination), eliminating floating-point cancellation loss across large dynamic ranges.
  - Implemented all-GPU `ozaki_crt_sliced`: signed 150-bit Garner delivers `0.0` / $<1\times 10^{-15}$ relative error across exponent shifts $p \in \{25, 28, 30, 40, 45\}$, while GPU dynamic-range slicing (`ozaki_crt_sliced`) achieves exact `0.0` relative error vs 50-digit reference on ill-conditioned $\kappa=10^{12}$ without CPU round-trips.

- **Pillar 4: GQA-Packed KIVI KV Cache Holding 5/5 Passkey through 16K Context ([`src/fermat/kv_quant.py`](src/fermat/kv_quant.py))**:
  - Added native Grouped-Query Attention (GQA) packing for mixed-precision KIVI KV caches (`k_outlier_ratio=0.625`: 62.5% of key channels per $G=64$ block promoted to 4-bit, remaining keys and all values in 2-bit with a 64-token FP16 recent tail, $3.16\text{ bpw}$), tested through $16K$ context ($16,384$ tokens).
  - Achieved $5/5$ ($100\%$) Passkey retrieval across $4K$, $8K$, and $16K$ contexts, cutting $16K$ KV memory **$5.06\times$** ($88.59\text{ MB}$ vs $448.0\text{ MB}$ FP16) with perplexity holding flat ($11.14$ vs $10.58$ at 4K; $10.51$ vs $9.93$ at 8K).
  - Isolated 4-bit fused Metal GQA kernel microbenchmarks outperform Apple Silicon SDPA by up to **$2.34\times$** at $G=7, D=64, L=4096$ ($0.0843\text{ ms}$ vs $0.1973\text{ ms}$, where 16K 4-bit Passkey drops to $1/5$), whereas the $5/5$-Passkey $G=6, D=128$ mixed path trades kernel latency ($0.41\text{--}0.67\times$ SDPA) for $5.06\times$ memory savings while sustaining live `1.5B` generation parity ($42.9$ vs $51.9\text{ tok/s}$ at 4K; $43.3$ vs $43.6\text{ tok/s}$ at 8K).

- **Hardware Working Set Realities & Genuine 3B Swap-Cliff Recovery ([`benchmarks/v07_rigorous_results.json`](benchmarks/v07_rigorous_results.json))**:
  - Unlocked `Qwen/Qwen2.5-3B-Instruct` on `Apple Silicon Unified GPU (applegpu_g14g, 8 GB)`: while BF16 static weights ($5,886\text{ MB} \approx 5.75\text{ GiB}$) exceed the $5.33\text{ GiB}$ OS working set limit triggering severe memory swap exhaustion / OOM, xFermat compresses 3B into $1,804\text{ MB}$ 4-bit ($9.43$ WT2 PPL, $27.83 \pm 3.14\text{ tok/s}$), $1,474\text{ MB}$ 3-bit ($10.42$ WT2 PPL, $29.10 \pm 2.16\text{ tok/s}$), and $1,193\text{ MB}$ mixed 2/3-bit ($16.01$ WT2 PPL, $56.94 \pm 0.34\text{ tok/s}$), enabling smooth local execution without swap thrashing.
  - Formally resolved the memory working set model: `1.5B` BF16 ($2,944.4\text{ MB} \approx 2.88\text{ GiB}$) runs within safe limits at $25.84 \pm 0.11\text{ tok/s}$ ($79.78\text{ GB/s}$ sustained streaming bandwidth), whereas `3B` represents the genuine hardware swap cliff.

- **Untied Vocabulary Head Acceleration Lifting TinyLlama-1.1B Internal Decode +59.5% & Sub-3-Bit VPTQ Stability ([`src/fermat/surgery.py`](src/fermat/surgery.py), [`src/fermat/cli.py`](src/fermat/cli.py))**:
  - Added `--head-bits 8` (`xfermat_3bit_head8`), quantizing untied vocabulary projections to 8-bit. Lifts `TinyLlama-1.1B` 3-bit decode throughput internally by **$+59.5\%$** over unquantized-head `xfermat_3bit` ($61.41 \pm 4.47\text{ tok/s}$ at $38.38\text{ GB/s}$ $\rightarrow$ **$97.97 \pm 6.69\text{ tok/s}$** at $55.22\text{ GB/s}$) with identical perplexity ($9.618$ vs $9.619$ WT2 PPL), though `mlx_lm.awq` remains fastest overall at $120.7\text{ tok/s}$ ($10.50$ WT2 PPL).
  - Hardened `finetune_vq_blocks` and `pv_tune_vq_blocks` with `math.isfinite` loss/gradient guards and NaN-safe rollback (`(not math.isfinite(final_mse)) or final_mse > init_mse * 1.001`), achieving **$16.63$ WikiText-2 PPL** on `Qwen2.5-1.5B` `xfermat_vptq_2bit` ($589.0\text{ MB}$, $5.00\times$ compression, $2.26/3.20\text{ bpw}$, $34.35 \pm 3.86\text{ tok/s}$, $51.0\%$ avg 4-task MC accuracy) — beating `mlx_native_3bit` on WT2 PPL ($16.63$ vs $17.75$ at $783.4\text{ MB}$), while native 3-bit retains lower held-out KL ($0.985$ vs $1.779$), higher MC avg ($58.0\%$ vs $51.0\%$), and faster decode ($49.2$ vs $34.4\text{ tok/s}$).

- **Pillar 3: Structured Microkernels & Zero-Pad Kronecker-Paley Ternary ([`src/fermat/structured.py`](src/fermat/structured.py), [`src/fermat/ternary.py`](src/fermat/ternary.py))**:
  - Implemented zero-pad 4864 Kronecker-Paley ternary linear layers (`pad_dim: 4865` with 1 alignment dimension, $0.0\%$ Hadamard pad waste vs 8192, $1.60\text{ bpw}$ 1-slice, $3.21\text{ bpw}$ 2-slice), eliminating the $40.6\%$ memory waste of 8192 power-of-2 zero-padding.
  - Built zero-barrier register-shuffle Metal FWHT delivering **$4.60\times$** speedup over dense baseline ($0.192\text{ ms}$ vs $0.884\text{ ms}$) and **$1.69\times$–$1.72\times$** over 8-barrier SRAM ($0.0936\text{ ms}$ vs $0.1611\text{ ms}$).
  - Built fused SwiGLU + RHT kernel (`fused_swiglu_rht`) delivering **$2.14\times$** speedup ($0.181\text{ ms}$ vs $0.388\text{ ms}$) and reducing peak intermediate allocations from $156.95\text{ MB}$ to $86.95\text{ MB}$.
  - Built vectorized VQ4 Metal GEMV delivering **$3.81\times$** speedup at $M=1$ ($0.104\text{ ms}$ vs $0.398\text{ ms}$ FP16, $45.36\text{ GB/s}$) and **$2.61\times$** at $M=4$.

- **Pillar 5: Leakage-Free 3-Stage MOHAWK Distillation & Pretrained LLM Conversion ([`src/fermat/distill.py`](src/fermat/distill.py))**:
  - Fixed evaluation cosine leakage with a genuine 3-stage MOHAWK pipeline (Stage 0 matrix orientation warm-start, Stage 1 hidden-state alignment, Stage 2 end-to-end logit distillation).
  - Synthetic equal-compute benchmark: MOHAWK 3-stage achieves **$3.71$** val PPL ($0.320$ KL) vs **$5.54$** val PPL ($2.757$ KL) for scratch training on dense 3:1 hybrid; and $4.88$ vs $5.98$ PPL on Monarch 3:1 hybrid.
  - Real pretrained LLM conversion (`Qwen/Qwen2.5-0.5B-Instruct` 3:1 hybrid): replaces 6 of 24 attention layers with Mamba-2 SSD mixers, recovering validation perplexity on $3 \times 256$ subsets from $129.96$ student initialization down to **$14.46$** final PPL (near teacher $12.50$, $0.575$ KL), saving **$-24.56\%$** KV cache memory at 8K context ($72.42\text{ MB}$ vs $96.0\text{ MB}$).

- **`v0.6.0` vs. `v0.7.0` KPI, Kernel & Methodological Progression**:

| Dimension / Metric | `v0.6.0` Baseline | `v0.7.0` Verified Advance | Architectural & Methodological Impact |
| :--- | :--- | :--- | :--- |
| **Protocol & Calibration** | `2,539` cal tok ($N < D_{\max}=4864$); single-trial speed; `3,064`-tok WT2 slice | **16,384 cal tok** ($N > D_{\max}$, `damp=0.05`); **5-run median ± IQR**; **301k / 65.5k full WT2** | Eliminates Hessian rank deficiency, single-run thermal noise, and slice bias |
| **`0.5B` 4-Bit & 3-Bit (vs. BF16 Ratio)** | WT2 slice: 4b `23.61` (`1.104×` BF16), 3b `34.50` (`1.613×`), `"1.47× vs AWQ"` | Full WT2: **4b `15.20` (`1.054×`)**, **3b `17.99` (`1.248×`)**, `143.0 tok/s`, **53.0% MC** | Protocol-normalized gap drops `1.613× → 1.248×`; speed over AWQ formally withdrawn (`comparable MC`) |
| **Zero-Shot Reasoning & Bit Accounting** | Nominal bits only; no MC reasoning suite | **4 MC benchmarks ($n=100 \pm \text{stderr}$)** + dual **`linear_bpw` & `model_bpw`** | Full transparency on embeddings, untied heads, scales, and downstream reasoning |
| **Automated Test Suite** | 36/36 tests (`test_fermat.py`) | **59/59 tests** across 6 dedicated test suites | Comprehensive academic regression coverage of numerical edge cases and kernels |
| **Modular Exact GEMM** | Unguarded 120-bit CRT (fails at $p \ge 28$, $2.5\text{e-}9$ err) | **Signed 150-bit Garner CRT** ($0.0$ / $<1\text{e-}15$, $p=25..45$) + **GPU sliced** ($0.0$ @ $\kappa=10^{12}$) | Multi-exponent IEEE-754 dynamic range with zero floating-point cancellation |
| **KV-Cache Compression** | 8K single-head prototype ($D=128$, 3.16 MB) | **GQA-packed mixed KIVI (`3.16 bpw`)**: `5/5` Passkey @ 16K (`88.6 MB`) | `5.06×` KV cut; isolated `4b G=7,D=64` up to `2.34×` vs SDPA; live 1.5B parity (`43.3 tok/s` @ 8K) |
| **Hardware Working Set** | 1.5B BF16 mislabeled as "swap-limited at 21.3 tok/s" | **Genuine `Qwen2.5-3B` swap cliff** (`5,886 MB > 5.33 GiB` unlocked to `1,474 MB` 3b / `1,193 MB` mixed) | Resolves physical memory model; unlocks 3B parameter models on 8 GB systems |
| **Untied Head & 2b VPTQ** | Tied/FP16 head (`61.4 tok/s` internal); 1.5B VPTQ untested on full WT2 | **`--head-bits 8` (`98.0 tok/s`, `+59.5%` internal)**; **1.5B `vptq_2bit` `16.63` WT2 PPL (`589 MB`)** | Unlocks faster internal untied-head decode (`AWQ 120.7`) and finite NaN-safe 2-bit VPTQ |
| **Structured Microkernels** | 8192 pow2 pad waste on 4864 ($40.6\%$ waste); 8-barrier FWHT | **Zero-pad 4864 ternary (`0.0%` pad)**, **shuffle FWHT `4.60×`**, **fused SwiGLU `2.14×`**, **VQ4 `3.81×`** | Eliminates padding memory waste and register round-trips via fused kernels |
| **SSM Distillation** | Train-target cosine leakage during evaluation | **3-stage MOHAWK**: syn $3.71$ vs $5.54$ PPL; real 0.5B $129.96 \rightarrow 14.46$ PPL | Clean progressive knowledge distillation saving -24.56% 8K KV cache on real LLM |

- **Explicit Withdrawal of Earlier Unverified Claims**:
  - *Withdrawal of `"1.47x faster than AWQ"`*: In `v0.6.0`, an uncalibrated single-run benchmark reported AWQ 3-bit at $98.3\text{ tok/s}$ vs xFermat at $144.1\text{ tok/s}$. Under standardized 5-run median testing in `v0.7.0`, `mlx_lm.awq` 3-bit decodes at $147.73 \pm 5.42\text{ tok/s}$ ($44.52\text{ GB/s}$) while `xfermat_3bit` decodes at $143.02 \pm 5.69\text{ tok/s}$ ($43.13\text{ GB/s}$). Both kernels are tightly memory-bandwidth bound at ~43–45 GB/s. The speedup claim is formally withdrawn. xFermat 3-bit instead provides a verified quality advantage: **$17.99$ vs $23.27$ WikiText-2 PPL** ($-22.7\%$) and **$0.606$ vs $0.848$ KL divergence** ($-28.5\%$), alongside comparable 4-task MC reasoning accuracy (`53.0%` vs `49.8%` avg).
  - *Withdrawal of `"1.5B BF16 swap-limited"`*: In `v0.6.0`, the 1.5B BF16 baseline ($2,944.4\text{ MB}$) was characterized as "swap-limited at 21.3 tok/s" on 8 GB systems. In reality, $2,944.4\text{ MB}$ ($\approx 2.88\text{ GiB}$) is well within the $5.33\text{ GiB}$ recommended working set limit. The steady-state throughput of $25.84 \pm 0.11\text{ tok/s}$ represents continuous memory streaming ($2.944\text{ GB} \times 25.84\text{ tok/s} \approx 76.08\text{ GB/s}$ payload, $79.78\text{ GB/s}$ effective bandwidth within the observed $\sim 63\text{--}84\text{ GB/s}$ sustained streaming range). The claim of swap throttling on 1.5B is formally withdrawn. The genuine memory cliff occurs on `Qwen2.5-3B-Instruct` ($5,886\text{ MB} \approx 5.75\text{ GiB} > 5.33\text{ GiB}$ working set limit), which triggers severe swap activity and OOM under BF16, but runs smoothly under xFermat 3-bit/4-bit/mixed quantization.

---

## `v0.6.0` — 2026-11-25

**De-Conflicted MAP 4D VQ (`4.85×` Faster Surgery), Differentiable Block Reconstruction (`159.1` PPL @ `145.2 tok/s`) & Live Pretrained KIVI KV Cache (`--kv-bits 4|2`)**

- **Contention-Free GPU M-Step & MAP + Gauss-Newton Polish ([`src/fermat/codebook.py`](src/fermat/codebook.py), [`src/fermat/structured.py`](src/fermat/structured.py))**: Replaced `.at[pair_k].add(...)` atomic scatter contention with row-tiled SRAM Metal kernels (`fermat_vq4_mstep_reduce`, `fermat_vq4_fit_scales`, `fermat_vq4_mahalanobis_assign`), Bayesian MAP Tikhonov regularization toward Gaussian priors, and 2-step damped full-Hessian Gauss-Newton post-GPTQ polish (`_full_h_gn_polish`). Cuts `Qwen2.5-0.5B` `vptq_2bit` compression time **`4.85×`** (`572.38 s → 117.95 s`), improves out-of-domain `WikiText-2` PPL (`120.69 → 106.47`, beating `v0.4.0` `110.31`), and lifts prompt logit cosine from `34.1%` to **`52.0%`**. Standalone vectorized VQ4 Metal GEMV runs **`1.15×`** faster at `M=1, 4096²` (`0.286 ms`) and **`1.41×`** faster at `M=4, 4096²` (`0.646 ms`).
- **Differentiable Block-Wise VQ Reconstruction ([`src/fermat/surgery.py`](src/fermat/surgery.py), [`src/fermat/cli.py`](src/fermat/cli.py))**: Added `finetune_vq_blocks` (`block_ft_steps`, CLI `--block-ft-steps`) using `mx.value_and_grad` + `AdamW` over frozen discrete `uint8` indices to jointly tune antipodal centroids, scales, and `RMSNorm`s per Transformer block against BF16 outputs. With `block_ft_steps=40` (`135.08 s`), `vptq_2bit_ft` cuts `Qwen2.5-0.5B` in-domain PPL to **`159.12`** (**`15.3×`** below scalar 2-bit `R1+R4+GPTQ` `2,434.93`; KL `1.281`; `WikiText-2` `108.45`; **`66.38%`** logit cosine) at **`145.16 tok/s`** (`234.61 MB` total; coherent production 2-bit LLMs still require QAT).
- **Live Pretrained `mlx_lm` KIVI Cache & Stage-1 Metal Kernel Tuning ([`src/fermat/kv_quant.py`](src/fermat/kv_quant.py), [`src/fermat/cli.py`](src/fermat/cli.py))**: Aliased Stage-1 SRAM buffers and cached dispatch metadata in `QuantizedKVCache`, speeding `8K D=128` 2-bit KIVI decode from `0.8340 ms` to **`0.7102 ms`** (`5.06×` KV cut, `0.912–0.927` cosine vs. SDPA). Added `FermatKIVICache` + `make_kivi_prompt_cache` and wired `--kv-bits 4|2` into `xfermat run` & `xfermat compress`: live `Qwen2.5-0.5B` (`424` tokens) cuts KV memory **`2.86×`** at 4-bit (`65.45 tok/s`) and **`3.66×`** at 2-bit (`62.49 tok/s` vs. `66.95` BF16 KV).
- **Unthrottled Frontier Decode Benchmarks ([`scripts/bench_v04_frontier.py`](scripts/bench_v04_frontier.py))**: Restored MLX cache limit prior to `_run_generation`, lifting clipped `R1+R4+Clip-GPTQ` 3-bit decode to **`144.13 tok/s`** (`57.39 s`) and 4-bit to **`150.43 tok/s`** (`71.56 s`).

---

## `v0.5.0` — 2026-11-24

**Block-Grouped 2-Bit KIVI (`0.912–0.927` Cosine), Adaptive M-Step + Vectorized VQ4 Metal GEMV & User-POV Pipeline**

- **Block-Grouped 2-Bit KIVI KV Cache ([`src/fermat/kv_quant.py`](src/fermat/kv_quant.py))**: Upgraded asymmetric per-channel Key quantization to block-grouped `k_group_size=64` along time chunks inside the fused Metal FlashDecode-KIVI kernel (`QuantizedKVCache(bits=2)`), lifting RoPE-outlier decode cosine similarity vs. FP16 SDPA from `0.574–0.692` to **`0.912–0.927`** (`0.92748` at `4K D=64`, `0.91234` at `4K D=128`, `0.92322` at `8K D=128` vs. `0.485–0.557` naive per-token 2-bit) at **`5.06×` KV compression** (`3.164 MB` vs. `16.0 MB` at `8K`, `0.834 ms`; `0.475 ms` at `4K D=128`).
- **Adaptive Antipodal M-Step & Vectorized `uint32`/`float4` VQ4 Metal GEMV ([`src/fermat/codebook.py`](src/fermat/codebook.py))**: Added per-layer Hessian-weighted least-squares centroid updates (`m_steps=2`) preserving exact antipodal zero-mean symmetry (`cb[0] == 0`, `cb[128:] == -cb[:128]`), paired with a vectorized `uint32` packed-index + `float4` activation SRAM Metal GEMV kernel (`fermat_vq4_gemv`). Cuts `Qwen2.5-0.5B` `vptq_2bit` in-domain PPL from `206.57` to **`184.22`** (**`13.2×`** lower than scalar 2-bit `R1+R4+GPTQ` `2,434.93`; KL **`1.5036`**, `-63%`; `120.69` `WikiText-2` PPL) while raising decode speed to **`90.91 tok/s`** (`234.61 MB` total, `96.58 MB` linear; coherent production 2-bit LLMs still require QAT).
- **Website Architecture & User-POV Latency Screen (Interactive Pipeline Spec)**: Redesigned the architecture diagram into a sequential 3-stage `You → xFermat Engine → Compressed Qwen` translation pipeline, added an interactive side-by-side User-POV prompt streaming latency screen, and adopted the frameless 25-dot `5×5` Fermat eigen-wave matrix mark.

---

## `v0.4.0` — 2026-11-24

**4D Vector Quantization, Scale-Clipped GPTQ, KIVI KV Cache, Split-KV FlashDecode & Teacher Distillation**

- **4D Vector Quantization (`--method vptq_2bit`, [`src/fermat/codebook.py`](src/fermat/codebook.py))**: Added 256×4 antipodal Gaussian Lloyd-Max vector centroids (`build_gaussian_4d_codebook`), compiled Block-4 Cholesky GPU GPTQ (`quantize_vq4_gptq`), and a threadgroup-SRAM Metal GEMV kernel (`FermatVectorQuantLinear`), integrated into [`surgery.py`](src/fermat/surgery.py), [`persistence.py`](src/fermat/persistence.py), and [`cli.py`](src/fermat/cli.py). Compresses `Qwen/Qwen2.5-0.5B-Instruct` to `234.61 MB` (`96.58 MB` linear layers), cutting in-domain perplexity **`11.8×`** vs. scalar 2-bit GPTQ (`206.57` vs. `2,434.93`; `110.31` `WikiText-2` PPL; `1.56586` KL vs. `4.02688`; `71.75 tok/s`; QAT still needed at 2-bit).
- **Hessian-Weighted Per-Row Scale Clipping ([`src/fermat/structured.py`](src/fermat/structured.py))**: Added weighted group scale search inside `_gpu_gptq_quantize_weights`: 4-bit `R1+Clip-GPTQ` beats `mlx_lm.awq` on `Qwen2.5-0.5B` (`50.49` vs. `54.26` in-domain PPL; `23.61` vs. `23.86` `WikiText-2` PPL; `0.09978` KL, `-25%` vs. AWQ), and 3-bit `R1+R4+Clip-GPTQ` cuts in-domain KL `-47%` vs. AWQ (`0.42316` vs. `0.79175`; `34.50` `WikiText-2` PPL).
- **Split-KV `L_q=1` Metal FlashDecode & KIVI `QuantizedKVCache` ([`src/fermat/io_algebra.py`](src/fermat/io_algebra.py), [`src/fermat/kv_quant.py`](src/fermat/kv_quant.py), [`src/fermat/model.py`](src/fermat/model.py))**: Split-KV single-token Metal GQA FlashDecode hits `0.4840 ms` at `8K` (`16×4`, `D=128`), matching Apple Silicon SDPA (`0.4843 ms`, `cos = 1.0`). Added asymmetric per-channel Key + per-token Value `QuantizedKVCache` with fused Metal decode (64-token streaming tail, zero FP16 DRAM dequantization), shrinking `8K` KV memory `6.40×` at 2-bit (`2.50 MB`, `0.526 ms`) and `3.56×` at 4-bit (`4.50 MB`, `0.980–0.985` cosine).
- **Progressive Attention-to-SSD Teacher Distillation ([`src/fermat/distill.py`](src/fermat/distill.py))**: Added MambaInLlama matrix warm-start (`init_hybrid_from_attention_teacher`) and two-stage MOHAWK alignment + logit KL/CE training (`distill_attention_to_ssd`), raising SSD mixer cosine `0.0193 → 0.9269` and reaching `52.929` val PPL vs. `179.092` equal-step scratch hybrid (`3.38×` lower PPL on `D=128, 4L, RoPE, d_conv=4`).

---

## `v0.3.1` — 2026-11-24

**Offline R1 Folding, Sharded Safetensors Persistence & Hardware Autotuning**

- **Offline Hadamard R1 Folding & Safety Guard**: Folded orthogonal random block-Hadamard `R1` rotations directly into embeddings, `RMSNorm`s, and projections (zero online Hadamard overhead at 4-bit), with `fold_r1="auto"` disabling R1 automatically when `calibration_inputs is None`.
- **Sharded Safetensors Persistence ([`src/fermat/persistence.py`](src/fermat/persistence.py))**: Added `save_compressed_model` and `load_compressed_model` with 4 GB sharding and `xfermat_quant_config.json`, achieving `~0.70–0.87 s` cold reloads on `Qwen2.5-1.5B` and `0.5B`.
- **Shape Autotuning & SDPA Routing**: Added `FermatEngine(mode="auto")` median benchmarking (10% hysteresis margin) and `flash_tiled_attention(..., backend="auto")` native SDPA routing alongside fair `PreallocatedKVCache` `O(1)` 8K hybrid decode (`3.99×` smaller cache, `1.21×` faster decode).

---

## `v0.3.0` — 2026-11-24

**Initial Five-Pillar Apple Silicon Metal Engine & `xfermat` CLI**

- **Core Pure-Math GPU Stack**: Released exact 120-bit CRT-Ozaki II FP64 GEMM (`rns_ozaki.py`, `7.56e-16` rel. err.), AlphaEvolve `<4,4,4>` rank-48 / AlphaTensor / Winograd-Strassen bilinear matmul (`bilinear.py`), `MonarchLinear` + Metal SRAM FWHT + 1.58-bit/2-slice T-MAC ternary LUT kernels (`structured.py`, `ternary.py`), `simdgroup_float8x8`/`half8x8` FlashAttention & Winograd `Conv2d` (`io_algebra.py`), and 3:1 Mamba-2 SSD forward/reverse-scan Metal kernels (`ssd_mamba.py`, `model.py`).
- **Packaged Wheel & CLI**: Shipped `fermat-0.3.0-py3-none-any.whl` with the `xfermat` / `fermat` CLI, three bundled `.npz` bilinear tensor archives, and Qwen2.5 3-bit/4-bit quantization surgery (`surgery.py`).
