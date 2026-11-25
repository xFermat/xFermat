# Changelog

Release notes for the **xFermat (`fermat`)** Python package, custom Metal GPU kernels, LLM quantization surgery engine, and CLI.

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
