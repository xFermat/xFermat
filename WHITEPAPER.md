# xFermat Technical White Paper (`v1.9.0`)

**Algebraic Weight-and-KV Compression, Async Two-Level Chained Shared-Prefix Continuous Batching, Hybrid & Sparse MoE `mlx-lm` Plugin, and Hardware-Aware Dispatch on Apple Silicon & Pure-MLX CUDA Backends**

- **Document ID:** `XF-WP-2026-19`
- **Version:** `v1.9.0` (December 2026 — Minor Release: Async `ContinuousBatchEngine.submit_chained`, Dual-Key Coalescing, Byte-Budgeted `16K` Doc LRU & Hybrid `LFM2.5` Two-Level Serving)
- **Hardware Reference:** `Apple Silicon Unified GPU (applegpu_g14g, 8 GB)` (`5.33 GB` max recommended working set, `mlx 0.32.4`, `mlx-lm 0.32.2`) + Cross-Backend `Tesla T4 15.36 GB` (`mlx[cuda] 0.32.5`)
- **Verification Suite:** Automated Core `v0.7`–`v1.9.0` unit/integration suites (`tests/test_fermat.py`, `tests/test_academic_fixes_v07.py`, `tests/test_api_v07.py`, `tests/test_engine_v10.py`, `tests/test_kivi_v07.py`, `tests/test_kivi_v08.py`, `tests/test_kivi_v09.py`, `tests/test_kivi_v11.py`, `tests/test_kivi_v12.py`, `tests/test_kivi_v13.py`, `tests/test_kivi_v14.py`, `tests/test_kivi_v15.py`, `tests/test_kivi_v15_r1.py`, `tests/test_mlx_plugin_and_doc_cache.py`, `tests/test_mlx_plugin_v16.py`, `tests/test_shared_prefix_v17.py`, `tests/test_shared_prefix_v17_m2.py`, `tests/test_shared_prefix_v17_m3.py`, `tests/test_prefix_seam_and_slot_pool_v18.py`, `tests/test_chained_serving_v18_m2.py`, `tests/test_async_chained_v19_m1.py`, `tests/test_async_chained_v19_m2.py`, `tests/test_non_metal_fallback.py`, `tests/test_quant_v07.py`, `tests/test_quant_v08.py`, `tests/test_quant_v09.py`, `tests/test_quant_v11.py`, `tests/test_speculative_v08.py`, `tests/test_surgery_v07.py`), streamed $16,384 > D_{\text{max}}$ calibration tokens ($D_{\text{max}} \in [4864, 11008]$), full $301,680$-token `WikiText-2` test set (`0.5B`) + $65,504$-token test set (`1.1B`, `1.5B`, `3B`) at 2048–4096 context, token-level KLD ($n=1024$), 5-run / 3-run median $\pm$ IQR statistics, head-to-head `mlx-lm` baselines (dense, hybrid recurrent, sliding-window, Sparse MoE, and single/two-level shared-prefix continuous batching), and reproducible public benchmark artifacts ([`benchmarks/v07_rigorous_results.json`](benchmarks/v07_rigorous_results.json), [`benchmarks/v08_rigorous_results.json`](benchmarks/v08_rigorous_results.json), [`benchmarks/v09_rigorous_results.json`](benchmarks/v09_rigorous_results.json), [`benchmarks/v10_rigorous_results.json`](benchmarks/v10_rigorous_results.json), [`benchmarks/v11_rigorous_results.json`](benchmarks/v11_rigorous_results.json), [`benchmarks/v12_kivi_32k_decode_results.json`](benchmarks/v12_kivi_32k_decode_results.json), [`benchmarks/v12_rigorous_results.json`](benchmarks/v12_rigorous_results.json), [`benchmarks/v13_kivi_multifamily_32k_results.json`](benchmarks/v13_kivi_multifamily_32k_results.json), [`benchmarks/v13_rigorous_results.json`](benchmarks/v13_rigorous_results.json), [`benchmarks/v14_kivi_salient_results.json`](benchmarks/v14_kivi_salient_results.json), [`benchmarks/v14_rigorous_results.json`](benchmarks/v14_rigorous_results.json), [`benchmarks/v15_kivi_results.json`](benchmarks/v15_kivi_results.json), [`benchmarks/v141_rigorous_results.json`](benchmarks/v141_rigorous_results.json), [`benchmarks/v15_r1_research_results.json`](benchmarks/v15_r1_research_results.json), [`benchmarks/v150_rigorous_results.json`](benchmarks/v150_rigorous_results.json), [`benchmarks/v150_head2head_mac.json`](benchmarks/v150_head2head_mac.json), [`benchmarks/v150_quality_colab.json`](benchmarks/v150_quality_colab.json), [`benchmarks/v151_delta_results.json`](benchmarks/v151_delta_results.json), [`benchmarks/v151_q3_4b_kld.json`](benchmarks/colab/v151_q3_4b_kld.json), [`benchmarks/v151_ret6_k125_v2.json`](benchmarks/colab/v151_ret6_k125_v2.json), [`benchmarks/v160_moe_plugin_results.json`](benchmarks/v160_moe_plugin_results.json), [`benchmarks/v160_olmoe_1b7b.json`](benchmarks/colab/v160_olmoe_1b7b.json), [`benchmarks/v160_lfm25_8b_moe.json`](benchmarks/colab/v160_lfm25_8b_moe.json), [`benchmarks/v160_granite_tiny.json`](benchmarks/colab/v160_granite_tiny.json), [`benchmarks/v160_m2_results.json`](benchmarks/v160_m2_results.json), [`benchmarks/v161_delta_results.json`](benchmarks/v161_delta_results.json), [`benchmarks/v17_shared_prefix_results.json`](benchmarks/v17_shared_prefix_results.json), [`benchmarks/v17_m2_continuous_batch_results.json`](benchmarks/v17_m2_continuous_batch_results.json), [`benchmarks/v17_m3_release_results.json`](benchmarks/v17_m3_release_results.json), [`benchmarks/v18_m1_slot_pool_results.json`](benchmarks/v18_m1_slot_pool_results.json), [`benchmarks/v18_m2_chained_serving_results.json`](benchmarks/v18_m2_chained_serving_results.json), [`benchmarks/v19_m1_async_chained_results.json`](benchmarks/v19_m1_async_chained_results.json), [`benchmarks/v19_m2_hybrid_16k_results.json`](benchmarks/v19_m2_hybrid_16k_results.json))

---

## Executive Summary

Consumer workstations built on unified-memory Apple Silicon architectures share a single physical memory pool between CPU and GPU. While this eliminates discrete PCIe host-to-device transfer latency, local autoregressive LLM inference is strictly governed by physical **memory capacity** and **effective memory bandwidth** (measured at $\sim 63\text{--}84\text{ GB/s}$ sustained streaming bandwidth across models, peaking at $84.0\text{ GB/s}$ on `TinyLlama-1.1B` BF16), rather than raw FP16 computational throughput. On an `8 GB` system with a $5.33\text{ GB}$ maximum recommended GPU working set, running larger models or multi-thousand-token context windows rapidly exhausts available RAM, triggering catastrophic operating system swap thrashing or outright Out-Of-Memory (OOM) process termination.

Standard open-source quantization toolkits confront practitioners with severe compromises:
1. Scalar round-to-nearest (RTN) quantization destructively clips activation outlier channels, collapsing perplexity at 3-bit (`mlx_native_3bit` $39.12$ vs $14.42$ BF16 on `Qwen2.5-0.5B-Instruct`) and outputting pure noise at 2-bit ($56,956.39$ PPL).
2. Sub-3-bit vector quantization and codebook search historically suffered massive atomic lock contention and catastrophic out-of-domain degradation.
3. Linear-algebra accelerations from academic literature (Winograd–Strassen, rank-48 tensor decompositions, ternary bit-slicing, modular rings) frequently exhibit slower wall-clock execution than vendor Metal GEMMs on dense matrices when launched without hardware-aware empirical calibration.

**xFermat** resolves this engineering challenge by synthesizing **20 foundational publications (17 peer-reviewed venue papers and 3 arXiv preprints)** into five interlocking subsystems paired with custom Metal Shading Language kernels, pure-MLX CUDA fallbacks, and an empirical shape autotuner ([`FermatEngine`](src/fermat/engine.py)):

1. **Outlier-Free 3-Bit & 4-Bit Weight Surgery (`Clip-GPTQ`):** Combines offline $R_1$ randomized block-Hadamard rotations folded directly into normalization weights with on-chip $R_4$ Walsh–Hadamard transforms, full-rank Hessian Cholesky error compensation ($N=16,384 > D_{\text{max}}$, `damp=0.05`), and per-row group scale clipping. On `Qwen2.5-0.5B-Instruct`, xFermat 4-bit delivers **$15.20$** full `WikiText-2` PPL ($301,680$ tokens) at **$181.8 \pm 3.9\text{ tok/s}$** ($62.9\text{ GB/s}$ effective bandwidth), improving perplexity over `mlx_lm.awq` ($16.06$ PPL, $173.4\text{ tok/s}$) at decode throughput parity. xFermat 3-bit achieves **$17.99$** PPL and held-out KL $0.606$ in $287.6\text{ MB}$, outperforming `mlx_lm.awq` ($23.27$ PPL, $0.848$ KL) while preserving comparable downstream reasoning accuracy ($34.0\%$ vs $27.0\%$ ARC-Challenge, $71.0\%$ vs $65.0\%$ PIQA; $53.0\%$ vs $56.0\%$ ARC-Easy).
2. **Untied Head Acceleration & Genuine 3B Memory Recovery:** Introduced `--head-bits 8` for untied vocabulary projections, lifting `TinyLlama-1.1B` 3-bit xFermat decode speed from an FP16-head bottleneck by **$+59.5\%$** ($61.4 \rightarrow 98.0\text{ tok/s}$, at identical $9.62$ PPL, vs. $97.9\text{ tok/s}$ native RTN and $120.7\text{ tok/s}$ AWQ). On `Qwen2.5-3B-Instruct`, where BF16 static weights ($5,886\text{ MB}$ / $\sim 5.75\text{ GiB}$) exceed the $5.33\text{ GiB}$ system working-set limit causing OOM, xFermat compresses the model to $1.80\text{ GB}$ (4-bit, $9.43$ PPL @ $27.8\text{ tok/s}$), $1.47\text{ GB}$ (3-bit, $10.42$ PPL @ $29.1\text{ tok/s}$), and $1.19\text{ GB}$ (mixed 2/3-bit, $16.01$ PPL @ $56.9\text{ tok/s}$), restoring local execution within unified memory limits.
3. **GQA-Packed KIVI KV Cache Scaling to 16K Context:** Promotes the top $62.5\%$ salient Key channels per 64-token block to 4-bit (remaining $37.5\%$ at 2-bit), quantizes Values 2-bit per-token, and keeps a 64-token FP16 streaming tail ($3.16\text{ bpw}$). On `Qwen2.5-1.5B-Instruct`, xFermat Mixed KIVI maintains **$5/5$ ($100\%$) Passkey retrieval** through $4K$, $8K$, and $16K$ tokens, shrinking $16K$ KV cache memory **$5.06\times$** ($88.6\text{ MB}$ vs $448.0\text{ MB}$ FP16) with decode parity at $8K$ ($43.3$ vs $43.6\text{ tok/s}$, $10.51$ vs $9.93$ WT2 PPL). In synthetic kernel microbenchmarks, the 4-bit $G=7, D=64$ kernel reaches up to **$2.34\times$** vs Apple Silicon SDPA at $4K$ ($0.0843\text{ ms}$ vs $0.1973\text{ ms}$, though 4-bit KIVI loses passkey recall at 16K), whereas $G=6, D=128$ mixed KIVI runs $0.41\text{--}0.67\times$ SDPA while providing $5.06\times$ capacity savings.
4. **Structured Microkernel Fusion & Zero-Pad Ternary:** Replaced power-of-2 padding waste ($40.6\%$ overhead on $4864$ ternary dimensions) with zero-pad Kronecker-Paley ternary construction ($0.0\%$ Hadamard pad waste with 1 alignment dimension, `pad_dim: 4865`, $1.60\text{ bpw}$ 1-slice, $3.21\text{ bpw}$ 2-slice). Shipped zero-barrier register-shuffle Metal FWHT (**$4.60\times$** faster than dense baseline, $0.192\text{ ms}$ vs $0.884\text{ ms}$), fused SwiGLU + RHT (**$2.14\times$** speedup, intermediate RAM cut from $156.95\text{ MB}$ to $86.95\text{ MB}$), and vectorized VQ4 Metal GEMV (**$3.81\times$** faster than FP16 at $M=1$, $0.104\text{ ms}$, $45.36\text{ GB/s}$).
5. **Exact Signed 150-Bit Garner CRT & Sliced Multi-Exponent GEMM:** Upgraded modular FP64 arithmetic from unregularized 120-bit limbs to signed 150-bit Garner CRT ($3 \times 50$-bit integer limbs with Knuth two-sum combination) delivering $0.0$ relative error across $p \in \{25..45\}$. Paired with GPU mantissa slicing (`ozaki_crt_sliced`), all-GPU execution reaches $1.07 \times 10^{-15}$ error on $1024^2$ IID and exact $0.0$ error vs 50-digit reference on ill-conditioned $\kappa=10^{12}$ matrices (matching sliced $0.0$ exactness completely on GPU without CPU round-trips).
6. **Leakage-Free 3-Stage MOHAWK Hybrid Distillation:** Fixed evaluation leakage by deploying a genuine 3-stage MOHAWK pipeline (Stage 0 matrix orientation warm-start, Stage 1 hidden-state alignment, Stage 2 logit distillation). Synthetic equal-compute benchmarks reach $3.71$ val PPL ($0.320$ KL) vs $5.54$ val PPL ($2.757$ KL) for scratch training. On real pretrained `Qwen2.5-0.5B-Instruct`, converting 6 of 24 attention layers to Mamba-2 SSD mixers recovers validation perplexity on $3 \times 256$ subsets from $129.96$ student initialization down to **$14.46$** final PPL (near teacher $12.50$, $0.575$ KL), cutting live $8K$ KV cache memory by **$-24.56\%$** ($72.42\text{ MB}$ vs $96.0\text{ MB}$).

| Benchmark Target (`Apple Silicon Unified GPU (applegpu_g14g, 8 GB)`) | Strongest Native / Baseline | **xFermat `v0.7.0`** | Verified Advance |
| :--- | :--- | :--- | :--- |
| **`Qwen2.5-0.5B` 4-Bit WT2 PPL & Speed** | `mlx_lm.awq`: `16.06` PPL (`173.4 ± 0.6 tok/s`) | **`15.20` PPL (`181.8 ± 3.9 tok/s`, `330.0 MB`)** | **-5.4% PPL** at same-format decode parity (`62.9 GB/s` bw) |
| **`Qwen2.5-0.5B` 3-Bit Quality** | `mlx_lm.awq`: `23.27` PPL (`0.848` KL) | **`17.99` PPL (`0.606` KL, `287.6 MB`)** | **-22.7% PPL**, **-28.5% KL** (`143.0 ± 5.7 tok/s`), comparable MC |
| **`TinyLlama-1.1B` 3-Bit Untied Head** | `xfermat` FP16 head: `61.4 ± 4.5 tok/s` (`38.4 GB/s`) | **`head_bits=8`: `98.0 ± 6.7 tok/s` (`55.2 GB/s`)** | **+59.5%** vs FP16 head (`9.62` PPL; AWQ `10.35` @ `120.7 t/s`) |
| **`Qwen2.5-1.5B` 3-Bit & VPTQ 2-Bit** | `mlx_lm.awq` 3b: `13.02` PPL (`55.9 t/s`) | **`11.48` PPL 3b (`54.0 t/s`) · `16.63` PPL VPTQ 2b (`589 MB`)** | **-11.8% 3b PPL** vs AWQ; **`5.00×`** 2b comp beating native 3b PPL |
| **`Qwen2.5-3B` 8 GB Memory Recovery** | BF16: `5,886 MB` (~5.75 GiB > 5.33 GiB → OOM) | **`1,474 MB` (`10.42` PPL @ `29.1 tok/s`) / `1,193 MB` mixed (`56.9 tok/s`)** | **Unlocks 3B on 8 GB unified memory** cleanly |
| **`16K` Context Mixed KIVI KV Cache** | FP16 `448.0 MB` (`16.0 bpw`) | **`88.6 MB` (`5.06×` smaller, `3.16 bpw`), `5/5` Passkey** | Holds 100% Passkey through 16K; decode parity at 8K (`43.3 vs 43.6 t/s`) |
| **Real `0.5B` 3:1 Hybrid Conversion** | Student init: `129.96` PPL ($3 \times 256$ val) | **`14.46` final PPL (`0.575` KL, `6618 MB` peak)** | **-24.56% 8K KV cache** with near-teacher generation quality |

---

## `v0.6.0` vs. `v0.7.0` KPI, Kernel & Methodological Progression

Between `v0.6.0` and `v0.7.0`, xFermat underwent a rigorous academic and numerical overhaul. Prior evaluations relied on small calibration token counts ($2,539$ tokens), short out-of-domain evaluation slices ($3,064$ tokens), single-trial latency measurements, and nominal bit-width metrics. Furthermore, mathematical edge cases in modular arithmetic, padding overhead in ternary layers, distillation evaluation leakage, and uncalibrated baseline claims required rigorous correction.

The table below catalogs every dimension of progression from `v0.6.0` to `v0.7.0`:

| Dimension / Metric | `v0.6.0` Baseline | `v0.7.0` Verified Advance | Architectural & Methodological Impact |
| :--- | :--- | :--- | :--- |
| **Calibration Corpus** | 2,539 tokens ($N < D_{\text{max}}=4864$, rank-deficient) | **16,384 streamed tokens** ($N > D_{\text{max}}$, `damp=0.05`, `n_gt_d_verified=True`) | Full-rank Cholesky Hessian across all models ($D_{\text{max}} \le 11008$); eliminates ill-conditioned inversion artifacts |
| **Perplexity Evaluation** | 3,064-token WikiText-2 raw slice | **301,680-tok full WT2 (0.5B)** + **65,504-tok (1.1B/1.5B/3B)** at 2048 ctx | Eliminates slice bias; tests long-range autoregressive perplexity across full corpus |
| **Zero-Shot Reasoning** | None (in-domain technical prose only) | **4 MC benchmarks ($n=100 \pm \text{stderr}$)**: ARC-e, ARC-c, PIQA, Hella | Standardized downstream zero-shot reasoning evaluation on held-out tasks |
| **Statistical Rigor** | Single-trial timings | **5-run median ± IQR** (with recorded min/max) | Standard systems reporting capturing thermal, scheduling, and cache dispersion |
| **Bit-Width Accounting** | Nominal bit-widths only | **Dual `linear_bpw` & `model_bpw`** | Full transparency on embeddings, untied heads, scales, and normalization overhead |
| **Automated Test Suite** | 36/36 tests (`test_fermat.py`) | **59/59 tests** across 6 dedicated test suites | Comprehensive academic regression coverage of numerical edge cases and kernels |
| **Modular Exact GEMM** | Unguarded 120-bit CRT (fails at $p \ge 28$, $2.5\text{e-}9$ err) | **Signed 150-bit Garner CRT + GPU sliced** ($<1\text{e-}15$ err IID, $0.0$ sliced on $\kappa=10^{12}$) | Multi-exponent dynamic range with zero cancellation across $p=25..45$ |
| **KV-Cache Compression** | 8K single-head prototype ($D=128$, 3.16 MB) | **GQA-packed KIVI 3.16 bpw holding 5/5 Passkey through 16K** | 2× context horizon (`88.6 MB` vs `448 MB` FP16); `2.34×` peak microbench in `4b G=7, D=64` |
| **Hardware Working Set** | 1.5B BF16 mislabeled as "swap-limited at 21.3 tok/s" | **Genuine `Qwen2.5-3B` swap cliff** ($5,886\text{ MB}$ / $\sim 5.75\text{ GiB} > 5.33\text{ GiB}$ unlocked to $1,474\text{ MB}$) | Resolves physical memory model; unlocks 3B parameter models on 8 GB systems |
| **Untied Head Speed** | Tied/FP16 head policy (`TinyLlama-1.1B` $61.4\text{ tok/s}$) | **`--head-bits 8` lifting xFermat decode +59.5%** ($61.4 \rightarrow 98.0\text{ tok/s}$; AWQ `120.7 t/s`) | Fixes untied FP16 vocabulary projection bottleneck in xFermat |
| **Structured Microkernels** | 8192 pow2 pad waste on 4864 ($40.6\%$ waste); 8-barrier FWHT | **Zero-pad 4864 ternary (0.0% pad)**, **shuffle FWHT 4.60×**, **fused SwiGLU 2.14×**, **VQ4 3.81×** | Eliminates padding memory waste and register round-trips via fused kernels |
| **SSM Distillation** | Train-target cosine leakage during evaluation | **3-stage MOHAWK**: syn $3.71$ vs $5.54$ PPL; real 0.5B $129.96 \rightarrow 14.46$ PPL | Clean progressive knowledge distillation saving -24.56% 8K KV cache on real LLM |

---

## Formal Withdrawal of Earlier Claims & Physical Roofline Realities

Technical integrity requires documenting and retracting invalid historical claims:

### 1. Withdrawal of "1.47× Faster than AWQ" on 3-Bit Decoding
In `v0.6.0`, an uncalibrated single-trial timing benchmark reported `mlx_lm.awq` 3-bit running at $98.3\text{ tok/s}$ against xFermat 3-bit at $144.1\text{ tok/s}$. Under the rigorous 5-run median $\pm$ IQR protocol of `v0.7.0` (with pre-warmed allocator state), `mlx_lm.awq` 3-bit decodes at **$147.73 \pm 5.42\text{ tok/s}$** ($44.52\text{ GB/s}$ effective bandwidth), while `xfermat_3bit` decodes at **$143.02 \pm 5.69\text{ tok/s}$** ($43.13\text{ GB/s}$). 

Both implementations operate at the physical bandwidth roofline ($\sim 43\text{--}45\text{ GB/s}$) for a $\sim 287\text{ MB}$ compressed model weight payload. The claim of a $1.47\times$ decode speed advantage over AWQ is **formally withdrawn**.

Instead, xFermat 3-bit achieves a decisive and verified **accuracy and reasoning superiority**:
- Full `WikiText-2` PPL: **$17.99$ vs $23.27$** ($-22.7\%$ lower perplexity).
- Held-out technical prose KL divergence: **$0.606$ vs $0.848$** ($-28.5\%$ lower KL).
- Downstream multiple-choice reasoning: **$34.0\% \pm 4.7\%$ vs $27.0\% \pm 4.4\%$** on ARC-Challenge; **$71.0\% \pm 4.5\%$ vs $65.0\% \pm 4.8\%$** on PIQA; **$54.0\% \pm 5.0\%$ vs $51.0\% \pm 5.0\%$** on HellaSwag.

### 2. Withdrawal of "1.5B BF16 Swap-Limited" Description
In `v0.6.0`, `Qwen2.5-1.5B-Instruct` in BF16 ($2,944.4\text{ MB}$ static weights) was described as "swap-limited at 21.3 tok/s" on an 8 GB system. In reality, $2.94\text{ GB}$ of static weights sits comfortably beneath the macOS $5.33\text{ GB}$ recommended working set limit. The measured generation throughput of **$25.84 \pm 0.11\text{ tok/s}$** is entirely bandwidth-governed: streaming $2.944\text{ GB}$ per token at $25.84\text{ tok/s}$ requires $2.944 \times 25.84 \approx 76.08\text{ GB/s}$ of continuous memory traffic ($79.78\text{ GB/s}$ effective bandwidth within the observed $\sim 63\text{--}84\text{ GB/s}$ sustained streaming range). The characterization of 1.5B BF16 as swap-throttled is **formally withdrawn**.

The *genuine* memory swap cliff is demonstrated in `v0.7.0` by `Qwen2.5-3B-Instruct`. In BF16, 3B requires $5,886.0\text{ MB}$ ($\sim 5.75\text{ GiB}$) of static weights, strictly exceeding the $5.33\text{ GiB}$ working-set ceiling. This triggers immediate operating system memory pressure and OOM termination. xFermat resolves this physical cliff: 4-bit ($1,804.1\text{ MB}$, $9.43$ PPL @ $27.8\text{ tok/s}$), 3-bit ($1,474.2\text{ MB}$, $10.42$ PPL @ $29.1\text{ tok/s}$), and mixed 2/3-bit ($1,193.0\text{ MB}$, $16.01$ PPL @ $56.9\text{ tok/s}$) all operate safely within unified memory limits.

---

## 1. The Unified-Memory Hardware Roofline & Bottleneck

Autoregressive token generation proceeds in two distinct operational phases:
1. **Prompt Prefill Phase (Compute-Bound):** Ingests $L_{\text{prompt}}$ tokens simultaneously. Activations scale as $O(L_{\text{prompt}} \times D)$, enabling high matrix-matrix operational intensity ($>100\text{ FLOPs/byte}$). Apple Silicon matrix coprocessors and GPU SIMD units achieve high utilization ($>900\text{ tok/s}$ on $0.5\text{B}$).
2. **Autoregressive Decode Phase (Memory-Bound):** Generates single tokens sequentially ($L_q = 1$). For every single token produced, the entire weight tensor $\mathbf{W} \in \mathbb{R}^{D_{\text{out}} \times D_{\text{in}}}$ and accumulated Key-Value cache $\mathbf{K}, \mathbf{V} \in \mathbb{R}^{2 \times L_{\text{ctx}} \times H_{\text{kv}} \times D_{\text{head}}}$ must be streamed from unified RAM into on-chip registers. The operational intensity drops to:
   $$\text{Intensity} = \frac{2 \times \text{Params}}{M_{\text{weights}} + M_{\text{KV}}} \approx 1\text{--}2\text{ FLOPs/byte}$$

On Apple Silicon Unified GPU (`applegpu_g14g, 8 GB`), device telemetry reports $8.0\text{ GB}$ physical unified RAM with a $5.33\text{ GB}$ maximum recommended GPU working set. Real-world sequential streaming benchmarks achieve sustained effective memory bandwidth between $\sim 63\text{ GB/s}$ and $84\text{ GB/s}$ (peaking at $83.96\text{ GB/s}$ on `TinyLlama-1.1B` BF16).

Under this bandwidth roofline, generation speed is physically capped:
$$\text{Tokens per Second} \le \frac{\text{Bandwidth}_{\text{eff}}}{\text{Bytes per Parameter} \times \text{Param Count} + \text{KV Bytes per Token}}$$

To double decode throughput, one must halve the memory payload per parameter without collapsing representation quality.

```
Unified Memory Bandwidth & Capacity Hierarchy (applegpu_g14g, 8 GB)
┌──────────────────────────────────────────────────────────────────────────────┐
│ Physical RAM: 8.00 GB (Measured ~63–84 GB/s Streaming Bandwidth)             │
├──────────────────────────────────────────────────────┬───────────────────────┤
│ Max Recommended Working Set: 5.33 GB                 │ OS & System: 2.67 GB  │
│ ┌──────────────────────────────────────────────────┐ │ (Kernel, WindowServer)│
│ │ Safe GPU Inference Region: Weights + KV Cache    │ │                       │
│ │   - Qwen2.5-0.5B BF16 (942 MB): Safe (77.7 t/s)       │ │                       │
│ │   - Qwen2.5-1.5B BF16 (2,944 MB / 2.88 GiB): Safe (25.8 t/s) │ │               │
│ │   - Qwen2.5-3B BF16 (5,886 MB / 5.75 GiB): SWAP CLIFF / OOM! │ │               │
│ │   - xFermat 3B 3-bit (1,474 MB): RESTORED (29.1 t/s)│ │                        │
│ └──────────────────────────────────────────────────┘ │                       │
└──────────────────────────────────────────────────────┴───────────────────────┘
```

---

## 2. Five-Pillar Architecture & Mathematical Foundations

xFermat unifies **20 foundational publications (17 peer-reviewed venue papers and 3 arXiv preprints)** across five architectural pillars, ensuring theoretical algorithms translate into wall-clock speedups on Apple Silicon:

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                    xFermat v0.7.0 FIVE-PILLAR ARCHITECTURE                   │
├──────────────────────────────────────────────────────────────────────────────┤
│ PILLAR 1: MODULAR EXACT FP64 ARITHMETIC (src/fermat/rns_ozaki.py)            │
│   Signed 150-Bit Garner CRT (3x50-bit limbs, Knuth two-sum combination)      │
│   All-GPU ozaki_crt_sliced mantissa splitting (<1e-15 rel err for p=25..45)  │
├──────────────────────────────────────────────────────────────────────────────┤
│ PILLAR 2: SUB-CUBIC BILINEAR TENSORS (src/fermat/bilinear.py)                │
│   AlphaEvolve <4,4,4> rank-48 complex GEMM + AlphaTensor factorizations      │
│   Winograd-Strassen O(n^2.807) with automated shape-dispatch gating          │
├──────────────────────────────────────────────────────────────────────────────┤
│ PILLAR 3: WEIGHT SURGERY & STRUCTURED MICROKERNELS (surgery.py, structured.py)│
│   R1/R4 Hadamard Incoherence + Streamed Hessian Cholesky (N=16,384 > D_max)  │
│   Zero-Pad 4864 Kronecker-Paley Ternary (0% Hadamard waste, pad_dim: 4865)   │
│   Zero-Barrier Register-Shuffle FWHT (4.6x) & Fused SwiGLU+RHT (2.14x)       │
│   Vectorized VQ4 Metal GEMV (3.81x at M=1, 45.36 GB/s)                       │
├──────────────────────────────────────────────────────────────────────────────┤
│ PILLAR 4: FUSED GQA-PACKED KIVI KV CACHE (src/fermat/kv_quant.py)            │
│   Block-grouped (G=64) Key 62.5% 4b / 37.5% 2b + Value 2b (3.16 bpw)         │
│   16K Passkey 5/5 + 4b G=7,D=64 up to 2.34x SDPA (8K mixed decode parity)    │
├──────────────────────────────────────────────────────────────────────────────┤
│ PILLAR 5: STATE SPACE DUALITY & MOHAWK DISTILLATION (ssd_mamba.py, distill.py)│
│   3:1 Hybrid Mamba-2 SSD + Causal SDPA Architecture                          │
│   Leakage-free 3-stage MOHAWK distillation: synthetic 3.71 PPL & real LLM   │
├──────────────────────────────────────────────────────────────────────────────┤
│ EMPIRICAL RUNTIME DISPATCH AUTOTUNER (src/fermat/engine.py)                  │
│   FermatEngine(mode="auto"): Median + 10% hysteresis benchmarking per shape  │
│   Rejects asymptotic paths when vendor Metal GEMM/BLAS is faster             │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Algorithmic & Kernel Derivations

### 3.1 Signed 150-Bit Garner CRT & Multi-Exponent Sliced GEMM
In modular floating-point matrix multiplication (Ozaki Scheme II), large floating-point matrices are partitioned into integer mantissa matrices and evaluated over a residue number system (RNS). In `v0.6.0`, the system used an unregularized 120-bit modulus system ($3 \times 40$-bit limbs, total modulus $M_{\text{total}} \approx 2^{135.86}$). When evaluating matrix pairs with large exponent disparity ($A_{ik} = 1$, $B_{kj} = 2^{-p}$ for $p \ge 28$), the product integer falls within $C_{\text{int}} \in [-M_{\text{total}}/2, M_{\text{total}}/2]$, but naive double-precision reconstruction suffers catastrophic cancellation loss ($\ge 2.50 \times 10^{-9}$ relative error at $p=25$, $1.46 \times 10^{-7}$ at $p=30$).

`v0.7.0` replaces this with exact mixed-radix signed Garner reconstruction to 150-bit integer limbs ($3 \times 50$-bit limbs: $l_2, l_1, l_0$):
$$C_{\text{val}} = l_2 \cdot 2^{100} + l_1 \cdot 2^{50} + l_0$$
The conversion from exact 150-bit integer to `float64` employs Knuth's exact `two_sum`:
$$(\text{hi}, r_1) = \text{two\_sum}(\text{ldexp}(l_2, 100), \text{ldexp}(l_1, 50)), \quad C_{\text{float}} = \text{hi} + (r_1 + l_0)$$
For matrices with dynamic ranges exceeding 63 bits, `ozaki_crt_sliced` performs recursive residual mantissa splitting entirely on the GPU (`OZAKI_SLICE_MODULI_11`), reconstructing intermediate integer slices via a dedicated Metal Garner reconstruction kernel without CPU memory round-trips. This delivers verified $<1 \times 10^{-15}$ relative Frobenius error across $p \in \{25, 28, 30, 40, 45\}$, and exact $0.0$ error vs 50-digit arbitrary-precision reference on ill-conditioned $\kappa=10^{12}$ matrices.

### 3.2 Outlier Incoherence & Streamed Full-Rank Weight Surgery
Transformer activation outliers concentrate energy along specific hidden channels, causing scalar quantization scales to widen and destroying precision. Following *SpinQuant* and *QuIP#*, xFermat applies orthogonal randomized block-Hadamard transforms:
$$\mathbf{W}' = \mathbf{W} \mathbf{R}_1^\top, \quad \mathbf{x}' = \mathbf{R}_1 \mathbf{x}$$
$\mathbf{R}_1$ is absorbed offline into preceding `RMSNorm` scale weights and embedding matrices, imposing zero inference latency overhead. For 3-bit linear layers, an on-chip Walsh–Hadamard transform $\mathbf{R}_4$ is executed on activations using custom register-shuffle Metal shaders.

In `v0.7.0`, calibration is executed over $16,384 > D_{\text{max}}$ streamed tokens (`--calib-tokens 16384`, `damp=0.05`). Because the token count exceeds the maximum linear layer dimension across all evaluated models ($D_{\text{max}} = 4864$ on `0.5B`, $5632$ on `1.1B`, $8960$ on `1.5B`, and $11,008$ on `3B`), the activation covariance matrix:
$$\mathbf{H} = \frac{1}{N} \mathbf{X} \mathbf{X}^\top + \lambda \mathbf{I}$$
is strictly full-rank and positive definite, eliminating ill-conditioned Cholesky inversion artifacts during sequential column error feedback:
$$\mathbf{W}_{:, j+1:} \leftarrow \mathbf{W}_{:, j+1:} - \frac{w_{ij} - \hat{w}_{ij}}{[\mathbf{H}^{-1}]_{jj}} [\mathbf{H}^{-1}]_{j, j+1:}$$

### 3.3 Zero-Barrier Shuffle FWHT, Fused SwiGLU+RHT & Zero-Pad Ternary
1. **Zero-Barrier Register-Shuffle FWHT:** Traditional fast Walsh–Hadamard transforms synchronize across SIMD lanes using threadgroup shared memory (SRAM) and explicit `threadgroup_barrier()`. `v0.7.0` introduces a register-shuffle FWHT kernel using Metal SIMD shuffle primitives (`simd_shuffle_xor`), executing butterfly stages in-register across $32$-wide SIMD warps. This achieves **$4.60\times$** speedup over dense fallback ($0.192\text{ ms}$ vs $0.884\text{ ms}$ at $1024 \times 4096$) and **$1.69\times$** speedup over 8-barrier SRAM ($0.192\text{ ms}$ vs $0.325\text{ ms}$).
2. **Fused SwiGLU + RHT:** In modern MLP blocks, SwiGLU computes $\mathbf{y} = \text{SiLU}(\mathbf{x} \mathbf{W}_{\text{gate}}) \odot (\mathbf{x} \mathbf{W}_{\text{up}})$, followed by randomized Hadamard rotation before `down_proj`. Naive execution materializes intermediate activation tensors and launches two distinct kernels. `fused_swiglu_rht` fuses the elementwise SiLU-multiplication and randomized sign-flip butterfly into a single pass, delivering **$2.14\times$** speedup ($0.181\text{ ms}$ vs $0.388\text{ ms}$) and reducing peak intermediate allocations from $156.95\text{ MB}$ to $86.95\text{ MB}$.
3. **Zero-Pad Kronecker-Paley Ternary:** To quantize matrices into ternary weights $\{-1, 0, +1\}$ using Hadamard transformations, prior approaches zero-padded $4864$-dim matrices to the nearest power of 2 ($8192$), incurring a $40.6\%$ memory penalty. `v0.7.0` constructs Kronecker-Paley factors that decompose $4864$ into block-Hadamard structures requiring $0.0\%$ Hadamard padding waste (using $4864$ as the exact rotation dimension, with a single $+1$ coordinate for ternary word alignment yielding `pad_dim: 4865`), achieving $1.60\text{ bpw}$ (1-slice) and $3.21\text{ bpw}$ (2-slice) with $>0.977$ cosine similarity.

### 3.4 Fused GQA-Packed KIVI KV Cache
In standard autoregressive generation, Keys and Values display asymmetric outlier behavior: Keys exhibit persistent high-magnitude channel outliers induced by high-base RoPE frequencies ($\theta = 10^6$), whereas Values shift token-by-token. 

xFermat implements:
- **Block-Grouped Per-Channel Key Quantization ($G=64$):** Quantizes Key channels within $64$-token time chunks, preventing early outlier tokens from degrading scales for later tokens.
- **Salient Outlier Promotion (`k_outlier_ratio=0.625`):** Promotes the top $62.5\%$ high-variance Key channels per block to 4-bit via a 2-bit residual, compresses the remaining $37.5\%$ Keys and per-token Values to 2-bit, and keeps a 64-token FP16 tail, achieving an effective bit-width of $3.16\text{ bpw}$.
- **GQA-Packed Metal FlashDecode:** Groups $G = H_q / H_{\text{kv}}$ query heads per threadgroup, loading packed `uint32` quantized KV blocks directly into threadgroup SRAM and unpacking in-register, completely avoiding DRAM dequantization.

### 3.5 Leakage-Free 3-Stage MOHAWK Progressive Distillation
Converting quadratic attention models into sub-quadratic linear-time state space models (Mamba-2 SSD) requires progressive knowledge transfer. `v0.7.0` implements a 3-stage distillation pipeline:
- **Stage 0 (Matrix Orientation Warm-Start):** Solves Ridge-regularized Procrustes normal equations between teacher attention projection blocks and student SSD input/output projections, aligning initial matrix representations ($0.012 \rightarrow 0.367$ cosine).
- **Stage 1 (Hidden-State Alignment):** Trains SSM mixer parameters to minimize Mean Squared Error (MSE) against frozen teacher layer representations.
- **Stage 2 (End-to-End Distillation):** Optimizes student parameters over a combined Cross-Entropy and Kullback–Leibler divergence objective against teacher output logits:
  $$\mathcal{L} = (1 - \alpha) \mathcal{L}_{\text{CE}}(\hat{\mathbf{y}}, \mathbf{y}) + \alpha T^2 \mathcal{D}_{\text{KL}}(\sigma(\mathbf{z}_{\text{teacher}} / T) \,\|\, \sigma(\mathbf{z}_{\text{student}} / T))$$

---

## 4. Comprehensive Empirical Verification Results

All measurements cited below are extracted verbatim from the reproducible artifact [`benchmarks/v07_rigorous_results.json`](benchmarks/v07_rigorous_results.json), executed on an **`Apple Silicon Unified GPU (applegpu_g14g, 8 GB)`** running macOS 26.2, Python 3.12.16, `mlx 0.32.4`, and `mlx-lm 0.32.2`.

### 4.1 Real Pretrained LLM Weight Compression

#### `Qwen/Qwen2.5-0.5B-Instruct`
*Full WikiText-2 Test Set: $301,680$ tokens at context length $2048$. Held-out technical prose: $2,255$ tokens. Timings: 5-run median $\pm$ IQR.*

| Variant | Linear BPW | Model BPW | Weight MB | WT2 PPL ($301\text{k}$) | Held-Out KL | Decode tok/s (IQR) | Effective BW |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16` | 16.00 | 16.00 | 942.3 | 14.42 | 0.0000 | 77.7 ± 1.3 | 76.8 GB/s |
| `mlx_native_4bit` | 4.50 | 5.60 | 330.0 | 16.80 | 0.2579 | 153.3 ± 3.3 | 53.1 GB/s |
| `mlx_lm_awq_4bit` | 4.50 | 5.60 | 330.0 | 16.06 | 0.1888 | 173.4 ± 0.6 | 60.0 GB/s |
| **`xfermat_4bit`** | **4.50** | **5.60** | **330.0** | **15.20** | **0.1579** | **181.8 ± 3.9** | **62.9 GB/s** |
| `mlx_native_3bit` | 3.50 | 4.88 | 287.4 | 39.12 | 1.3222 | 154.2 ± 0.7 | 46.5 GB/s |
| `mlx_lm_awq_3bit` | 3.50 | 4.88 | 287.4 | 23.27 | 0.8479 | 147.7 ± 5.4 | 44.5 GB/s |
| **`xfermat_3bit`** | **3.50** | **4.88** | **287.6** | **17.99** | **0.6059** | **143.0 ± 5.7** | **43.1 GB/s** |
| `xfermat_mixed_2_3bit` | 2.65 | 4.26 | 251.3 | 41.16 | 2.4297 | 135.4 ± 5.0 | 35.7 GB/s |
| `mlx_native_2bit` | 2.50 | 4.16 | 244.7 | 56956.39 | 8.0679 | 159.4 ± 3.2 | 40.9 GB/s |
| `xfermat_2bit_e2e_qp` | 2.50 | 4.16 | 244.9 | 79.36 | 3.8786 | 152.3 ± 5.8 | 39.1 GB/s |
| `xfermat_vptq_2bit_pv` | 2.26 | 3.98 | 234.6 | 26.73 | 1.6542 | 74.4 ± 0.9 | 18.3 GB/s |

#### `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
*WikiText-2 Test Set: $65,504$ tokens at context length $2048$. Untied vocabulary matrix ($32,000 \times 2048$).*

| Variant | Linear BPW | Model BPW | Weight MB | WT2 PPL ($65\text{k}$) | Held-Out KL | Decode tok/s (IQR) | Effective BW |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16` | 16.00 | 16.00 | 2098.2 | 8.57 | 0.0000 | 38.2 ± 9.1 | 84.0 GB/s |
| `mlx_native_3bit` | 4.29 | 4.54 | 595.8 | 10.97 | 0.3746 | 97.9 ± 2.2 | 61.2 GB/s |
| `mlx_lm_awq_3bit` | 3.82 | 4.10 | 537.2 | 10.35 | 0.3310 | 120.7 ± 2.9 | 68.0 GB/s |
| `xfermat_4bit_head8` | 4.75 | 4.98 | 652.8 | 8.85 | 0.0869 | 110.1 ± 2.2 | 75.4 GB/s |
| `xfermat_3bit_bf16head` | 4.29 | 4.54 | 596.1 | 9.62 | 0.3880 | 61.4 ± 4.5 | 38.4 GB/s |
| **`xfermat_3bit_head8`** | **3.82** | **4.10** | **537.5** | **9.62** | **0.3876** | **98.0 ± 6.7** | **55.2 GB/s** |
| `xfermat_mixed_2_3bit_head8` | 3.02 | 3.35 | 439.3 | 15.63 | 1.9223 | 136.6 ± 3.2 | 62.9 GB/s |

*Key finding: Quantizing the untied vocabulary projection with `--head-bits 8` (`xfermat_3bit_head8`) fixes xFermat's untied-head bottleneck by **$+59.5\%$** ($61.4 \rightarrow 98.0\text{ tok/s}$) with identical perplexity ($9.618$ vs $9.619$, beating native $10.97$ and AWQ $10.35$, while AWQ decodes at $120.7\text{ tok/s}$).*

#### `Qwen/Qwen2.5-1.5B-Instruct`
*WikiText-2 Test Set: $65,504$ tokens at context length $2048$.*

| Variant | Linear BPW | Model BPW | Weight MB | WT2 PPL ($65\text{k}$) | Held-Out KL | Decode tok/s (IQR) | Effective BW |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16` | 16.00 | 16.00 | 2944.4 | 9.96 | 0.0000 | 25.8 ± 0.1 | 79.8 GB/s |
| `mlx_native_4bit` | 4.50 | 5.11 | 939.6 | 10.77 | 0.1946 | 71.5 ± 2.3 | 70.4 GB/s |
| `mlx_lm_awq_4bit` | 4.50 | 5.11 | 939.6 | 10.67 | 0.1262 | 50.0 ± 4.0 | 49.3 GB/s |
| **`xfermat_4bit`** | **4.50** | **5.11** | **939.6** | **10.34** | **0.1266** | **67.0 ± 2.5** | **66.1 GB/s** |
| `mlx_native_3bit` | 3.50 | 4.26 | 783.4 | 17.75 | 0.9850 | 49.2 ± 2.2 | 40.5 GB/s |
| `mlx_lm_awq_3bit` | 3.50 | 4.26 | 783.4 | 13.02 | 0.5846 | 55.9 ± 5.2 | 45.9 GB/s |
| **`xfermat_3bit`** | **3.50** | **4.26** | **783.9** | **11.48** | **0.4868** | **54.0 ± 4.4** | **44.4 GB/s** |
| `xfermat_mixed_2_3bit` | 2.65 | 3.54 | 651.1 | 20.27 | 2.5004 | 58.3 ± 4.9 | 39.8 GB/s |
| **`xfermat_vptq_2bit`** | **2.26** | **3.20** | **589.0** | **16.63** | **1.7790** | **34.4 ± 3.9** | **21.2 GB/s** |

*(Note: On `Qwen2.5-1.5B-Instruct`, NaN-guarded `xfermat_vptq_2bit` achieves $16.63$ WikiText-2 PPL at $589.0\text{ MB}$ [$5.00\times$ compression]—lower WT2 PPL than `mlx_native_3bit` [$17.75$ @ $783.4\text{ MB}$], while `mlx_native_3bit` retains better held-out KL [$0.985$ vs $1.779$], MC average [$58.0\%$ vs $51.0\%$], and decode speed [$49.2$ vs $34.4\text{ tok/s}$].)*

#### `Qwen/Qwen2.5-3B-Instruct`
*WikiText-2 Test Set: $65,504$ tokens at context length $2048$. Working set threshold: $5.33\text{ GiB}$.*

| Variant | Linear BPW | Model BPW | Weight MB | WT2 PPL ($65\text{k}$) | Held-Out KL | Decode tok/s (IQR) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `bf16` | 16.00 | 16.00 | 5886.0 | — | — | — | **OOM (Exceeds 5.33 GiB limit)** |
| `mlx_native_3bit` | 3.50 | 4.01 | 1473.4 | 180.84 | 4.4302 | 24.5 ± 1.2 | Extreme Degeneracy ($180.8$ PPL) |
| **`xfermat_4bit`** | **4.50** | **4.90** | **1804.1** | **9.43** | **0.1113** | **27.8 ± 3.1** | **Unlocked within 1.80 GB** ($52.6\text{ GB/s}$) |
| **`xfermat_3bit`** | **3.50** | **4.01** | **1474.2** | **10.42** | **0.4336** | **29.1 ± 2.2** | **Unlocked within 1.47 GB** ($45.0\text{ GB/s}$) |
| **`xfermat_mixed_2_3bit`** | **2.65** | **3.24** | **1193.0** | **16.01** | **1.9546** | **56.9 ± 0.3** | **High Throughput** ($71.2\text{ GB/s}$) |

---

### 4.2 Standardized Multiple-Choice Reasoning Benchmarks

Evaluation performed across 4 canonical reasoning tasks ($n=100$ random held-out samples per task, reporting normalized accuracy $\pm \text{stderr}$):
- **ARC-Easy:** Science question answering (grade school).
- **ARC-Challenge:** Hard science questions requiring multi-hop reasoning.
- **PIQA:** Physical Interaction Question Answering.
- **HellaSwag:** Commonsense sentence continuation reasoning.

| Model & Compression Variant | ARC-Easy ($n=100$) | ARC-Challenge ($n=100$) | PIQA ($n=100$) | HellaSwag ($n=100$) |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B` BF16 Baseline** | 57.0% ± 5.0% | 35.0% ± 4.8% | 75.0% ± 4.3% | 59.0% ± 4.9% |
| `Qwen2.5-0.5B` `mlx_native_4bit` | 54.0% ± 5.0% | 38.0% ± 4.9% | 74.0% ± 4.4% | 55.0% ± 5.0% |
| `Qwen2.5-0.5B` `mlx_lm_awq_4bit` | 56.0% ± 5.0% | 28.0% ± 4.5% | 70.0% ± 4.6% | 55.0% ± 5.0% |
| **`Qwen2.5-0.5B` `xfermat_4bit`** | **61.0% ± 4.9%** | **34.0% ± 4.7%** | **74.0% ± 4.4%** | **57.0% ± 5.0%** |
| `Qwen2.5-0.5B` `mlx_native_3bit` | 53.0% ± 5.0% | 28.0% ± 4.5% | 62.0% ± 4.9% | 47.0% ± 5.0% |
| `Qwen2.5-0.5B` `mlx_lm_awq_3bit` | 56.0% ± 5.0% | 27.0% ± 4.4% | 65.0% ± 4.8% | 51.0% ± 5.0% |
| **`Qwen2.5-0.5B` `xfermat_3bit`** | **53.0% ± 5.0%** | **34.0% ± 4.7%** | **71.0% ± 4.5%** | **54.0% ± 5.0%** |
| `Qwen2.5-0.5B` `xfermat_mixed_2_3bit` | 45.0% ± 5.0% | 23.0% ± 4.2% | 55.0% ± 5.0% | 40.0% ± 4.9% |
| `Qwen2.5-0.5B` `xfermat_vptq_2bit_pv` | 47.0% ± 5.0% | 22.0% ± 4.1% | 62.0% ± 4.9% | 47.0% ± 5.0% |
| **`TinyLlama-1.1B` BF16 Baseline** | 52.0% ± 5.0% | 35.0% ± 4.8% | 80.0% ± 4.0% | 67.0% ± 4.7% |
| `TinyLlama-1.1B` `mlx_lm_awq_3bit` | 52.0% ± 5.0% | 32.0% ± 4.7% | 71.0% ± 4.5% | 69.0% ± 4.6% |
| **`TinyLlama-1.1B` `xfermat_3bit_head8`** | **50.0% ± 5.0%** | **29.0% ± 4.5%** | **75.0% ± 4.3%** | **67.0% ± 4.7%** |
| **`Qwen2.5-1.5B` BF16 Baseline** | 78.0% ± 4.1% | 46.0% ± 5.0% | 81.0% ± 3.9% | 73.0% ± 4.4% |
| `Qwen2.5-1.5B` `mlx_lm_awq_3bit` | 68.0% ± 4.7% | 42.0% ± 4.9% | 74.0% ± 4.4% | 66.0% ± 4.7% |
| **`Qwen2.5-1.5B` `xfermat_3bit`** | **64.0% ± 4.8%** | **36.0% ± 4.8%** | **78.0% ± 4.1%** | **66.0% ± 4.7%** |
| **`Qwen2.5-1.5B` `xfermat_vptq_2bit`** | **56.0% ± 5.0%** | **30.0% ± 4.6%** | **65.0% ± 4.8%** | **53.0% ± 5.0%** |
| **`Qwen2.5-3B` `xfermat_4bit`** | — | **45.0% ± 5.0%** | — | **76.0% ± 4.3%** |
| **`Qwen2.5-3B` `xfermat_3bit`** | — | **40.0% ± 4.9%** | — | **73.0% ± 4.4%** |
| `Qwen2.5-3B` `mlx_native_3bit` | — | 24.0% ± 4.3% | — | 31.0% ± 4.6% |

---

### 4.3 Long-Context KIVI KV-Cache Scaling & Passkey Retrieval

Live LLM evaluation performed using `Qwen/Qwen2.5-1.5B-Instruct` across context windows up to $16,384$ tokens ($16K$).

| Cache Configuration | Ctx Len | Full WT2 PPL | Tail WT2 PPL | KV Cache MB | Effective BPW | Passkey Retrieval | Decode tok/s (IQR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP16 KV Baseline** | $4K$ | 10.58 | 10.03 | 112.0 MB | 16.0 bpw | **5/5 (100%)** | 51.9 ± 1.6 |
| **`xfermat_kivi_mixed` (3.16 bpw)** | $4K$ | **11.14** | **10.64** | **22.2 MB** | **3.16 bpw** | **5/5 (100%)** | **42.9 ± 1.0** |
| `xfermat_kivi_4bit` | $4K$ | 14.02 | 13.84 | 31.5 MB | 4.50 bpw | 2/5 (40%) | 48.4 ± 4.0 |
| `xfermat_kivi_pure2bit` | $4K$ | 64.35 | 78.90 | 17.5 MB | 2.50 bpw | 0/5 (0%) | 53.0 ± 0.7 |
| `per_token_2bit_baseline` | $4K$ | 41622.45 | 43853.81 | 17.5 MB | 2.50 bpw | 0/5 (0%) | 46.7 ± 2.0 |
| **FP16 KV Baseline** | $8K$ | 9.93 | 9.93 | 224.0 MB | 16.0 bpw | **5/5 (100%)** | 43.6 ± 1.7 |
| **`xfermat_kivi_mixed` (3.16 bpw)** | $8K$ | **10.51** | **10.54** | **44.3 MB** | **3.16 bpw** | **5/5 (100%)** | **43.3 ± 1.0** |
| `xfermat_kivi_4bit` | $8K$ | 13.87 | 14.18 | 63.0 MB | 4.50 bpw | 4/5 (80%) | 42.1 ± 0.8 |
| `xfermat_kivi_pure2bit` | $8K$ | 53.64 | 60.01 | 35.0 MB | 2.50 bpw | 0/5 (0%) | 37.4 ± 15.3 |
| `per_token_2bit_baseline` | $8K$ | 52166.35 | 53831.66 | 35.0 MB | 2.50 bpw | 0/5 (0%) | 45.1 ± 0.5 |
| **FP16 KV Baseline** | $16K$ | — | — | 448.0 MB | 16.0 bpw | **5/5 (100%)** | — |
| **`xfermat_kivi_mixed` (3.16 bpw)** | $16K$ | — | — | **88.6 MB** | **3.16 bpw** | **5/5 (100%)** | — |
| `xfermat_kivi_4bit` | $16K$ | — | — | 126.0 MB | 4.50 bpw | 1/5 (20%) | — |
| `xfermat_kivi_pure2bit` | $16K$ | — | — | 70.0 MB | 2.50 bpw | 0/5 (0%) | — |
| `per_token_2bit_baseline` | $16K$ | — | — | 70.0 MB | 2.50 bpw | 0/5 (0%) | — |

#### Fused Metal GQA Decode Microbenchmarks
*Evaluating single-token decode latency ($L_q = 1$) against native Apple Silicon SDPA (`mx.fast.scaled_dot_product_attention`):*

| Shape Target | Apple SDPA FP16 (ms) | Fermat 4-Bit GQA (ms) | Fermat Mixed 3.16b (ms) | Max Verified Speedup |
| :--- | :---: | :---: | :---: | :---: |
| $G=7, D=64, L=2048$ | 0.0899 ms | 0.1789 ms | 0.1379 ms | 0.65× vs SDPA |
| **$G=7, D=64, L=4096$** | **0.1973 ms** | **0.0843 ms** | **0.1290 ms** | **2.34× faster vs SDPA** |
| $G=7, D=64, L=8192$ | 0.2041 ms | 0.1481 ms | 0.1747 ms | **1.38× faster vs SDPA** |
| $G=7, D=64, L=16384$ | 0.2421 ms | 0.1815 ms | 0.2543 ms | **1.33× faster vs SDPA** |
| $G=6, D=128, L=8192$ | 0.1834 ms | 0.2504 ms | 0.2728 ms | 0.73× vs SDPA (pure 2b: 1.00×) |
| $G=6, D=128, L=16384$ | 0.2942 ms | 0.3167 ms | 0.4386 ms | 0.93× vs SDPA (pure 2b: 1.14×) |

---

### 4.4 Structured Microkernel & Modular GEMM Performance

#### Pillar 1: Exact Signed 150-Bit Garner CRT Modular FP64 GEMM
*Evaluating numerical error and execution latency across dense and ill-conditioned matrix distributions:*
- **Standard $1024 \times 1024$ IID Matrix Multiplication:**
  - `cpu_fp64_blas`: $7.54\text{ ms}$ (median), relative Frobenius error $0.0$.
  - `gpu_fp32_baseline`: $3.64\text{ ms}$ (median), relative Frobenius error $5.74 \times 10^{-7}$.
  - `gpu_150bit_ozaki2`: $53.1\text{ ms}$ ($53.14\text{ ms}$), relative Frobenius error **$1.07 \times 10^{-15}$**.
  - `gpu_150bit_ozaki_crt_sliced`: $323.0\text{ ms}$ ($322.95\text{ ms}$), relative Frobenius error **$1.07 \times 10^{-15}$**.
- **Ill-Conditioned $\kappa = 10^{12}$ Matrix Multiplication ($512 \times 512$):**
  - `gpu_fp32_baseline`: relative error vs 50-digit exact reference = **$1723.2$** (complete numerical loss).
  - `cpu_fp64_blas`: relative error vs 50-digit exact reference = $2.92 \times 10^{-6}$.
  - `gpu_150bit_ozaki2`: relative error vs 50-digit exact reference = $4.45 \times 10^{-8}$.
  - `gpu_150bit_ozaki_crt_sliced`: relative error vs 50-digit exact reference = **$0.0$** (exact mathematical agreement with arbitrary-precision ground truth).

#### Zero-Barrier Register-Shuffle Fast Walsh–Hadamard Transform (FWHT)
*Comparing register-shuffle FWHT against 8-barrier threadgroup SRAM and dense unrolled matrix multiplication:*

| Matrix Dimension | Register Shuffle (ms) | 8-Barrier SRAM (ms) | Dense H256 Fallback (ms) | Speedup vs Dense | Speedup vs SRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $512 \times 4096$ | **0.0936 ms** (68 MB) | 0.1611 ms (68 MB) | 0.4251 ms (132 MB) | **4.54×** | **1.72×** |
| $1024 \times 4096$ | **0.1922 ms** (136 MB) | 0.3254 ms (136 MB) | 0.8836 ms (264 MB) | **4.60×** | **1.69×** |

#### Fused SwiGLU + RHT Kernel
- **Shape:** $[256, 8960]$, block size $256$.
- **Naive 2-Operator Execution (SiLU-Mul + Separate RHT):** $0.3882\text{ ms}$ ($156.95\text{ MB}$ peak memory).
- **xFermat `fused_swiglu_rht`:** **$0.1812\text{ ms}$** ($86.95\text{ MB}$ peak memory).
- **Verified Advance:** **$2.14\times$ speedup**, $-44.6\%$ reduction in intermediate memory traffic.

#### Vectorized VQ4 Metal GEMV ($4096 \times 4096$)
*SRAM codebook-resident vector-quantized matrix-vector multiplication:*

| Batch / Tokens $M$ | VQ4 GEMV Latency | Achieved Bandwidth | Dense FP16 GEMV | Speedup vs Dense |
| :---: | :---: | :---: | :---: | :---: |
| **$M = 1$ (Decode)** | **0.1044 ms** | **45.36 GB/s** | 0.3976 ms | **3.81× faster** |
| **$M = 4$** | **0.1716 ms** | **27.89 GB/s** | 0.4481 ms | **2.61× faster** |
| $M = 8$ | 0.4162 ms | 11.65 GB/s | 0.4582 ms | 1.10× faster |
| $M = 16$ | 1.1437 ms | 4.36 GB/s | 0.4661 ms | *0.41× (Autotuner routes to dense)* |
| $M = 64$ | 1.6521 ms | 3.49 GB/s | 0.8662 ms | *0.52× (Autotuner routes to dense)* |

---

### 4.5 MOHAWK Distillation & Pretrained Hybrid Scaling

#### Synthetic Equal-Compute Distillation Benchmark
*Comparing 3-stage MOHAWK against scratch training under identical compute ($180$ optimization steps):*

| Architecture Configuration | Optimization Method | Total Steps | Val Perplexity | KL vs Teacher |
| :--- | :--- | :---: | :---: | :---: |
| Teacher Attention (694k params) | Full Precision AdamW | 240 steps | 4.23 PPL | 0.000 |
| **Dense 3:1 Hybrid (700k params)** | **MOHAWK 3-Stage** | **180 steps** (30/60/90) | **3.71 PPL** | **0.320** |
| Dense 3:1 Hybrid (700k params) | From Scratch AdamW | 180 steps | 5.54 PPL | 2.757 |
| **Monarch 3:1 Hybrid (103k params)** | **MOHAWK 3-Stage** | **180 steps** (30/60/90) | **4.88 PPL** | **0.511** |
| Monarch 3:1 Hybrid (103k params) | From Scratch AdamW | 180 steps | 5.98 PPL | 2.884 |

#### Real Pretrained Model Conversion: `Qwen/Qwen2.5-0.5B-Instruct`
- **Conversion Topology:** 6 of 24 Transformer layers replaced with Mamba-2 SSD linear state space mixers (layers 3, 7, 11, 15, 19, 23).
- **Teacher FP16 Validation Perplexity:** $12.50$ (measured on $3 \times 256$ token validation subset).
- **Student Initialization Perplexity (Stage 0):** $129.96$ ($0.012 \rightarrow 0.367$ orientation cosine).
- **Student Hidden-Alignment Perplexity (Stage 1):** $24.72$.
- **Student Final Distilled Perplexity (Stage 2):** **$14.46$** (KL divergence vs teacher $0.575$, peak GPU memory $6617.6\text{ MB}$).
- **$8K$ Context Memory Savings:** Teacher KV cache $96.0\text{ MB}$; Hybrid model total cache $72.42\text{ MB}$ ($72.0\text{ MB}$ remaining attention KV $+ 0.42\text{ MB}$ recurrent SSD states), achieving **$-24.56\%$ KV cache reduction** ($72.42\text{ MB}$ vs $96.0\text{ MB}$).

---

### 4.6 `v0.8.0` Advances: SIMDgroup `D=128` KIVI, Cayley R1 + Blockwise STE QAT & Speculative Decoding

All protocol-normalized `v0.8.0` measurements below are extracted verbatim from [`benchmarks/v08_rigorous_results.json`](benchmarks/v08_rigorous_results.json) (5-trial interleaved ABBA `median ± IQR`, `mlx 0.32.4`, `mlx-lm 0.32.2`, `applegpu_g14g` `8 GB` isolated from `v0.9+` register GEMV dispatch).

#### 1. Fused `D=128` SIMDgroup Mixed-KIVI GQA Kernel & Live E2E Scaling (`v0.8-M1`)
Upgrading `QuantizedKVCache` with `float4`-aligned threadgroup loads, `simd_sum` reductions, causal masking, and tight residual accumulation speeds `G=6, D=128` and `G=7, D=64` decode up to **`2.30×` vs `v0.7`** (`1.02×–1.45×` vs Apple Silicon SDPA) and accelerates live `Qwen2.5-1.5B` `16K` Mixed KIVI (`3.16 bpw`) decode by **`+52.5%` vs `v0.7`** (**`+20.1%` faster than uncompressed FP16 KV**) while preserving **`5/5` (`100%`) Passkey** recall at **`88.59 MB`** (`5.06×` vs `448.0 MB` FP16, `1,561.3 MB` peak):

| Shape Target (`G=6, D=128` / `G=7, D=64`) | `v0.7` Mixed (ms) | **`v0.8` Mixed 3.16b (ms)** | **`v0.8` 4-Bit (ms)** | Apple SDPA (ms) | Speedup (`v0.8` Mixed vs `v0.7` / vs SDPA) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $G=6, D=128, L=4096$ | 0.1627 | **0.0940** | **0.0879** (`1.28×`) | 0.1124 | **1.73× vs v0.7** (**1.20× vs SDPA**) |
| $G=6, D=128, L=8192$ | 0.2686 | **0.1396** | **0.1242** (`1.14×`) | 0.1422 | **1.92× vs v0.7** (**1.02× vs SDPA**) |
| $G=6, D=128, L=16384$ | 0.5421 | **0.2359** | **0.1997** (`1.30×`) | 0.2587 | **2.30× vs v0.7** (**1.10× vs SDPA**) |
| $G=7, D=64, L=8192$ | 0.1918 | **0.1104** | **0.0986** (`1.23×`) | 0.1217 | **1.74× vs v0.7** (**1.10× vs SDPA**) |
| $G=7, D=64, L=16384$ | 0.3628 | **0.1785** | **0.1505** (`1.45×`) | 0.2189 | **2.03× vs v0.7** (**1.23× vs SDPA**) |

- **Live End-to-End `Qwen2.5-1.5B-Instruct` (`hadamard_4bit`, 5-run `median ± IQR`):**
  - **$16K$ Context (`ctx_16384`):** FP16 KV `23.02 ± 5.43 tok/s` (`462.0 MB`, `1,689.1 MB` peak); `v0.7` Mixed `18.13 ± 2.89 tok/s` $\rightarrow$ **`v0.8` Mixed `27.64 ± 0.58 tok/s`** (**`1.525×` vs `v0.7`**, **`1.201×` faster than FP16**, `90.32 MB` KV / `1,043.6 MB` peak); `v0.8` 4-bit: **`30.19 ± 1.52 tok/s`** (`1.311×` vs FP16); `16K` Passkey: **`5/5` (`100%`)** @ `88.59 MB` (`3.164 bpw`).
  - **$8K$ & $4K$ Contexts:** `8K` Mixed `29.81 → 33.77 ± 0.83 tok/s` (`1.133×` vs `v0.7`, `46.03 MB`); `4K` Mixed `34.21 → 40.54 ± 2.62 tok/s` (`1.185×` vs `v0.7`, `23.88 MB`). On `Qwen2.5-0.5B-Instruct`, `8K` Mixed improves `63.37 → 73.42 ± 4.06 tok/s` (`1.159×` vs `v0.7`).

#### 2. Learned Cayley $R_1$ Rotation + Memory-Bounded Blockwise STE QAT (`v0.8-M2` + Audit #87)
On full WikiText-2 test splits (`301,680` tokens on `0.5B`, `65,504` on `1.5B`; `wikitext2_ctx: 2048`), disjoint `HELDOUT_KL_TEXTS`, and 4-task MC reasoning (`n=100`):

| Model & Variant (`linear/model bpw`) | Weight MB | Full WT2 PPL (`v0.7 → v0.8`) | Held-Out KL (`v0.7 → v0.8`) | Decode tok/s (`IQR`) | Reload / Peak (Inf / Comp) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0.5B` `vptq_2bit_cayley_qat` (`2.26/3.98`) | 237.7 MB | `79.36 (e2e_qp)` / **29.36** | `1.654 →` **1.604** | **93.0 ± 5.9** (`+25.0%`) | `0.64 s` / `392.6 / 1709.6 MB` |
| `0.5B` `mixed_2_3bit_cayley_qat` (`2.65/4.26`) | 254.4 MB | `41.16 →` **35.05 (`-14.8%`)** | `2.430 →` **2.121 (`-12.7%`)** | `122.2 ± 5.4` | `1.09 s` / `354.7 / 1709.6 MB` |
| `0.5B` `hadamard_3bit_cayley_qat` (`3.50/4.88`) | 290.7 MB | `17.99 →` **17.59** (`vs 23.27 AWQ`) | `0.606 →` **0.554 (`-8.5%`)** | `129.9 ± 2.9` | `0.63 s` / `391.0 / 1709.6 MB` |
| `0.5B` `hadamard_4bit_cayley_qat` (`4.50/5.60`) | 333.1 MB | `15.20 →` **15.18** | `0.158 →` **0.150** | `120.8 ± 9.8` (`ste_qat 166.9`) | `1.40 s` (`0.55 s` STE) |
| `1.5B` `mixed_2_3bit_cayley_qat` (`2.65/3.54`) | 660.1 MB | `20.27 →` **18.85 (`-7.0%`)** | `2.500 →` **1.825 (`-27.0%`)** | **66.9 ± 0.5** (`+14.8%`) | `0.92 s` / `826.4 / 4639.0 MB` |
| `1.5B` `hadamard_3bit_cayley_qat` (`3.50/4.26`) | 792.9 MB | `11.48 →` **11.55** (`ARC-C +4 pts`) | `0.487 → 0.559` | **75.3 ± 5.0** (`+39.5%`) | `0.87 s` / `959.2 / 4645.6 MB` |

On the faster `8,192`-tok WT2 slice ablation (`v0.8-M2` Audit #87, `< 1.91 GB` peak), Cayley+QAT also cuts `vptq_2bit` slice PPL `-36.1%` (`63.80 → 40.74`, KL `-16.7%`) and `hadamard_2bit` `-29.8%` (`62.76 → 44.08`). Note: `1.5B` offline Cayley+QAT compile transiently peaks at `4.64 GB` while saved runtime checkpoints run under `0.96 GB`.

#### 3. Lossless Speculative & Self-Speculative Decoding (`v0.8-M3`)
`speculative_generate` and `xfermat run --speculative` pair `O(1)` / block-boundary KV rollback (`PreallocatedKVCache`, `QuantizedKVCache`, `FermatKIVICache`) with `mx.async_eval` draft pipelining, `wired_limit`, exact greedy verification, and Leviathan/Chen rejection sampling. Across `Qwen2.5-0.5B-Instruct (4-bit)` drafting for `Qwen2.5-1.5B-Instruct (4-bit)` (`1.52–1.56 GB` peak) and `Qwen2.5-3B-Instruct (4-bit)` (`2.47–2.51 GB` peak):
- **Parity & Normalized `v0.8` Structured Code (`K=5`, `benchmarks/v08_rigorous_results.json`):** `lossless_greedy_parity = True` (exact bit-for-bit token match vs `mlx_lm.stream_generate` on identical chat-templated prompts) at `80.0%` acceptance (`5.00` tok/step, `1,517.1 MB` peak): **`53.28 ± 1.46 tok/s`** dual-model vs **`71.19 ± 2.78 tok/s`** vanilla `mlx_lm` (`0.748×` due to the `8 GB` `M=1` GEMV vs `M=6` GEMM crossover) and `16.65 ± 0.24 tok/s` untrained half-depth `self_speculative` (`3.20×` over self-spec).
- **Additional `v0.8-M3` Roofline Telemetry (`applegpu_g14g`, 8 GB):** Cold single-run `1.5B_4b` structured code peaked at `67.20 vs 56.65 tok/s` (`91.7%` accept); general `1.5B_4b` ($K=2$) measured `27.04` vs `49.60 tok/s` (`0.545×`); `3B_4b` (`K=2`): `12.86` vs `19.33 tok/s` (`0.665×`); `1.5B_BF16` (`K=5`, `3.59 GB` peak): **`20.69` vs `20.61 tok/s`** (`1.004×`, beating `mlx_lm` `18.68 tok/s`).

### 4.7 `v0.9.0` Advances: Register 2/3-Bit GEMV & `32K` SIMD Flash-KIVI Chunked Prefill ([`benchmarks/v09_rigorous_results.json`](benchmarks/v09_rigorous_results.json))

All `v0.9.0` measurements below are extracted verbatim from [`benchmarks/v09_rigorous_results.json`](benchmarks/v09_rigorous_results.json) (7-trial interleaved ABBA `median ± IQR` kernels / 5-depth `32K` Passkey & sustained decode on `applegpu_g14g` `8 GB` with `FERMAT_TESTING=1`):

#### 1. Fused Metal 2/3-Bit & R4 Register GEMV Microkernels (`v0.9-M1`)
Custom `mx.fast.metal_kernel` register-unpacking 2-bit and 3-bit (`group_size=64`) kernels (`_get_register_quant_gemv_kernel`, `_get_fused_r4_register_gemv_kernel`) accumulate intra-group dot products and activation sums in FP32 while loading `half4` vectors on `float16`, routed via [`FermatEngine`](src/fermat/engine.py) paired ABBA autotuning (`10%` hysteresis; `15%` at unfused `M=1`).
- **Shape Speedups (`float16`, 7-trial ABBA `median ± IQR`, `1.116 GB` peak GPU):** Unfused `(11008→2048)` 3-bit `M=2` **`1.401×`** (`0.9966±0.6329 → 0.7112±0.3820 ms`, `reg_sg2`), `M=4` **`1.217×`** (`0.7959 → 0.6539 ms`, `reg_sg4`), `(2048→11008)` 3-bit `M=4` **`1.275×`** (`1.0597 → 0.8313 ms`), `(8960→1536)` 3-bit `M=4` **`1.212×`** (`0.9567 → 0.7892 ms`), `(3584→18944)` 3-bit `M=4` **`1.175×`** (`1.6223 → 1.3804 ms`); fused online-R4 `M=4` `(8960→1536)` **`1.188×`** (`0.5796 → 0.4880 ms`), `(1536→8960)` **`1.186×`** (`0.7675 → 0.6471 ms`), `(3584→18944)` **`1.170×`** (`1.6159 → 1.3809 ms`), all at `cos = 1.0` (`max_err <= 0.003906`). On native-fast shapes (`(1536→8960)` 2b `M=2`, `(2048→2048)` 2b `M=1`) and `bfloat16`, the autotuner cleanly retains `native` dispatch with zero regression.
- **Live Model `M=4` & Runtime Decode (`< 1.59 GB` peak GPU, 48-token `greedy_parity=True`):** `Qwen2.5-3B` scalar 3b `M=4` **`1.193×`** (`63.67 → 53.36 ms`, `48`-tok E2E `28.46 → 33.22 tok/s`, `1.583 GB`), `Qwen2.5-1.5B` `HadamardQuantLinear` online-R4 3b `M=4` **`1.147×`** (`32.89 → 28.67 ms`, `0.868 GB`), `Qwen2.5-1.5B` scalar 3b `M=4` **`1.139×`** (`32.45 → 28.50 ms`, `0.867 GB`), `Qwen2.5-1.5B` `mixed_2_3bit` `M=4` **`1.126×`** (`33.29 → 29.55 ms`, `48`-tok E2E `50.53 → 57.57 tok/s`, `0.729 GB`), and `Qwen2.5-0.5B` `hadamard_4bit` **`180.64 ± 10.82 tok/s`** vs `76.91 ± 0.97 tok/s` BF16 (**`2.349×`**, `0.419 GB` peak).

#### 2. Zero-Materialization SIMD Flash-KIVI `32K` Chunked Prefill & Hybrid Scaling (`v0.9-M2`)
Replacing full-sequence FP16 KV materialization during chunked prefill with hardware `simdgroup_half8x8` Flash-KIVI (`_get_kivi_flash_simd_prefill_kernel` for `L_q >= 8` + `_get_kivi_flash_prefill_kernel` for `1 < L_q < 8`) and bounded `chunked_prefill_with_cache(..., chunk_size=512)` unlocks `32,768`-token inference inside the `2.5 GB` 8 GB Apple Silicon budget:

| Workload / Config (`chunk=512` unless noted) | Passkey Recall | Prefill / Decode Speed | KV Memory | Peak GPU RAM |
| :--- | :---: | :---: | :---: | :---: |
| `Qwen2.5-1.5B` 3b `8K` Single-Shot FP16 KV (`v0.9-M2`) | — | `597.2 tok/s` | `224.0 MB` (`16.0 bpw`) | `4.611 GB` |
| `Qwen2.5-1.5B` 3b `8K` `chunk=512` FP16 KV (`v09_rigorous`) | — | `644.74 tok/s` prefill | `224.0 MB` (`16.0 bpw`) | `1.7935 GB` |
| `Qwen2.5-1.5B` 3b `8K` `chunk=512` SIMD Flash-KIVI `3.16b` (`k_gs=64`) | — | `353.10 tok/s` prefill | `44.3 MB` (`3.164 bpw`) | **`1.5360 GB`** |
| `Qwen2.5-1.5B` 3b `8K` `chunk=512` SIMD Flash-KIVI `3.41b` (`k_gs=32`) | — | `274.71 tok/s` prefill | `47.8 MB` (`3.414 bpw`) | **`1.5360 GB`** |
| **`Qwen2.5-1.5B` calibrated `hadamard_4bit` `32K` KIVI `3.42b` (`k_gs=32`)** | **`5/5` (100%)** | `105.75 ± 25.05` prefill / **`26.81 ± 1.01`** dec (`13.45` short) | **`191.32 MB`** (`4.68×` vs `896 MB` FP16) | **`1.6372 GB`** |
| `Qwen2.5-1.5B` uncalibrated `3b` RTN `32K` KIVI `3.42b` (`k_gs=32`) | `0/5` (RTN rep. boundary) | `129.24` prefill / `14.49 ± 2.94` dec | `191.62 MB` (`4.68×`) | **`1.5361 GB`** |
| `Qwen3-4B` 4b `8K` KIVI 3.44b (`v0.9-M2` oversized boundary) | `1/1` (`73914`) | `32.5` pref / `2.9` dec | `248.5 MB` | `2.825 GB` (`> 2.5 GB`) |
| `FermatModel` 3:1 Hybrid (`8L`, `32K + 16`, KIVI `3.16b` / `4b`) | — | `1,569.91` (`3.16b`) / `1,791.98 tok/s` (`4b`) | `O(1)` SSD + KIVI | **`0.1159` / `0.1609 GB`** (`0.382` FP16) |

### 4.8 `v1.0.0` Advances: Persistent Shape Autotuner Cache & Multi-Family Verification (`v1.0-M1`, [`benchmarks/v10_rigorous_results.json`](benchmarks/v10_rigorous_results.json))

#### 1. Hardware-Keyed Persistent Shape Autotuner Cache (`src/fermat/engine.py`)
`FermatEngine` persists shape autotuner winners (`_real_autotune_cache`, `_complex_autotune_cache`, `_fp64_autotune_cache`, `_quant_gemv_autotune_cache`) atomically via `tempfile` + `os.replace` (default `~/.fermat/autotune_cache.json`, overridable via `cache_path` / `FERMAT_AUTOTUNE_CACHE`, and isolated under `FERMAT_TESTING=1`), namespaced by `(chip_name, mlx_version, fermat_version)` with canonical `mx.Dtype` serialization:
- **Zero-Reprobe Cold-Start Elimination (`N=5` isolated fresh subprocess pairs):**
  - 3-shape R4 3-bit (`2048/5504`, `v10_multifamily_results.json`): `675.91 ± 43.16 ms` $\rightarrow$ **`1.10 ± 0.05 ms`** (**`614.13×`** startup speedup, `0.284 GB` peak GPU).
  - Full 4-shape R4 3-bit (`2048/5504/8960->1536`, `v10_rigorous_results.json`): `832.25 ± 31.20 ms` $\rightarrow$ **`7.78 ± 8.33 ms`** warm reload + call (**`106.97×`** startup speedup, **`0` warm re-probes**, `0.3049 GB` peak GPU).

#### 2. Multi-Family HF, Mistral SWA & Normalized Runtime Flagships (`< 2.5 GB` Peak GPU)
| Model / Workload (`benchmarks/v10_rigorous_results.json`) | KV / Weight Mode | Accuracy / Quality | Decode / Speedup (`median ± IQR`) | Peak GPU RAM (`< 2.5 GB`) |
| :--- | :---: | :---: | :---: | :---: |
| `Qwen/Qwen2.5-0.5B-Instruct` (`qwen2`, live) | KIVI 2-bit | Greedy match `True` | `52.48 ± 2.93 tok/s` | **`1.1107 GB`** |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (`llama`, live) | KIVI 4-bit | `0.9990` cos, Greedy `True` | `36.40 ± 0.87 tok/s` | **`2.2924 GB`** |
| `mlx-community/Qwen3-4B-4bit` (`qwen3`, live) | KIVI 4-bit | `0.9990` cos, Greedy `True` | `21.53 ± 2.44 tok/s` | **`2.4786 GB`** |
| Synthetic Mistral SWA (`sliding_window=256`, `L=384`) | KIVI 4b / 2b (`4.92×` R4) | `0.9969` / `0.9570` cos | `303.90 ± 16.54` / `318.71 ± 4.66 tok/s` | **`0.2386 GB`** |
| `Qwen2.5-0.5B` `hadamard_4bit` vs `BF16` (`v1.0` persistent engine) | `4b` vs `BF16` | Exact pipeline | **`139.15 ± 23.63`** vs `65.48 ± 8.46 t/s` (**`2.125×`**) | **`0.4188 GB`** (`0.987` BF16) |
| `Qwen2.5-3B` scalar `3-bit` `M=4` (`FermatEngine`) | `M=4` register GEMV | `greedy_parity=True` | `64.07 ± 0.57` $\rightarrow$ **`53.98 ± 0.59 ms`** (**`1.187×`**) | **`1.5831 GB`** (`33.71 t/s`) |
| `Qwen2.5-1.5B` `hadamard_4bit` `32K` (`32,768` tok, `chunk=512`) | KIVI `3.416 bpw` (`k_gs=32`) | **`5/5` (`100%`) Passkey** | `123.65 ± 15.54` pref / **`18.85 ± 0.51 t/s`** dec (`191.32 MB` KV, `4.68×`) | **`1.6372 GB`** |

### 4.9 `v1.1.0` Advances: `M=5..8` Speculative-Verify Register GEMV & Rigorous Re-Verification ([`benchmarks/v11_specverify_results.json`](benchmarks/v11_specverify_results.json), [`benchmarks/v11_rigorous_results.json`](benchmarks/v11_rigorous_results.json))
Extending register-unpacking 2/3-bit GEMV and fused-R4 kernels to **`M=1..8`** with 4-row activation register sub-tiling inside single weight-fetch blocks (`_emit_x_loads_global` + `_build_16w_dot_body(..., m_range=...)` in `src/fermat/structured.py` + `1 <= m_rows <= 8` cache deserialization in `src/fermat/engine.py`) targets the `K=4` (`M=5`) speculative verification batch:
- **Shape Microbenchmarks (`float16`, interleaved ABBA `median ± IQR`, `cos = 1.000000`):** At **`M=5`**, hysteresis autotuned dispatch achieves **`1.196×`** on online-R4 3-bit `(1536→8960)` (`1.4627 → 1.2234 ms`, `reg_sg2`), **`1.190×`** on online-R4 3-bit `(8960→1536)` (`1.0282 → 0.8641 ms`, `reg_sg4`), **`1.168×`** on rigorous scalar 3-bit `(8960→1536)` (`1.1391 → 0.9751 ms`, `reg_sg2`), **`1.159×`** / **`1.150×`** on scalar 3-bit `(1536→8960)` / `(8960→1536)`, and **`1.086×`** on online-R4 2-bit `(1536→8960)`. At **`M=8`**, MLX native `qmm` reaches near-peak tiled MMA throughput and the 10% hysteresis autotuner cleanly retains `native` on `18/20` `M=8` shapes (`0.6083 GB` peak).
- **Live `M=5` Forward, `0.5B` Runtime & `K=4` Speculative Rigorous Results (`< 1.65 GB` peak GPU, `greedy_parity=True`):**
  - Rigorous protocol-normalized `M=5` forward (`benchmarks/v11_rigorous_results.json`): `Qwen2.5-3B` scalar 3b `M=5` **`1.081×`** (`68.34 ± 1.08 → 63.22 ± 0.62 ms`, `1.5583 GB` peak, `greedy_parity=True`); `Qwen2.5-1.5B` scalar 3b `M=5` **`1.074×`** (`35.43 ± 0.40 → 32.97 ± 0.29 ms`, `0.8362 GB` peak, `greedy_parity=True`); `Qwen2.5-0.5B` `hadamard_4bit` decodes at **`169.0 ± 2.41 tok/s`** (`0.4187 GB`) vs. BF16 **`80.7 ± 1.06 tok/s`** (`0.9956 GB`) = **`2.094×` vs. BF16**.
  - Dual-model speculative re-benchmark (`v11_specverify_results.json`): `1.5B` scalar 3b `M=5` **`1.084×`** (`35.89 → 33.11 ms`, lifting `K=4` spec `41.57 → 46.67 tok/s`, `1.001 GB`), `1.5B` R4 3b `M=5` **`1.054×`** (`41.41 → 39.28 ms`, `1.340 GB`), and `3B` scalar 3b `M=5` **`1.064×`** (`159.32 → 149.71 ms`, `1.640 GB`). End-to-end dual-model `0.5B→1.5B/3B` remains bounded by acceptance rate (`37.5%` / `6.3%` on general prompts) vs direct `M=1` (`77.22` / `20.99 tok/s`).

### 4.10 `v1.1.0` Calibrated `Qwen2.5-3B` 3-Bit `32K` Recovery & `bfloat16` Vectorization ([`benchmarks/v11_32k_calib_results.json`](benchmarks/v11_32k_calib_results.json))
- **Streamed-Calibrated `Qwen2.5-3B` 3-Bit `32K` Passkey Recovery:** Replacing uncalibrated 3-bit RTN (`0/1` Passkey, repetition degeneration at `2.326 GB`) with offline streamed Clip-GPTQ (`hadamard_3bit`, `16,384` disjoint `downstream_samples_v07.json` tokens in `16×1024` blocks, `damp=0.05`, `embed_bits=8`, `fold_r1=True`, `fold_r2=True`, `online_r4=True`, `1.4389 GB` saved weights; `2251.64 s` one-time offline compression at `3.1589 GB` compression peak) restores **`5/5` (`100%`)** exact 5-digit Passkey recall across `[0.10, 0.30, 0.50, 0.70, 0.90]` at **`32,768` tokens** with `chunk_size=512` SIMD Flash-KIVI (`kv_bits=2, k_group_size=32, k_outlier_ratio=0.625`, **`245.81 MB`** KV vs `1,152.0 MB` FP16 = **`4.69×` leaner `3B` `32K` KV**) inside **`2.0187 GB`** inference peak GPU (`50.30 ± 8.73 tok/s` prefill, `1.77 ± 5.45 tok/s` short-stop decode).
- **`bfloat16` GEMV Vectorization Boundary:** Upgrading `_emit_x_loads_global` (`src/fermat/structured.py`) from `vec<T, 4>` scalar unpacking to native Metal `bfloat4` loads + vectorized `float4` tree-sums maintains exact parity (`cosine = 1.0`, `max_err <= 0.003906` across all `24` `2/3-bit`, `M=1,2,4,5` cases) and reaches up to `1.318×` (`3b M=5 1536→8960`) individually, while MLX native `bfloat16` `qmv`/`qmm` remains within the 10% hysteresis margin on **23/24** shapes (retaining `native` at `M=1, 2, 5` with `reg_sg4` selected on `3b M=4 1536→8960`).

### 4.11 `v1.2.0` Advances: Autotuned `16K–32K` Split-K KIVI GQA Decode & `k_gs=64` `32K` Scaling ([`benchmarks/v12_kivi_32k_decode_results.json`](benchmarks/v12_kivi_32k_decode_results.json), [`benchmarks/v12_rigorous_results.json`](benchmarks/v12_rigorous_results.json))
- **`float` SRAM `bfloat16` Decode, Single-Pass Stage-2 Reduction & Persistent Split-K Autotuning (`src/fermat/kv_quant.py`, `src/fermat/engine.py`):**
  - Moving Stage-1 threadgroup `sh_q`, `sh_ks`, `sh_kb` storage to `float` (`bfloat4` loads on `bfloat16`, native `half`/`half4` preserved on `float16`), converting Stage-2 reduction to single-pass online softmax with native vectorized loads, bypassing `B=1, L=1` output `.transpose()` copies, and autotuning `n_splits ∈ {8, 16, 24, 32, 48, 64, 96}` (`>= 10%` hysteresis, persisted under `"kivi_splitk"` in `~/.fermat/autotune_cache.json`) eliminates `vec<T,4>` `bf16` conversion stalls across `8K–32K` (`cosine >= 0.999` verified across `tests/test_kivi_v12.py`).
  - **Split-K Microbenchmarks (`54` ABBA `5×16` rows across `D=128` `Hq=12,16` and `D=64` `Hq=14/2, 32/4`, `< 0.93 GB` peak):** `bf16` `D=128` `32K` kernel latency drops from `5.532 ms` (pre-`v1.2`) to `0.772–0.933 ms` (`1.202×–1.231×` over fixed `sp=32`, up to **`1.088×` faster than SDPA** on `Hq=16 4b k_gs=64`), `fp16` `D=128` hits up to **`1.764×`** vs fixed32 (`16K 2b k_gs=64`, `0.751 ms`) and **`1.254×`** at `32K` (`0.871 ms`, matching SDPA `0.869 ms`), and `D=64` `bf16` hits up to **`1.608×` faster than SDPA** (`Hq=32/4 16K 4b k_gs=64`, `0.527 ms` vs `0.848 ms`).
- **Sustained `32,768`-Token Live `64`-Token Decode (`chunk_size=512`, `3` post-warmup trials, `< 2.5 GB` peak GPU):**
  - **`Qwen/Qwen2.5-3B-Instruct` (`hadamard_3bit`, `1.4389 GB` weights, `2.026 GB` peak GPU):** Switching from `k_gs=32` (`3.414 bpw`, `245.81 MB` KV, `6.8033 ± 4.6049 tok/s`) to `k_gs=64` (`3.164 bpw`, `227.81 MB` KV) yields **`15.1048 ± 0.7682 tok/s`** (**`2.22×`** faster sustained `32K` decode, `92.81 tok/s` prefill, Passkey `1/1` at `depth=0.5`).
  - **`Qwen/Qwen2.5-1.5B-Instruct` (`hadamard_4bit`, `0.9181 GB` weights, `1.5739 GB` peak GPU):** `k_gs=64` (`3.164 bpw`, `177.19 MB` KV) reaches **`21.8971 ± 5.4042 tok/s`** vs **`17.6718 ± 0.738 tok/s`** at `k_gs=32` (`191.19 MB` KV, **`+23.9%`**) while holding **`5/5` (`100%`) Passkey recall**.

### 4.12 `v1.3.0` Advances: Fused Metal KV Quantize+Pack Prefill, Live `4K–32K` Sweep, `65K` WikiText-2 & Multi-Family KIVI ([`benchmarks/v13_kivi_multifamily_32k_results.json`](benchmarks/v13_kivi_multifamily_32k_results.json), [`benchmarks/v13_rigorous_results.json`](benchmarks/v13_rigorous_results.json))
- **Fused Metal K/V Block Quantize+Pack & Pre-Reserved Chunked Prefill (`src/fermat/kv_quant.py`, `tests/test_kivi_v13.py`):** Replacing pure-MLX `_quant_opt_affine` + `take_along_axis`/`put_along_axis` scatters and `step=8` linear block reallocations with coalesced Metal `K` (`_get_kivi_quant_pack_k_mixed_kernel`) + SIMDgroup `V` (`_get_kivi_quant_pack_v_kernel`) quantize+pack kernels and chunk-0 `reserve_blocks` speeds `16K` (`32 × 512`) KV updates **`4.113×`** (`k_gs=32`: `123.01 ± 18.29 → 29.91 ± 5.14 ms`) and **`5.095×`** (`k_gs=64`: `161.27 ± 35.61 → 31.65 ± 0.70 ms`), (`3.119×–4.392×` across `16K–32K` in `v13_rigorous_results.json` @ `0.0703 GiB`), lifting live `Qwen2.5-3B` `4K` warm prefill to **`245.45 tok/s`** (`2.1907 GiB` peak) and holding `504.79×` persistent `kivi_splitk` cache reload (`608.27 → 1.205 ms`).
- **Rigorous End-to-End `0.5B` + `4K–32K` Sweeps (`< 2.5 GiB` Peak GPU):** `Qwen2.5-0.5B` `hadamard_4bit` decodes at **`160.63 ± 16.23 tok/s`** (`0.4177 GiB` pk, `0.3224 GiB` weights) vs. **`73.44 ± 7.14 tok/s`** BF16 (`0.9991 GiB` pk) = **`2.187×`**; live `Qwen2.5-3B` (`hadamard_3bit`, `k_gs=64`, `n=3`) sustains **`12.36 tok/s`** (`4K`, `97.24 t/s` pref, `2.196 GiB`), **`10.69 tok/s`** (`8K`, `84.87 t/s` pref, `2.225 GiB`), and **`10.05 tok/s`** (`16K`, `65.91 t/s` pref, `113.91 MB` KV, `2.280 GiB`); `Qwen2.5-1.5B` `hadamard_4bit` sustains **`16.78 tok/s`** at `16K` (`119.96 t/s` pref, `88.59 MB` KV = `5.06×`, `1.533 GiB` pk) and **`16.97 tok/s`** at `32K` (**`5/5` Passkey**, `178.56 MB`, `1.620 GiB`).
- **Fair `65K` WikiText-2 PPL & Multi-Family Split-K Boundaries (`< 2.5 GiB` Peak GPU):**
  - On `Qwen2.5-3B` `hadamard_3bit` (`16 × 4,096` windows, `65,520` evaluated tokens, `chunk=256`): `FP16 KV` = **`10.0352`** (`2.425 GiB`), `k_gs=32` (`3.414 bpw`) = **`11.0529`** (`2.2327 GiB`), and `k_gs=64` (`3.164 bpw`) = **`11.1361`** (`+0.0832` vs `k_gs=32` while cutting eval time `716.25 → 565.38 s`, `2.2297 GiB`). Across `[0.1, 0.3, 0.5, 0.7, 0.9]` `32K` Passkey on `/tmp/v08_m3_q3b_3b`, `k_gs=64` scores **`4/5` (`80%`)** (`229.58 MB`, `60.83 ± 6.70 tok/s` pref, `9.3773 ± 1.1567 tok/s` dec, `2.3916 GiB`, `depth=0.70` queued for `v1.4-M1`) vs `3/5` (`60%`) at `k_gs=32` (`247.55 MB`, `14.2993 ± 1.2322 tok/s` dec, `2.4092 GiB`).
  - Across model families (`< 2.5 GiB` peak): `Qwen2.5-1.5B` `hadamard_4bit` holds **`5/5` (`100%`) `32K` Passkey** (`16.9713 ± 4.9872 tok/s` dec at `k_gs=64` vs `11.7804` at `k_gs=32`, `1.6198 GiB`), `TinyLlama-1.1B` (`D=64`, `hadamard_4bit`) achieves **`3/3` `2K` Passkey** and **`28.356 ± 1.3737 tok/s`** (`k_gs=32`, `150.22 MB`, `4.69×`) / **`139.22 MB` (`5.06×`)** (`k_gs=64`, `20.0948 ± 1.3036 tok/s`, `1.3361 GiB`) at `32K`, and `Qwen3-4B-4bit` (`D=128`, `QK-norm`, `chunk=32`) passes `6K` Passkey on both `k_gs=32` (`9.2083 tok/s`, `2.4815 GiB`) and `k_gs=64` (`8.4138 tok/s`, `2.4673 GiB`, `5.06×` KV compression), while `8K` `k_gs=32` hits the `2.5414 GiB` `8 GB` hardware boundary.

### 4.13 `v1.4.0` Advances: Unquantized Attention Sinks, Variance Salience, Factored Split-K (`2.03×–2.60×` Live `4K–16K`) & `5/5` `Qwen2.5-3B` `32K` Recovery ([`benchmarks/v14_kivi_salient_results.json`](benchmarks/v14_kivi_salient_results.json), [`benchmarks/v14_rigorous_results.json`](benchmarks/v14_rigorous_results.json))
- **Unquantized Attention Sinks, Variance Salience, Crest Clipping & Factored Split-K (`src/fermat/kv_quant.py`, `tests/test_kivi_v14.py`):**
  - Defaulting `make_kivi_prompt_cache(..., sink_tokens=4, k_salient_metric="var", k_hi_crest_limit=6.5)` retains the first 4 attention-sink positions in native FP16/BF16 (`k_sink`/`v_sink`, fused into both Split-K Stage-2 reduction `fermat_kivi_reduce_res_v14_*` and Flash-KIVI prefill kernels `fermat_kivi_flash_prefill_v14_*` / `fermat_kivi_flash_simd_prefill_v14_*`), selects promoted 4-bit Key channels by variance (`var`) rather than static RMS offset while guarding extreme outlier spikes with `crest=6.5`, and factors `Q·Ks` / `Q·Kb` out of the inner 16-token Split-K loop once per `k_group_size` inside `_get_kivi_gqa_decode_stage1_kernel` (`fermat_kivi_gqa_stage1_v14_*`).
- **`5/5` (`100%`) `Qwen2.5-3B` `32K` Recall & `-0.33` `65K` WikiText-2 Improvement (`< 2.5 GiB` Peak GPU):**
  - On `Qwen2.5-3B-Instruct` (`hadamard_3bit`, `3.189 bpw`, `229.58 MB` `32K` KV = **`5.02×`** vs `1,152 MB` FP16), `v1.4.0` resolves `v1.3`'s `depth=0.7` miss for **`5/5` (`100%`) Passkey recall** across all 5 depths `[0.1, 0.3, 0.5, 0.7, 0.9]`, lifts sustained `32K` 64-tok decode **`+55.0%`** (`9.3773 → 14.5363 ± 1.8159 tok/s`, `79.44 ± 26.57 tok/s` prefill), and lowers peak GPU memory from `2.3916` to **`2.2692 GiB`**. On fair `65,520`-tok `WikiText-2`, `v1.4.0` drops perplexity **`-0.3308` points** (`11.1361 → 10.8053` PPL, `567.62 s`, **`2.1816 GiB`** vs `10.0352` FP16 ref @ `2.425 GiB`).
- **Live `4K–16K` End-to-End Speedups (`2.03×–2.60×` vs `v1.3.0`) & Multi-Family Rigorous Suite (`benchmarks/v14_rigorous_results.json`):**
  - **`Qwen2.5-3B` live sweep (`k_gs=64`, `sink=4`, `var`, `n=3`, `chunk=512`):** `4K` **`219.19 ± 32.22`** pref / **`32.14 ± 10.18 tok/s`** dec (**`2.60×`** vs `v1.3` `12.36`, `30.28 MB` KV, `2.0739 GiB` pk); `8K` **`169.37 ± 4.97`** pref / **`27.02 ± 0.95 tok/s`** dec (**`2.53×`** vs `10.69`, `58.76 MB` KV, `2.1021 GiB` pk); `16K` **`142.7 ± 14.0`** pref / **`20.37 ± 3.31 tok/s`** dec (**`2.03×`** vs `10.05`, `115.71 MB` KV, `2.1576 GiB` pk).
  - **`Qwen2.5-1.5B`, `TinyLlama-1.1B` & `Qwen2.5-0.5B`:** `1.5B` `16K` reaches **`255.44 ± 14.75`** pref / **`34.78 ± 3.34 tok/s`** dec (**`2.07×`** vs `v1.3` `16.78`, `90.0 MB` KV, **`1.5247 GiB`** pk), and `32K` holds **`5/5` Passkey** at **`207.83 ± 0.51`** pref / **`20.9212 ± 0.2531 tok/s`** dec (`178.56 MB` KV = `5.02×`, `1.5757 GiB` pk); `TinyLlama-1.1B` sustains **`238.65`** pref / **`33.7713 ± 1.1165 tok/s`** `32K` decode (`3/3` `2K` Passkey, `140.32 MB` KV = `5.02×`, `1.3361 GiB` pk); `0.5B` `4b` clocks **`159.9 ± 4.46 tok/s`** (`0.4177 GiB`) vs `69.17 ± 2.45 tok/s` BF16 (`0.9991 GiB`) = **`2.312×` vs BF16** (`2.39×` smaller RAM). `sink=4` `16K–32K` KV updates speed up **`2.799×–4.322×`** (`23.56–81.62 ms`, `0.0683 GiB`), and `sink=4` Split-K runs `0.7690` (`16K`) / `1.2143 ms` (`32K`) (`0.782×` / `0.749×` vs `0.6011` / `0.9092 ms` FP16 SDPA, `6.39 MB` KV) with **`301.46×`** warm `kivi_splitk` reload (`420.24 → 1.394 ms`).

### 4.14 `v1.4.1` Advances: `half`-SRAM Split-K Speedups Over Apple SDPA, `Qwen3-4B` `8K` `< 2.48 GiB`, `1.5B 32K` `+46.4%` & Continuous `65K` WT2 `8.8060` ([`benchmarks/v15_kivi_results.json`](benchmarks/v15_kivi_results.json), [`benchmarks/v141_rigorous_results.json`](benchmarks/v141_rigorous_results.json))
*(Patch release per `AGENTS.md §2.7` Rule 1/4: optimizes existing KIVI Split-K Metal kernels, `reserve_blocks` buffer sizing, and `v_bits=3` group configuration with zero new public APIs or mathematical primitives; preserves all **18 foundational publications** in §7.)*
- **`half`-SRAM `D=128` Split-K Speedups Over Apple FP16 SDPA (`src/fermat/kv_quant.py`, `tests/test_kivi_v15.py`):**
  - Rewriting `fermat_kivi_gqa_stage1_v15_*` (`bfloat`/`half` `sh_q` + `half` shared SRAM) and single-warp barrier-free Stage-2 `fermat_kivi_reduce_res_v15_*` with cached `_decode_fast_plan` metadata and `deq+SDPA` `>=8K BH_kv<=2` prefill routing accelerates `D=128` `GQA-4` (`32/8`, `vb2_gs64`) ahead of Apple FP16 SDPA across `8K/16K/32K`: **`1.267× / 1.153× / 1.202×`** single & **`1.589× / 1.506× / 1.581×`** batched (`bf16`), **`1.160× / 1.237× / 1.336×`** single & **`1.554× / 1.788× / 1.683×`** batched (`fp16`), and **`1.079×` single / `1.450×` batched (`16K`)** & **`1.553×` single / `1.900×` batched (`32K`)** in `v15_kivi_results.json` (`0.1479–0.2810 GiB`); `GQA-8` batched sustains **`1.029×–1.087×`** (`0.0146–0.0739 GiB`), `vb3_gs128` `GQA-4` holds **`1.035×–1.152×`** single / **`1.341×–1.398×`** batched (`cos >= 0.999994`), `sink=4` `16K–32K` KV updates achieve **`3.561×–4.385×`** (`31.69–59.74 ms`, `0.0683 GiB`), and warm `kivi_splitk` reload hits **`459.19×`** (`498.22 → 1.085 ± 0.065 ms`).
- **`Qwen3-4B-4bit` `8K` `5/5` Passkey (`< 2.48 GiB`), Continuous `65K` WT2 `8.8060` & Multi-Family Delta Sweeps (`< 2.50 GiB`):**
  - Exact `reserve_blocks` allocation and bounded temporary lifecycle in `chunked_prefill_with_cache` resolve `v1.3`'s `2.5414 GiB` `Qwen3-4B` `8K` spill: **`5/5` (`100%`) Passkey** at **`8,192` tokens** in **`2.4223 GiB`** (`235.03 MB` KV, `29.84 ± 3.25` pref, `8.77 ± 2.03` dec; `vb3_vr` `depth=0.5` `1/1` @ `2.435 GiB`).
  - Continuous `65,536`-token `WikiText-2` evaluation (`Qwen2.5-3B` `hadamard_3bit`, `16 × 4,096` retained KV, `chunk=512`) with `v_bits=3, v_group_size=128` drops PPL **`-0.5451`** vs `v1.4` `vb2_gs64` (**`8.8060`** vs `9.3511`, `511.38 MB` KV, `2.4708 GiB` peak; disjoint-window `v1.4.0` baseline remains `10.8053`). `Qwen2.5-3B` `32K` `vb3_gs128` achieves **`5/5` Passkey** in **`2.2215 GiB`** (`256.53 MB` KV = `4.49×`), while default `vb2_gs64` keeps `5/5` in `229.58 MB` (`5.02×` @ `14.54 t/s`, `2.2692 GiB`).
  - Delta verification & live multi-family runs (`v141_rigorous_results.json`): uncontended `delta_smoke` (`1.5B` `4K` **`498.46 t/s`** pref / **`48.53 ± 0.40 t/s`** dec, `1.2639 GiB`, `GQA-4` `16K`/`32K` `1.520×`/`1.653×` batched), **`Qwen2.5-1.5B` `5/5` Passkey across `4K/8K/16K/32K` (`20/20`)** with **`32K` decode jumping `+46.4%` (`20.92 → 30.63 ± 1.05 tok/s`, `178.56 MB` = `5.02×`, `1.5239 GiB`)**, **`TinyLlama-1.1B` `32K` down to `1.1829 GiB`** (`140.32 MB` = `5.02×`, `2K` `3/3`), `Qwen2.5-3B` `4K–16K` `3/3` Passkey at **`1.9467–2.0831 GiB`** (`19.70–20.88 tok/s` warm batch vs `32.14–20.37` uncontended `v1.4.0`), and `Qwen2.5-0.5B` `4b` **`143.89 vs 64.21 tok/s BF16 = 2.241×`** (`0.4177` vs `0.9991 GiB` = `2.39×` RAM cut; `v1.4.0` uncontended `159.9 vs 69.2 = 2.312×`).

### 4.15 `v1.5.0` Advances: TurboQuant `RHT-LM` Values, `KVTuner` Layer-Adaptive KV, Split-H `GQA-8`, Head-to-Head `mlx-lm` / `doc_cache` & Cross-Backend CUDA KLD ([`benchmarks/v15_r1_research_results.json`](benchmarks/v15_r1_research_results.json), [`benchmarks/v150_rigorous_results.json`](benchmarks/v150_rigorous_results.json), [`benchmarks/v150_head2head_mac.json`](benchmarks/v150_head2head_mac.json), [`benchmarks/v150_quality_colab.json`](benchmarks/v150_quality_colab.json))
*(Minor release per `AGENTS.md §2.7` Rule 2/4: integrates **[19] TurboQuant (ICLR 2026, arXiv:2504.19874)** `v_quant_mode="rht_lm"` and **[20] KVTuner (ICML 2025, arXiv:2502.04420)** layer-adaptive precision into `17` peer-reviewed + `3` arXiv = **20 foundational works** in §7; ships `fermat.mlx_plugin`, `fermat.doc_cache`, `fermat.labs`, Split-H `GQA-8`, pure-MLX CUDA fallbacks, and **Apache License 2.0** Open Runtime packaging.)*
- **TurboQuant `RHT-LM` Values, `KVTuner` Sensitivity Allocation & Split-H `GQA-8` (`benchmarks/v15_r1_research_results.json`, all `< 2.50 GiB` peak):**
  - Preconditioning Value vectors via register-shuffle Rademacher Hadamard $y = R v = \frac{1}{\sqrt{D}} H_D \operatorname{diag}(s) v$, unit-RMS scaling ($\sigma$, zero `v_biases`), and `Beta((D-1)/2)` Lloyd-Max centroids enables attention weights to accumulate directly in rotated coordinates ($o_{\text{rot}} = \sum_t w_t y_t$) with a single inverse rotation $R^T o_{\text{rot}}$ per query head in Stage-2 / Flash / SIMD-Flash kernels.
  - On uncontended `D=128 bf16 32K` microbenchmarks vs Apple FP16 SDPA, `rht_vb2` (`2.869 bpw`, `22.96 MB`) reaches **`1.2319×` single / `2.2244×` batched** and `rht_vb1` (`1.840 bpw`, `14.72 MB`) reaches **`1.5206×` single / `3.0563×` batched** on `GQA-4`, while Split-H `GQA-8` (`gqa_pack=4`) reaches **`1.1020×` (`16K`) / `1.1241×` (`32K`) single** and **`1.6325×` (`16K`) / `1.6656×` (`32K`) batch-8** (`2.0836×` @ `8K`).
  - Training-free `score_kvtuner_layer_sensitivities` + `make_kvtuner_prompt_cache` (`ultra_1_81b`, `1.8168 bpw`) achieves **`5/5` (`100%`) `16K` Passkey recall on `Qwen3-4B-4bit`** inside **`2.4628 GiB`** peak GPU (`261.7 MB` KV, `45.96 tok/s` pref, **`13.42 ± 1.85 tok/s` dec64**) and **`5/5` at `8K`** (`ultra_1_85b`, `137.2 MB`, `10.63 t/s`, `2.3297 GiB`); `Qwen2.5-3B` continuous `65K` WT2 reaches **`8.9547` PPL** (`uniform_rht3_348b`, `59.10 t/s` `+21.9%`, `2.2728 GiB`) & **`9.1364` PPL** (`kvtuner_balanced_316b`, `2.2266 GiB`), disjoint `65K` WT2 drops to **`9.6949`** (`76.79 t/s`), and `32K` Passkey holds **`5/5`** (`1.9335 GiB`).
- **Head-to-Head vs `mlx-lm` & `< 1s` `DocumentKVStore` Reopen on Apple M2 (`benchmarks/v150_head2head_mac.json`, all xFermat `< 2.50 GiB`):**
  - **`Qwen3-4B-4bit` (`8K` & `16K`):** At `8K`, `xFermat ultra_1_81b` delivers **`68.71 s` TTFT (`119.15 tok/s`, `1.84×` vs `mlx-lm FP16` `126.51 s`, `1.22×` vs `mlx-lm --kv-bits 4` `83.82 s`)**, **`22.16 tok/s` decode (`+43.8%` vs `15.41` `kv4`, `+11.9%` vs `19.80` `FP16`)**, **`137.78 MB` KV (`8.36×` vs `1,152 MB` FP16, `2.35×` vs `324 MB` `kv4`)**, **`2.3239 GiB` peak GPU** (vs `3.7743` / `3.3065 GiB`), and **`3/3` Passkey**. At `16K`, `ultra_1_81b` cuts TTFT **`1.83×`** (`196.99 s` vs `361.36 s` `kv4`), decodes **`18.33` vs `15.38 t/s` (`+19.2%`)**, holds **`267.15 MB` KV (`2.43×` vs `648 MB`)** inside **`2.4634 GiB`** (`-1.12 GiB` vs `3.5859 GiB`), and scores `2/3` Passkey in H2H (vs `1/2` `kv4`, `5/5` in `v1.5-R1`).
  - **`Qwen2.5-3B` & `Qwen2.5-1.5B`:** Against `mlx-lm --kv-bits 4`, which collapses to **`0/2` Passkey** on `3B @ 16K` and **`0/3` Passkey** on `1.5B @ 4K & 16K`, **`xFermat RHT-LM` (`2.61 bpw`)** retains **`3/3` (`100%`) Passkey** across all three (`3B @ 16K`: **`23.70 tok/s` `+30.2%`**, **`94.00 MB` = `6.13×`** vs `576 MB` FP16 @ `2.0753 GiB`, `KVTuner` **`3/3`** @ `21.52 t/s`; `1.5B @ 16K`: **`38.81 tok/s` `+23.3%`**, **`73.11 MB` = `6.13×`** vs `448 MB` FP16 @ `1.4190 GiB`).
  - **`DocumentKVStore` Persistence (`fermat.doc_cache`):** Reopening a content-addressed `.safetensors` KV snapshot eliminates cold prefill: `1.5B 16K` drops **`70.18 s → 21.33 ms` median (`3,290.2×`, `73.79 MB`)** and `3B 32K` drops **`377.42 s → 56.76 ms` median (`6,649.3×`, `187.69 MB`)**.
- **Cross-Backend `mlx[cuda]` Token-Level KLD (`Colab Tesla T4 15.36 GB`, `n=1024` WT2 after `3072` warmup, `benchmarks/colab/v150_quality_colab.json`) & Carry-Over Rigorous Matrix (`benchmarks/v150_rigorous_results.json`, `max_peak=2.4708 GiB`):**
  - Pure-MLX non-Metal fallbacks pass `15/15` smoke checks on CUDA `mlx 0.32.5`. Against exact FP16 teacher distributions, `Qwen2.5-1.5B` mean KL drops `0.238598` (`KIVI v1.4`, `13.5582` PPL) → **`0.092581` (`RHT-LM v1.5`, `-61%`, `11.7491` PPL, `19.51 MB`)** → **`0.037669` (`KVTuner`, `-84%`, `11.0523 vs 10.6853` PPL, `23.55 MB`)**; `Qwen2.5-3B-4bit` mean KL drops `0.152646` (`12.2645` PPL) → **`0.077460` (`RHT-LM v1.5`, `-49%`, `11.0507` PPL, `25.09 MB`)** → **`0.032176` (`KVTuner`, `-79%`, `10.3477 vs 10.0411` PPL, `30.24 MB`)**. Local carry-over matrix verifies `11/11` sections `< 2.50 GiB` (disjoint `16×4096` `3B 65K` WT2 `9.8526` `vb3` vs `10.3049` `v1.4 vb2`, `-0.4523`; persistent Split-K reload **`941.71×`** [`1,297.67 → 1.378 ms`]).

### 4.16 `v1.5.1` Patch: `var_range` Salience, Chunked Prefill Norm/Eval Trim, `5/5` `Qwen3-4B 16K` & `Colab T4` Verification ([`benchmarks/v151_delta_results.json`](benchmarks/v151_delta_results.json), [`benchmarks/v151_q3_4b_kld.json`](benchmarks/colab/v151_q3_4b_kld.json), [`benchmarks/v151_ret6_k125_v2.json`](benchmarks/colab/v151_ret6_k125_v2.json))
*(Patch release per `AGENTS.md §2.7` Rule 1/4: tunes `KVTuner` salience selection (`k_salient_metric="var_range"`), retrieval-band `ultra_1_85b` precision, `chunked_prefill_with_cache` final-norm/eval scheduling & hybrid guards, static Metal descriptor array caches, and early `mixer_type != "flash"` guard in `speculative.py` with zero new public APIs or mathematical primitives; preserves all **20 foundational publications** in §7.)*
- **Uncontended `8 GB M2` Delta (`benchmarks/v151_delta_results.json`, all `< 2.50 GiB` peak GPU):**
  - Trimming redundant per-chunk `inner.norm` calls and duplicate KV graph evaluations in `chunked_prefill_with_cache` accelerates `Qwen3-4B-4bit 8K` TTFT to **`56.52 s` (`144.85 tok/s`, `2.238×` faster vs `v1.5.0` `mlx-lm FP16` `126.51 s`, `1.483×` vs `mlx-lm --kv-bits 4` `83.82 s`)** with **`5/5` (`100%`) Passkey** (`ultra_1_85b`, `22.15 ± 2.05 tok/s` decode, `147.47 MB` KV = `2.0482 bpw`, **`2.3363 GiB`** peak), and **`53.44 s` (`153.21 tok/s`, `3/3` Passkey, `138.48 MB` = `1.9233 bpw`, `2.3364 GiB`)** on `ultra_1_81b`.
  - At **`16K`**, `Qwen3-4B-4bit ultra_1_85b` achieves **`5/5` (`100%`) multi-depth Passkey** (`d=0.1..0.9`, fixing `v1.5.0` H2H `d=0.9`) in `285.91 MB` KV (`1.9865 bpw`) strictly at **`2.4552 GiB` peak GPU** (multi-depth median `673.46 s` prefill / `14.73 tok/s` decode). `Qwen2.5-1.5B rht_lm` achieves **`3/3` (`4K`, `40.65 tok/s`, `19.1 MB`, `1.4685 GiB`)** & **`5/5` (`16K`, `33.89 tok/s`, `73.25 MB`, `1.4204 GiB`)** with `45.59 ms` `doc_cache_s128` reopen (`2,002.1×` vs `91.27 s`); `Qwen2.5-3B 32K doc_cache_s128` reopens **`642.67 s → 201.29 ms` (`3,192.8×`, `233.18 MB`, `2.1712 GiB`)**, while `3B 32K rht_vb3_kor375` holds `4/5` (`232.74 MB`, `2.1730 GiB`, `d=0.9='08299'`).
- **Cross-Backend `mlx[cuda]` (`Colab Tesla T4 15.36 GB`, `mlx 0.32.5`):** On `Qwen3-4B-4bit 16K` (`5 depths × 3 seeds = 15`), `ultra_1_81b` scores `10/15` (`268.84 MB`), `ultra_1_85b` improves to **`13/15`** (`286.89 MB`), and retrieval-banded `ret6_k125_v2` hits **`15/15` (`100%`)** (`283.97 MB`); `Qwen2.5-3B 32K` passes **`5/5`** across `kvtuner_balanced_3_16b` (`231.91 MB`), `rht_vb3_kor375` (`232.74 MB`), and `affine_vb3_gs128_kor625` (`256.32 MB`); `Qwen3-4B n=1024` WT2 KLD (teacher `12.7242` PPL) measures `0.45595` (`ultra_1_81b`), `0.35078` (`ultra_1_85b`, `15.9357` PPL), `0.35167` (`ret6_k125_v2`, `15.5985` PPL), and **`0.03595`** (`balanced_3_16b`, **`13.3427` PPL**, `64.79 MB`).

### 4.17 `v1.6.0` Minor Release: Drop-In `mlx-lm` Hybrid & Sparse MoE Plugin, NoPE Fused Decode, Nested `CacheList` `doc_cache` & Compact `UBTree` Boundary ([`benchmarks/v160_moe_plugin_results.json`](benchmarks/v160_moe_plugin_results.json), [`benchmarks/v160_olmoe_1b7b.json`](benchmarks/colab/v160_olmoe_1b7b.json), [`benchmarks/v160_lfm25_8b_moe.json`](benchmarks/colab/v160_lfm25_8b_moe.json), [`benchmarks/v160_granite_tiny.json`](benchmarks/colab/v160_granite_tiny.json))
*(Minor release per `AGENTS.md §2.7` Rule 2/4: extends `fermat.mlx_plugin` & `fermat.doc_cache` to full-stack **Hybrid & Sparse MoE `mlx-lm` architectures** (`qwen3_5`, `lfm2`, `lfm2_moe`, `gemma3_text`, `granitemoehybrid`, `olmoe`, `bailing_moe*`, `gpt_oss`, `qwen3_moe`) + `VLM` `language_model.make_cache()` delegation, NoPE fused decode (`LFM2.5` `out_proj` + `q/k_layernorm`), nested `CacheList` snapshot reload, linear wrapping that cleanly skips `SwitchLinear` experts + routers + `mxfp4`, and `QuantizedKVCache` affine `D=256` head-dim + `scale` fixes — preserving all **20 foundational publications** in §7.)*
- **`8 GB M2` Hybrid & `UBTree` Benchmark Verification (`benchmarks/v160_moe_plugin_results.json`, all `< 2.50 GiB` peak GPU):**
  - **`Qwen3.5-0.8B-4bit` (`qwen3_5` 24L: 6 full-attn `D=256` `v_quant_mode='affine' v_bits=3` + 18 GatedDeltaNet, `balanced_3_16b`):** At `8192` tokens, cuts TTFT **`1.76×`** (`29.288s → 16.659s`), shrinks KV **`3.02×`** (`117.633 → 39.004 MB`), lifts decode **`20.30 vs 17.59 tok/s`**, preserves **`3/3` Passkey parity** strictly inside **`1.2212 GiB` peak GPU**, and reopens via `doc_cache` in **`176.06 ms` (`94.6×`)** (`4K`: `1.53×` TTFT `10.035s`, `2.27×` KV `29.339 MB`, `50.46 ms` reopen `198.9×`).
  - **`LFM2.5-1.2B-Instruct-4bit` (`lfm2` 16L: 6 full-attn + 10 recurrent, `attach_warnings=[]`):** Shrinks KV **`4.94×` at `4K`** (`48.078 → 9.735 MB`, `65.49 vs 63.26 t/s`, **`4.11 ms` `doc_cache` reopen = `1,326.4×`**) and **`4.90×` at `16K`** (`186.078 → 37.967 MB`), holding **`5/5` (`100%`) Passkey** (`0.1..0.9`) at **`1.4007 GiB` peak GPU** and **`36.46 ms` reopen (`989.6×`)** (`16K` decode `8.26 vs 34.56 tok/s`).
  - **`gemma-3-1b-it-4bit` (`gemma3_text` 26L: 4 full-attn `D=256` + 22 `RotatingKVCache`):** Speeds TTFT **`1.54×` (`4K`: `4.541s vs 6.997s`, `46.04 vs 14.27 t/s`)** and **`1.35×` (`8K`: `12.273s vs 16.629s`, `46.02 vs 40.14 t/s`)**, shrinks KV **`2.37×`** (`42.0 → 17.742 MB`) inside **`1.2377 GiB`**, matches stock `1/5` Passkey (`d=0.9`), and reopens in **`36.73 ms` (`334.2×`)**.
  - **Compact `UBTree` Speculation (`0.5B → 1.5B`, 11-node `(2,2,1)` tree):** Hits **`64/64` (`100%`) exact greedy parity** with **`3.15` verified tok/step** on `kv_fp16` (`35.78 tok/s`, `1.2638 GiB`), confirming `0.492×` wall-clock speed vs `vanilla M=1` (`72.69 tok/s`, `dual K=4` `45.72 tok/s`), while `kv_kivi_4bit` drops to `19/64` parity (`29.34 vs 66.00 tok/s`) due to discrete KIVI margin tie-flips.
- **Cross-Backend `Colab Tesla T4 mlx[cuda]` Sparse MoEs & Hybrid-MoEs (`4K`):**
  - **`OLMoE-1B-7B-0125-Instruct-4bit` (`olmoe` 16L, 64 experts, `balanced_3_16b`):** Wraps `64` linear layers (`skipped_moe=16`, `skipped_router=16`), compresses KV **`4.79×`** (`512.0 → 106.91 MB`), preserves **`2/3 vs 2/3` Passkey parity** (`4.7815 GiB`, `149.46 ms` reopen; fused decode skipped `q_norm_not_per_head`, `2.8 vs 47.96 t/s`).
  - **`LFM2.5-8B-A1B-MLX-4bit` (`lfm2_moe` 24L: 6 full-attn + 18 recurrent + 22 MoE):** Compresses KV **`4.85×`** (`51.14 → 10.55 MB`), drops peak RAM `5.0436 → 4.7363 GiB`, reopens in `61.24 ms` (`0/3` base Passkey parity; fused decode skipped `missing_o_proj`, `22.89 vs 55.29 t/s`).
  - **`granite-4.0-h-tiny-4bit` (`granitemoehybrid` 40L: 4 full-attn + 36 recurrent + 40 MoE):** Reduces peak GPU **`-784 MiB`** (`5.0749 → 4.291 GiB`) on `balanced_3_16b` (`KV 86.69 → 61.48 MB = 1.41×`, `2/3 vs 3/3` Passkey, `92.41 ms` reopen, `14.22 vs 16.96 t/s`) and **`-939 MiB`** (`4.1357 GiB`) on `ultra_1_85b` (`1/3` Passkey, `58.92 MB`, `88.29 ms`; `missing_rope` keeps stock attention).

### 4.18 `v1.6.1` Patch Release: MoE/Granite Fused-Decode Unblocking, `LFM2.5` `16K` `Split-K=12` Recovery & Live `granite-4.0-h-micro` `8 GB` Verification ([`benchmarks/v160_m2_results.json`](benchmarks/v160_m2_results.json), [`benchmarks/v161_delta_results.json`](benchmarks/v161_delta_results.json))
*(Patch release per `AGENTS.md §2.7` Rule 1/4: optimizes existing `KIVI`/`NoPE` kernel scheduling (`can_hybrid_layer_step`, `Split-K=12` decode tuning) and unblocks existing `q_norm`/`o_proj`/`rope` fused-decode guards across Sparse MoE & hybrid backbones — zero new public APIs and zero new papers, maintaining **20 foundational publications** in §7.)*
- **MoE & Granite Fused-Decode Kernel Unblocking (`benchmarks/v160_m2_results.json`, `L=4096` local Apple `M2` `< 0.25 GiB`):**
  - **`OLMoE` (`mlx_lm.models.olmoe`, per-head/full-hidden `q_norm` unblocked):** `linear_wrapped=16, skipped_moe=4, skipped_router=4, n_fused=4, attach_warnings=[]`, cosine parity `0.999917` vs unfused KIVI (`0.998149` vs stock FP16), KV `17.0 → 2.566 MB (6.62×)`, fused decode median `274.01 tok/s` (`max 554.65` vs `466.02 tok/s` unfused) at `0.1966 GiB`.
  - **`LFM2Moe` (`LFM2.5-8B-A1B` arch, `out_proj` unblocked):** `wrapped=15, skipped_moe=3, skipped_router=3, n_fused=2, attach_warnings=[]`, parity `0.999989` vs unfused (`0.999922` vs stock), KV `8.508 → 1.291 MB (6.59×)`, fused decode median `113.44 tok/s` (`max 291.46` vs `138.66` unfused) at `0.1374 GiB`.
  - **`GraniteMoeHybrid` NoPE (`rope=None`, `attention_multiplier=0.075`):** `wrapped=20, skipped_moe=4, skipped_router=4, n_fused=2, attach_warnings=[]`, parity `1.0` vs unfused (`0.999999` vs stock), KV `8.575 → 1.358 MB (6.31×)`, fused decode median `464.52 tok/s` (`max 529.42` vs `483.85` unfused) at `0.2299 GiB`.
  - **`20B–30B` MoE Analytical KV Sizing (`16K`):** `Qwen3-30B-A3B` compresses `16K` KV `1536.0 → 303.36 MB (3.16 bpw) / 177.6 MB (1.85 bpw)` with per-head `q_norm` unblocked; `gpt-oss-20b` shrinks `384.0 → 75.84 MB` with sinks preserved.
- **`8 GB M2` End-to-End Delta Sweep (`benchmarks/v161_delta_results.json`, all `< 2.50 GiB` peak GPU):**
  - **`LiquidAI/LFM2.5-1.2B-Instruct-4bit` (`n = 5`, `balanced_3_16b`, `attach_warnings=[]`, `Split-K=12` pinned):** At `16384`, steady decode accelerates to **`65.62 ± 5.69 tok/s`** vs stock `57.77 ± 6.78 tok/s` (**`1.14×` faster**, recovered from `8.26 tok/s` in `v1.6.0`), warm `all32` hits `44.84 ± 13.39` vs `45.23 ± 9.21 tok/s`, TTFT runs **`43.161 ± 2.349 s`** vs `47.115 ± 2.266 s`, KV shrinks **`4.93×`** (`195.078 → 39.602 MB`), Passkey matches **`5/5` (`100%`)** (`1.3905 GiB`), steady peak is **`1.4409 GiB`**, and `doc_cache` reopens in **`46.44 ± 20.89 ms` (`929.4×`)**. At `4096`: TTFT `5.555 ± 0.932 s` vs `5.913 ± 0.806 s`, steady `83.44 ± 5.94` vs `86.14 ± 5.26 tok/s`, KV **`10.240 MB` (`4.99×`)**, peak **`1.1216 GiB`**, reopen **`4.50 ± 1.30 ms` (`1234.3×`)**.
  - **`ibm-granite/granite-4.0-h-micro-4bit` (`40L: 4 NoPE + 36 Mamba-2`, `n = 3`, `balanced_3_16b`, `attach_warnings=[]`):** `can_hybrid_layer_step` (`eff_chunk<=128, eff_layer_step=4`) brings peak GPU down from `3.77–3.99 GiB` (`v1.6.0`) to **`<= 2.2466 GiB`**. At `8192`: steady decode reaches **`22.64 ± 3.05 tok/s`** vs stock `15.96 ± 2.18 tok/s` (**`1.42×` faster**; warm `all32` `22.93 ± 0.49` vs `15.80 ± 2.23`, **`1.45×`**), TTFT **`85.555 ± 24.098 s`** vs `98.735 ± 16.168 s` (**`1.15×`**), KV `86.190` (`72.896` Mamba-2) vs `138.896 MB` (`1.61×` total, **`4.97×`** full-attn), peak **`2.2466 GiB`**, reopen **`22.91 ms` (`3734.7×`)**. At `4096`: steady `32.81 ± 0.62` vs `33.80 ± 0.36 tok/s`, KV `79.668` vs `106.896 MB` (`1.34×` total, **`5.02×`** full-attn), peak **`2.2403 GiB`**, reopen **`21.84 ms` (`1092.0×`)**. **Honest caveat:** `8192` Passkey scores **`0/5` vs `0/5` stock** (both emit 6 tokens `<|end_of_text|>` and fail synthetic 5-digit needle extraction natively even at stock FP16 `1024` tokens).

### 4.19 `v1.7.0` Minor Release: Shared-Prefix KV Compression, Fused LSE Continuous Batching & Async `ContinuousBatchEngine` ([`benchmarks/v17_shared_prefix_results.json`](benchmarks/v17_shared_prefix_results.json), [`benchmarks/v17_m2_continuous_batch_results.json`](benchmarks/v17_m2_continuous_batch_results.json), [`benchmarks/v17_m3_release_results.json`](benchmarks/v17_m3_release_results.json))
*(Minor release per `AGENTS.md §2.7` Rule 2/4: introduces public APIs **`SharedPrefixKVCache`**, **`merge_flash_lse`**, **`make_shared_prefix_cache`**, **`DocumentKVStore.load_shared_prefix_cache`**, **`SharedPrefixSlotScheduler`**, **`ScheduledClientResult`**, **`ContinuousBatchEngine`**, and **`fermat shared-bench`** CLI while keeping pure-MLX non-Metal CUDA/CPU fallbacks intact and retaining **20 foundational publications** in §7.)*
- **Multi-Client `1×` Shared-Prefix Decode (`v1.7-M1`, [`benchmarks/v17_shared_prefix_results.json`](benchmarks/v17_shared_prefix_results.json), `< 1.04 GiB` peak GPU):**
  - Exact Log-Sum-Exp combination (`merge_flash_lse`) splits read-only `B=1` quantized prefix state from tiny per-client private suffix tails. On dense `D=128` (`L=8192`, `B=8`), cuts 28-layer KV **`35.91×`** vs unshared FP16 (`50.10` vs `1,799.0 MB`, `7.02×` vs unshared KIVI `351.77 MB`) at **`6,263.25 agg tok/s/layer`** (`1.277 ± 0.111 ms`, `cos = 0.999996`, `0.0111 GiB`), and **`30.86×`** at `L=4096 B=8` (`8,984.14 agg tok/s/layer`, `29.26` vs `903.0 MB`).
  - On live `Qwen2.5-1.5B-Instruct-4bit` (`4096`), `B=8` reaches **`120.91 ± 0.82 tok/s`** (`2.42×` vs B=1 stock `49.85`) in `26.597 MB` KV (`1.0292 GiB`), and `B=4` reaches **`104.34 ± 0.70 tok/s`** (`2.78×` vs stock `B=4` `37.51`) in `25.198 MB` (**`18.89×`** vs `476.0 MB`, `0.9698 GiB`, `3/4` 16-tok match, `0.995369` cos). On hybrid `LFM2.5-1.2B-Instruct-4bit` (`4096`, `B=4`), reaches **`70.78 ± 8.89 tok/s`** (**`18.07×` KV** `11.308` vs `204.312 MB`, `+28.9%` vs stock `B=4` `54.91`, `0.8545 GiB`), honestly trailing unshared `B=4` KIVI (`86.99 tok/s`, **`-18.6%`**) and showing `0/4` exact 16-tok greedy match (`cos = 0.987586`) under BF16 margin tie-flips.
- **Fused Metal LSE & Ragged Continuous `SharedPrefixSlotScheduler` (`v1.7-M2`, [`benchmarks/v17_m2_continuous_batch_results.json`](benchmarks/v17_m2_continuous_batch_results.json), `4096`, `< 1.79 GiB`):**
  - Fusing Log-Sum-Exp reduction cleanly accelerates `B=4` `4096` decode **`1.666×`** on `Qwen2.5-1.5B` `28L` (`10.530` vs `17.545 ms`), **`1.257×`** on `Qwen2.5-3B` `36L` (`15.187` vs `19.087 ms`), and **`1.215×`** on `LFM2.5-6L` (`3.075` vs `3.737 ms`, `cos = 1.0`).
  - Left-padded ragged `B=4+1` continuous slot serving accelerates wall makespan **`19.05×`** (`Qwen2.5-1.5B`: `1.929` vs `36.757s`, **`103.51 vs 60.94 tok/s`** = `1.70×`, **`16.96×`** KV, `0.9552 GiB`, **`5/5` parity** `cos=0.999996`), **`33.04×`** (`Qwen2.5-3B`: `3.821` vs `126.237s`, **`44.39 vs 22.38 tok/s`** = `1.98×`, **`16.96×`** KV, `1.7817 GiB`, **`5/5` parity** `cos=0.999994`), and **`36.26×`** (`LFM2.5-1.2B`: `1.131` vs `41.011s`, **`159.90 vs 83.01 tok/s`** = `1.93×`, **`16.19×`** KV, `0.8244 GiB`, `2/5` hybrid parity boundary).
- **Async `ContinuousBatchEngine`, `shared-bench` CLI & `8K`/`16K` Release Suite (`v1.7-M3`, [`benchmarks/v17_m3_release_results.json`](benchmarks/v17_m3_release_results.json), `< 1.91 GiB`):**
  - 4-thread async `ContinuousBatchEngine` (`Qwen2.5-1.5B` `4K`) coalesces matching `doc_key` callers (`7.993 ± 2.118s` cold build @ `1.0342 GiB`; **`1.616 ± 1.352s`** warm `DocumentKVStore` hit = `49.52 ± 16.36 tok/s` e2e @ `0.9428 GiB`) with **`4/4`** exact single-client token & `on_token` stream parity.
  - At `8192` (`B=4+1`): **`Qwen2.5-1.5B`** hits **`35.63×`** makespan (`3.239` vs `115.417s`), **`73.90 vs 47.05 tok/s`** (`1.57×`), **`18.39×`** KV (`50.242` vs `924.0 MB`), `0.9686 GiB`, **`5/5` parity** (`cos=0.999996`). **`Qwen2.5-3B`** hits **`30.45×`** makespan (`8.584` vs `261.364s`), **`26.35 vs 23.68 tok/s`** (`1.11×`), **`18.39×`** KV (`64.593` vs `1,188.0 MB`), **`1.8029 GiB`** peak (`1.9018 GiB` build, `< 2.50 GiB` vs `2.2948 GiB` stock), **`5/5` parity** (`cos=0.999994`).
  - Hybrid **`LFM2.5-1.2B`** hits **`37.20×`** makespan at `8K` (`2.891` vs `107.556s`), **`69.06 vs 62.41 tok/s`** = `1.11×`, **`17.80×`** KV `22.265` vs `396.312 MB`, `0.8141 GiB`, `3/5` parity) and **`48.26×`** makespan at `16K` (`4.485` vs `216.453s`), **`18.65×`** KV `41.839` vs `780.312 MB`, `0.8332 GiB`, **`5/5` parity**, with **`0.96×`** agg decode `55.64 vs 58.03 tok/s` honest boundary).

### 4.20 `v1.8.0` Minor Release: Flush-Aligned Prefix Seams, Adaptive Active-Span Slot Pool, Two-Level `ChainedPrefixKVCache` & `MultiDocChainedScheduler` ([`benchmarks/v18_m1_slot_pool_results.json`](benchmarks/v18_m1_slot_pool_results.json), [`benchmarks/v18_m2_chained_serving_results.json`](benchmarks/v18_m2_chained_serving_results.json))
*(Minor release per `AGENTS.md §2.7` Rule 2/4: introduces public APIs **`FermatKIVICache.flush_residual()`**, **`ChainedPrefixKVCache`**, **`make_chained_prefix_cache`**, **`prefill_prefix_segment`**, adaptive **`SharedPrefixSlotScheduler`** (`adaptive_slots=True`), **`MultiDocChainedScheduler`**, and **`fermat chain-bench`** CLI while retaining **20 foundational publications** in §7.)*
- **Prefix-Seam Quantization Alignment (`v1.8-M1`, `LFM2.5-1.2B` `4096`):** Quantizing unaligned BF16 tail residuals at saved document boundaries via `flush_residual()` + specialized `partial_tail: bool` Metal Stage-1 decode / Flash-SIMD prefill kernels shrinks prefix snapshot KV (`10.384 → 9.834 MB`) and lifts shared `B=4` 16-token greedy parity vs `B=1` shared baseline from **`1/4` to `4/4`** (`0.999778` min cos; `4/4` unshared prefill top-1, `2/4` vs `0/4` unshared 16-tok).
- **Adaptive Active-Span Slot Pool (`v1.8-M2`, `12` churn reqs, `B_max=4`, round-robin `n=3`, `< 1.78 GiB`):** Fixed `B_phys=4` slot scatter in `v1.8-M1` previously regressed on `Qwen2.5-3B` `8K` (**`0.854×`**, `13.883s` vs `11.863s`). Fixing CoW buffer aliasing before row writes, resolving `_trim_dormant_residual_padding()`, and adding deferred active-span compaction (`trailing_trims` + single-row highest-to-lowest backfill `slot_swaps`) eliminates **all 9 dense compactions (`compacts=0`)**: **`Qwen2.5-1.5B` `8K`** hits **`7.473 ± 4.087s`** (`48.96 tok/s`, **`1.153×` wall / `1.203×` decode** vs `copy_compact`, **`1.077×` wall / `1.134×` decode** vs fixed `in_place_slots`, `12/12` parity, `0.9412 GiB`); **`Qwen2.5-3B` `8K`** hits **`11.777 ± 0.741s`** (`27.49 tok/s`, **`1.000×` wall** vs `copy_compact`, **`1.055×` wall / `1.106×` decode** vs fixed `in_place_slots`, `12/12` parity, `1.7709 GiB`); and hybrid **`LFM2.5-1.2B`** hits **`4.802 ± 0.441s`** @ `16K` (`1.070×` vs fixed `in_place_slots`, `1.003×` vs `copy_compact`, `< 0.79 GiB`) with `10/12` greedy match vs `B=1` explained by 1-ULP `bfloat16` logit ties matching `copy_compact`.
- **Two-Level Chaining & Multi-Document LRU Switching (`SystemPolicy + DocA/DocB/DocC`, `2K + 6K = 8192`, `max_cached_docs=2`):**
  - On `Qwen2.5-1.5B-4bit` (`v1.8-M1` `B=8` dual-doc `1.1582 GiB`), `2` docs sharing `1× SystemPolicy` (`11.308 MB`) consume **`78.501 MB`** vs `92.39 MB` flat single-level (`1.177×`) and **`1,792.0 MB` unshared FP16 (`22.83×`)**, onboarding new docs `1.19×` faster (`cos = 0.99841`, `top1_match = True`).
  - Under `MultiDocChainedScheduler` LRU switching (`v1.8-M2`, `n=6`): **`Qwen2.5-1.5B` `8K`** hot LRU doc switch serves in **`2.560 ± 0.212s` (`10.38×` vs `26.576s` cold)**, evicted `DocumentKVStore` disk reload serves in **`2.962s` (`8.97×`)**, and KV peaks at **`80.908 MB` vs `1,792.0 MB` FP16 (`22.15×` KV savings)** at **`1.1604 GiB`** (`top1_match=True`). **`Qwen2.5-3B` `8K`** hot LRU doc switch serves in **`5.665 ± 0.368s` (`9.18×` vs `52.026s` cold)** at **`104.016 MB` vs `2,304.0 MB` FP16 (`22.15×` KV savings)** and **`2.0504 GiB < 2.50 GiB`** peak (`cos = 0.995617`, `top1_match = True`, `compaction_copies = 0`).

### 4.21 `v1.9.0` Minor Release: Async Two-Level `ContinuousBatchEngine.submit_chained`, Dual-Key Coalescing, Byte-Budgeted `16K` Doc LRU & Hybrid `LFM2.5` Serving ([`benchmarks/v19_m1_async_chained_results.json`](benchmarks/v19_m1_async_chained_results.json), [`benchmarks/v19_m2_hybrid_16k_results.json`](benchmarks/v19_m2_hybrid_16k_results.json))
*(Minor release per `AGENTS.md §2.7` Rule 2/4: introduces public APIs **`ContinuousBatchEngine.submit_chained(...)`** with `(sys_key, doc_key)` dual-key coalescing, strict **`max_cached_bytes_mb`** split hybrid-aware Doc LRU pre-eviction across `MultiDocChainedScheduler` and `ContinuousBatchEngine`, and **`fermat chain-bench --async --threads --max-cached-bytes-mb`** CLI flags while preserving **20 foundational publications** in §7.)*
- **Async Coalescing & `max_cached_bytes_mb` `16K` Dense Serving (`v1.9-M1` & `v1.9-M2`, `<= 2.0192 GiB` peak GPU):**
  - Thread-safe `submit_chained` coalesces matching `(sys_key, doc_key)` threads while pinning `1× SystemPolicy`, and split attention-vs-recurrent pre-eviction (`_pre_evict_before_admit`) frees evicted `14K` deltas + calls `mx.clear_cache()` before allocating incoming documents.
  - On **`Qwen2.5-1.5B` `16K`** (`2K Sys + 14K Doc`, `max_cached_bytes_mb=120.0`, 4 threads): hot LRU hit runs **`2.162 ± 0.091s` (`34.24×` vs `74.033s` cold)**, `DocumentKVStore` disk reload runs **`2.352s` (`31.48×`)**, **`95.17 MB` vs `1,795.06 MB` FP16 (`18.86×` KV)** at **`1.1738 GiB`**, **`4/4`** exact parity on cold & store reload (`cos = 0.999636`, `top1_match = True`). (`8K` @ `1.0886 GiB`: `2.236s` = `11.86×`, `11.06×` KV, `15` coalesced admissions, `2/4` vs `B=1` honest boundary at `cos = 0.997065`).
  - On **`Qwen2.5-3B`**: **`12K`** (`2K+10K`, `1.9620 GiB`) runs **`4.409 ± 0.028s` (`20.62×` vs `90.927s`, `18.51×` KV, `4/4` exact, `cos=0.998489`)**, and **`16K`** (`2K+14K`, `chunk=128`, `max_cached_bytes_mb=145.0`) fits strictly at **`2.0192 GiB`** with **`4.382 ± 0.215s` LRU (`25.03×` vs `109.671s`)**, **`3.964s` disk reload (`27.67×`)**, **`122.07 MB` vs `2,307.94 MB` FP16 (`18.91×` KV)**, **`4/4`** exact cold & store reload (`cos = 0.992439`, `top1_match = True`).
- **Hybrid `LFM2.5-1.2B` (`8K`/`16K`) & Async CLI (`<= 1.0374 GiB`):**
  - `LFM2.5` `8K` (`1.0073 GiB`) achieves **`0.739s` LRU (`17.79×`, `64.96 tok/s`, disk `0.884s` = `14.88×`, `17.18×` KV)**; `16K` (`1.0374 GiB`) achieves **`1.169s` LRU (`41.10×`, `41.07 tok/s`, disk `1.124s` = `42.74×`, `18.31×` KV, `4/4` store reload, `cos=0.998922`, `top1_match=True`)**, with honest `3/4` vs `B=1` & `exact_match_1lvl_vs_2lvl_prompt0 = False` boundary. Live `fermat chain-bench --async --threads 4 --batch-size 4 --sys-len 512 --doc-len 1024 --max-cached-bytes-mb 12.0`: `18` reqs (`135` tok) in `9.75s` (`13.85 agg tok/s`), `0` compactions, **`18.78×` KV (`7.789 MB`)**, **`0.9825 GiB`** peak.

---

## 5. Honest Engineering Boundaries, Null Results & Autotuner Routing

xFermat establishes clear boundaries where specific optimizations do **not** provide wall-clock gains:

1. **Sub-2-Bit Quantization Limit Without QAT:** Post-training vector quantization (`vptq_2bit_pv`) achieves $26.73$ WT2 PPL on `Qwen2.5-0.5B` (vs. $79.36$ `e2e_qp` and $56,956$ native RTN 2-bit), and $16.63$ WT2 PPL on `Qwen2.5-1.5B`. In `v0.8`, Cayley $R_1$ + blockwise STE QAT reduces `0.5B` `mixed_2_3bit` full-`301K`-WT2 PPL by $-14.8\%$ ($41.16 \rightarrow 35.05$, KL $-12.7\%$), lifts `vptq_2bit` decode $+25.0\%$ ($74.4 \rightarrow 93.0\text{ tok/s}$, `29.36` WT2, `-36.1%` slice PPL `63.80 → 40.74`), and cuts `1.5B` `mixed_2_3bit` WT2 PPL $-7.0\%$ (`20.27 → 18.85`, KL `-27.0%`, `+14.8%` decode to `66.9 tok/s`). In internal `v1.5-R2` surgery sweeps (`benchmarks/v15_r2_surgery_results.json`, commercial compiler), operator-aware `attn4_mlp3` improves over uniform 3-bit KL (`0.4016` vs `0.5686` on `1.5B`), whereas pushing SwiGLU MLP weights down to 2 bits (`attn3_mlp2`) regresses perplexity relative to uniform 3-bit. For production inference, **3-bit (`xfermat_3bit`) and 4-bit (`xfermat_4bit`) remain the recommended tiers**.
2. **Dense Matrix Crossover Points in Bilinear & Modular Kernels:** Sub-cubic Strassen ($O(n^{2.807})$) and AlphaEvolve rank-48 decompositions require auxiliary tensor packing and unpacking. On dense matrices smaller than $4096 \times 4096$, vendor Metal GEMM outperforms polynomial decompositions. Similarly, VQ4 GEMV delivers up to $3.81\times$ speedups at $M=1$, but crosses over at $M \ge 16$ where dense FP16 GEMM is faster. [`FermatEngine(mode="auto")`](src/fermat/engine.py) uses shape autotuning (median $+ 10\%$ hysteresis) to route dense operations to native kernels automatically, while [`fermat.labs`](src/fermat/labs.py) isolates non-LLM algebra primitives cleanly outside the LLM serving path.
3. **KIVI Memory vs. Wall-Clock Scope:** For short prompts ($L < 1024$ tokens), live KIVI introduces modest bit-unpacking overhead. At $L=4096$–$8192$ on live `Qwen2.5-1.5B`, `v0.8` SIMDgroup `D=128` GQA speeds `4K`/`8K`/`16K` Mixed `3.16 bpw` kernels `1.73×`–`2.30×` over `v0.7` (`1.02×`–`1.20×` vs Apple SDPA) and accelerates live `16K` generation `+52.5%` vs `v0.7` (`18.13 → 27.64 tok/s`, `+20.1%` faster than `23.02 tok/s` FP16) while cutting KV RAM `5.06×` (`88.59 MB` @ `16K`, `5/5` Passkey).
4. **Speculative `M=1` GEMV vs. `M=K+1` GEMM Crossover on `8 GB` Apple Silicon:** On `applegpu_g14g`, MLX's split-K `M=1` GEMV kernel (`0.380 ms` 4-bit `2048→11008`, `0.603 ms` BF16 `1536→8960`) is `2.15×–2.58×` faster than `M=2..6` batched GEMM (`0.894 ms` / `1.556 ms` at `M=5`), and online `HadamardQuantLinear` FWHT adds `3.13×` `L=5` overhead on `3B_3b`. Consequently, `0.5B_4b` drafting for `1.5B_4b` (`53.28` vs `71.19 tok/s` vanilla, `0.748×` despite `80.0%` acceptance) / `3B_4b` (`0.665×`) underperforms `M=1` decode for both `fermat` and `mlx_lm`, while `dual_K5` runs `3.20×` faster than untrained half-depth `self_speculative` (`16.65 tok/s`). In `v1.6.0`, compact 11-node `(2,2,1)` `UBTree` drafting raises accepted tokens per step (`2.42 → 3.15 tok/step` with `64/64` parity on `kv_fp16`), yet still runs `0.492×` vanilla `M=1` (`35.78` vs `72.69 tok/s`) on Apple `M2` and shows `19/64` tie-flip divergence under discrete `kv_kivi_4bit`. Speculative decoding only yields net wins on larger `target/draft` speed ratios or `BF16` targets (`1.004×` on `1.5B_BF16`).
5. **`v1.5.x` Orthogonal Key Rotation, 1-Bit Keys, Recall Variance & Cross-Backend Limits:** Rotating Post-RoPE Keys via Hadamard (`TurboQuant`-style) smears static per-channel DC offsets (`99.4%` of Layer-0 Key energy), increasing 2-bit attention-score RMSE **`18×`** vs KIVI (`5.0526` vs `0.2822`; centered/whitened RHT still loses `~1.9×`: `0.5401` vs `0.2813`), and dropping middle-layer Keys to `1-bit` breaks `8K` Passkey retrieval; accordingly, `xFermat` applies `RHT-LM` strictly to **Values** while preserving per-channel asymmetric Keys ($\ge 2\text{-bit}$). On 8 GB `M2`, `v1.5.1` `Qwen3-4B-4bit` `16K ultra_1_85b` restores `5/5` local Passkey (`2.4552 GiB`, `285.91 MB`) where `v1.5.0` H2H scored `2/3`; however, local `Qwen2.5-3B 32K rht_vb3_kor375` still scored `4/5` (`d=0.9='08299'`, whereas Colab T4 `5/5` passed all depths with `kvtuner_balanced_3_16b` and `rht_vb3_kor375`), and on Colab T4 `16K` `Qwen3-4B` (15 seeds) `ultra_1_81b` scored `10/15`, `ultra_1_85b` scored `13/15`, and `ret6_k125_v2` reached `15/15`. Finally, `llama-cli` (`llama.cpp`) was not installed locally, and `mlx-lm --kv-bits 4` failed with a `quantized_matmul` shape error on MLX CUDA `0.32.5`.
6. **`v1.6.x` Hybrid & Sparse MoE Decode Caveats:** `v1.6.1` unblocks `OLMoE` (`q_norm`), `LFM2Moe` (`out_proj`), and `GraniteMoeHybrid` (`rope=None`) fused decode locally (`attach_warnings=[]`, `cos >= 0.9999`), recovers `LFM2.5-1.2B` `16K` steady decode from `8.26` to `65.62 tok/s` (`1.14×` vs stock `57.77`), and runs `granite-4.0-h-micro-4bit` (`8K`) at `22.64 vs 15.96 tok/s` (`1.42×`) under `2.25 GiB`; however, live `granite-4.0-h-micro-4bit` scores `0/5` Passkey in **both** stock FP16 and Fermat modes (`<|end_of_text|>` after 6 tokens natively), and earlier `v1.6.0` Colab T4 sweeps on `OLMoE-1B-7B` (`2.8 vs 47.96 t/s`), `LFM2.5-8B-A1B` (`0/3` base Passkey), and `granite-4.0-h-tiny` (`2/3` `balanced` / `1/3` `ultra` vs `3/3` stock) await post-unblock CUDA re-verification.
7. **`v1.7.0` Shared-Prefix Hybrid & Continuous Decode Boundaries:** While dense `Qwen2.5-1.5B` (`4K`/`8K`) and `Qwen2.5-3B` (`4K`/`8K`) achieve **`5/5` exact token parity** (`min_logit_cos >= 0.999994`) across `SharedPrefixSlotScheduler` / `ContinuousBatchEngine`, hybrid `LFM2.5-1.2B` (`B=4`, `4096`) records **`-18.6%`** shared decode throughput vs unshared `B=4` KIVI (`70.78` vs `86.99 tok/s`, though still `+28.9%` vs stock FP16 `54.91 tok/s`), `0.96×` aggregate decode vs serialized stock FP16 at `16K` (`55.64` vs `58.03 tok/s`, while cutting wall makespan **`48.26×`** and KV **`18.65×`**), and BF16 discrete margin tie-flips (`0/4` at `4K` M1 / `2/5` at `4K` M2 / `3/5` at `8K` M3 vs `5/5` at `16K`).
8. **`v1.8.0` Slot-Pool Scatter vs. Adaptive Compaction & Hybrid Tie Boundaries:** Uncompacted `B_phys=4` slot reuse initially measured **`0.854×`** on `Qwen2.5-3B` `8K` (`13.883s` vs `11.863s` `copy_compact`) due to sparse trailing slot reads and MLX CoW buffer aliasing; `v1.8-M2` adaptive trailing-trim + single-row backfill restores **`1.000×` wall** (`11.777s` vs `11.782s` `copy_compact`, `1.055×` vs fixed `in_place_slots`, `compaction_copies=0`) on `3B` `8K` and **`1.153×` wall / `1.203×` decode** on `1.5B` `8K`. On `LFM2.5-1.2B` (`4K`–`16K`), `flush_residual()` fixes `B=4` shared seam drift (`1/4 → 4/4` top-1 parity), while `8K`/`16K` churn stays at **`10/12`** exact greedy matches vs `B=1` on both `adaptive_slot_pool` and `copy_compact` due to tied 1-ULP `bfloat16` logit flips (`4.23s` @ `8K` = `0.978×` vs `copy_compact`, `4.802s` @ `16K` = `1.003×`).

9. **`v1.9.0` Async Coalescing & Hybrid Two-Level Boundaries:** On `Qwen2.5-1.5B 8K` multi-thread batched decode (`B=4`), interleaved thread batching scores `2/4` exact vs `B=1` (while holding `cos=0.997065` and `top1_match=True`), whereas `16K` (`1.5B`) and `12K`/`16K` (`3B`) achieve **`4/4`** exact parity on both cold & evicted `DocumentKVStore` reload inside `2.0192 GiB`. On hybrid `LFM2.5-1.2B`, store reload matches cold `4/4` across `8K`/`16K` with `doc_isolation_verified=True` and `cos=0.998922–0.999192`, while holding `3/4` exact vs `B=1` and `exact_match_1lvl_vs_2lvl_prompt0=False` at `16K` due to recurrent `ArraysCache` + `bfloat16` tie-flips.

---

## 6. Deployment Guide & CLI Usage (`v1.9.0`)

xFermat Open Inference Runtime (`v1.9.0+`) is distributed on PyPI (`xfermat`) under **Apache License 2.0** alongside `xFermat Studio Pro` & `Private Document Appliance`:

```bash
# Install xFermat Apache-2.0 Open Runtime with LLM streaming & mlx-lm plugin support
pip install "xfermat[llm]"

# Verify GPU kernels / pure-MLX fallbacks, single & async two-level shared-prefix concurrency & Labs
xfermat info
xfermat bench --json
xfermat shared-bench --batch-size 4 --threads 4 --json
xfermat chain-bench --mode two-level --async --threads 4 --batch-size 4 --sys-len 512 --doc-len 1024 --max-cached-bytes-mb 12 --json

# Run local model with fused 4-bit or 3.16-bit KIVI KV cache & 512-tok chunked prefill
xfermat run Qwen/Qwen2.5-1.5B-Instruct --kv-bits 4 --prefill-chunk-size 512 --prompt "Explain Fermat's principle of least time."

# Serve multiple cached documents sharing 1x SystemPolicy via ContinuousBatchEngine.submit_chained
python -c '
import mlx_lm
from fermat import ContinuousBatchEngine, DocumentKVStore
model, tok = mlx_lm.load("mlx-community/Qwen2.5-1.5B-Instruct-4bit")
store = DocumentKVStore()
with ContinuousBatchEngine(model, store=store, max_cached_bytes_mb=120.0) as eng:
    fut = eng.submit_chained(
        tok.encode("Corporate policy rules ..."),
        tok.encode("Contract A ..."),
        tok.encode("List key obligations."),
        max_tokens=64, sys_key="policy-v1", doc_key="docA",
    )
    print(tok.decode(fut.result().tokens))
'
```

---

## 7. Complete Bibliography (20 Foundational Publications)

### Peer-Reviewed Conference & Journal Publications

1. **Hiroyuki Ootomo, Katsuhisa Ozaki, and Rio Yokota.** 2024. DGEMM on Integer Matrix Multiplication Unit. *International Journal of High Performance Computing Applications (IJHPCA)*, 2024.
2. **Manuel Kauers and Jakob Moosbauer.** 2023. Flip Graphs for Matrix Multiplication. In *Proceedings of the 2023 International Symposium on Symbolic and Algebraic Computation (ISSAC '23)*, pp. 385–392.
3. **Tri Dao, Beidi Chen, Nimit Sohoni, Arjun Desai, Michael Poli, Jessica Grogan, Alexander Liu, Aniruddh Rao, Atri Rudra, and Christopher Ré.** 2022. Monarch: Expressive Structured Matrices for Efficient and Accurate Training. In *Proceedings of the 39th International Conference on Machine Learning (ICML 2022)*, PMLR 162:4690–4721.
4. **Albert Tseng, Jerry Chee, Qingyao Sun, Volodymyr Kuleshov, and Christopher De Sa.** 2024. QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks. In *Proceedings of the 41st International Conference on Machine Learning (ICML 2024)*, PMLR 235:48651–48680.
5. **Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré.** 2022. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. In *Advances in Neural Information Processing Systems (NeurIPS 2022)*, 35:16344–16359.
6. **Andrew Lavin and Scott Gray.** 2016. Fast Algorithms for Convolutional Neural Networks. In *IEEE Conference on Computer Vision and Pattern Recognition (CVPR 2016)*, pp. 4013–4021.
7. **Tri Dao and Albert Gu.** 2024. Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality. In *Proceedings of the 41st International Conference on Machine Learning (ICML 2024)*, PMLR 235:10065–10100.
8. **Zechun Liu, Changsheng Zhao, Igor Fedorov, Bilge Soran, Dhruv Choudhary, Raghuraman Krishnamoorthi, Vikas Chandra, Yuandong Tian, and Tijmen Blankevoort.** 2025. SpinQuant: LLM Quantization with Learned Rotations. In *International Conference on Learning Representations (ICLR 2025)*.
9. **Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh.** 2023. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. In *International Conference on Learning Representations (ICLR 2023)*.
10. **Yifei Liu, Jicheng Wen, Yang Wang, Shengyu Ye, Li Lyna Zhang, Ting Cao, Cheng Li, and Mao Yang.** 2024. VPTQ: Extreme Low-Bit Vector Post-Training Quantization for Large Language Models. In *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP 2024)*.
11. **Vage Egiazarian, Andrei Panferov, Denis Kuznedelev, Elias Frantar, Artem Babenko, and Dan Alistarh.** 2024. Extreme Compression of Large Language Models via Additive Quantization (AQLM). In *Proceedings of the 41st International Conference on Machine Learning (ICML 2024)*, PMLR 235:12301–12328.
12. **Wenqi Shao, Mengzhao Chen, Zhaoyang Zhang, Peng Xu, Lirui Zhao, Zhiqian Li, Kaipeng Zhang, Peng Gao, Yu Qiao, and Ping Luo.** 2024. OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models. In *International Conference on Learning Representations (ICLR 2024)*.
13. **Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, and Xia Hu.** 2024. KIVI: A Tuning-Free Asymmetric 2-bit Quantization for KV Cache. In *Proceedings of the 41st International Conference on Machine Learning (ICML 2024)*, PMLR 235:32466–32488.
14. **Junxiong Wang, Daniele Paliotta, Avner May, Alexander M. Rush, and Tri Dao.** 2024. The Mamba in the Llama: Distilling and Accelerating Hybrid Models. In *Advances in Neural Information Processing Systems (NeurIPS 2024)*.
15. **Aviv Bick, Kevin Y. Li, Eric P. Xing, J. Zico Kolter, and Albert Gu.** 2024. Transformers to SSMs: Distilling Quadratic Knowledge to Subquadratic Models (MOHAWK). In *Advances in Neural Information Processing Systems (NeurIPS 2024)*.
16. **Amir Zandieh, Majid Daliri, Majid Hadian, and Vahab Mirrokni.** 2026. TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate. In *International Conference on Learning Representations (ICLR 2026)* (*arXiv:2504.19874*).
17. **Xing Li, Zeyu Xing, Yiming Li, Linping Qu, Hui-Ling Zhen, Yiwu Yao, Wulong Liu, Sinno Jialin Pan, and Mingxuan Yuan.** 2025. KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference. In *Proceedings of the 42nd International Conference on Machine Learning (ICML 2025)* (*arXiv:2502.04420*).

### Preprints & Technical Reports (arXiv)

18. **Yuki Uchino, Katsuhisa Ozaki, and Toshiyuki Imamura.** 2025. Ozaki Scheme II: A GEMM-oriented emulation of floating-point matrix multiplication using an integer modular technique. *arXiv preprint arXiv:2504.08009*.
19. **Alexander Novikov et al. (Google DeepMind).** 2025. AlphaEvolve: A coding agent for scientific and algorithmic discovery. *arXiv preprint arXiv:2506.13131*.
20. **OpenTensor Contributors.** 2024. OpenTensor: Reproducing Faster Matrix Multiplication Discovering Algorithms. *arXiv preprint arXiv:2405.20748*.
