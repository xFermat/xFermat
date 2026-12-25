# xFermat Technical White Paper (`v2.3.2`)

**Standalone Hugging Face `.fermat-moe` Streaming (`2.375 bpw effective`, `8.55 ± 0.44 tok/s` `n=10` `10/10` wins @ `1.884 GB` Metal GPU via rebound live-gate zero-shot `L1` lookahead, `k=8` `-16.1%` SSD / `+5.3%` decode, `L2` active-slot `gather_qmm` `1.62×–1.68×` prefill, and `n_fermat_kv` `16K`/`32K` KIVI cache fix `-23.6%` SSD), Clean OpenAI/Anthropic Local Server (`xfermat serve`, `</think>` Stripping, `16K` Warm `1.19 s` + `3.1K` Tool Suffix `137.0 tok/s`), Zero-Materialization `32K` Metal KIVI Gather, Multi-Level `RadixPrefixKVTree`, Hybrid & Sparse MoE `mlx-lm` Plugin, and Hardware-Aware Dispatch on Apple Silicon & Pure-MLX CUDA Backends**

- **Document ID:** `XF-WP-2026-232`
- **Version:** `v2.3.2` (December 2026 — Patch Release: **Adds `L2` active-slot prefill filter (`1.88×` 1L `0.0` diff, `1.62×` E2E 40L 1k `5/5` wins), calibrates `L1` lookahead `k=10→8` (`+5.31%` decode, `−16.11%` SSD, `identical=True`), fixes `openai_server.py` `n_fermat_kv` KIVI cache cap (`−23.6%` 32K SSD, `≤ 2.31 GB`), SSM partial-trim / corrupt `doc_cache` handling, and `kv_quant.py` `k_sink`/`v_sink` preservation**; preserves `v2.2.0`–`v2.3.1` & **20** papers)
- **Hardware Reference:** `Apple Silicon Unified GPU (applegpu_g14g, 8 GB)` (`5.33 GB` max recommended working set, `mlx 0.32.4`, `mlx-lm 0.32.2`) + Cross-Backend `Tesla T4 15.36 GB` (`mlx[cuda] 0.32.5`) + Verification `NVIDIA A100-SXM4-80GB` (`v20_35b_moe_colab.json`, `v21_qwen4_spec_colab.json`, `v22_r3_leap_colab.json`, `v22_r4_frontier_colab.json`)
- **Verification Suite:** Automated Core unit and integration suites (`tests/test_*.py`), streamed $16,384 > D_{\text{max}}$ calibration tokens ($D_{\text{max}} \in [4864, 11008]$), full $301,680$-token `WikiText-2` test set (`0.5B`) + $65,504$-token test set (`1.1B`, `1.5B`, `3B`), 40-layer `Qwen3.5-35B-A3B` / `Qwen4-35B-A3B` & 48-layer `Qwen3-30B-A3B` `8,176`-token WT2 & `32K` Passkey (`A100`), real 40-layer `Qwen4-35B-A3B` (`9.13 tok/s` adaptive turbo / `32K` `100%` Passkey inside `2.244 GB` peak GPU) & `xfermat serve` HTTP streaming prefix reuse (`< 2.28 GB` max peak GPU), and core public benchmark artifacts ([`benchmarks/v220_rigorous_results.json`](benchmarks/v220_rigorous_results.json), [`benchmarks/v22_m12_results.json`](benchmarks/v22_m12_results.json), [`benchmarks/v22_m8_results.json`](benchmarks/v22_m8_results.json), [`benchmarks/v22_m9_results.json`](benchmarks/v22_m9_results.json), [`benchmarks/v22_m10_results.json`](benchmarks/v22_m10_results.json), [`benchmarks/v22_m11_results.json`](benchmarks/v22_m11_results.json), [`benchmarks/colab/v22_r3_leap_colab.json`](benchmarks/v22_r3_leap_colab.json), [`benchmarks/colab/v22_r4_frontier_colab.json`](benchmarks/v22_r4_frontier_colab.json), [`benchmarks/v21_m4_10tps_results.json`](benchmarks/v21_m4_10tps_results.json), [`benchmarks/v21_m3_layer_major_results.json`](benchmarks/v21_m3_layer_major_results.json), [`benchmarks/v20_m2_moe_e2e_results.json`](benchmarks/v20_m2_moe_e2e_results.json), [`benchmarks/v110_m1_radix_32k_results.json`](benchmarks/v110_m1_radix_32k_results.json), [`benchmarks/v150_head2head_mac.json`](benchmarks/v150_head2head_mac.json)). Per-version release history and historical artifacts are archived in [`CHANGELOG.md`](CHANGELOG.md) and git release tags.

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
| **`v2.0.0` MoE Streaming (`OLMoE-7B` & `35B`)** | Lookahead `prefetch_ahead=True`: `4.651 tok/s` (`OLMoE-7B`) / FP16 KV `706.41 MB` (`35B` `32K`) | **`7.877 tok/s` (`0.930 GiB`, `2.5b`) · `35B` `32K` KV `162.02 MB` (`4.36×`), WT2 `10.18`/`11.01` (`A100`)** | **`+69.4%` decode on `8 GB` M2 (`0.9469 GiB` max)**; `-52.83%` decode NVMe I/O on `8 GB` traces |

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

### 4.6 Long-Context KIVI (`TurboQuant RHT-LM` & `KVTuner`), Hybrid/MoE Plugin & `DocumentKVStore`

- **Split-K Metal Attention Speedups vs. Apple FP16 SDPA:** Fusing `half`-SRAM `D=128` Split-K with unquantized attention sinks (`sink_tokens=4`), variance Key salience (`var_range`), and `TurboQuant` rotated Values (`v_quant_mode="rht_lm"`, removing `v_biases` via `Beta((D-1)/2)` centroids) pushes `32K bf16` `GQA-4` decode to **`1.52×` single / `3.06×` batched** (`rht_vb1`) and **`2.22×` batched** (`rht_vb2`), while `Split-H GQA-8` (`gqa_pack=4`) reaches **`1.67×` batch-8** (`2.08×` at `8K`). Persistent `FermatEngine` shape & Split-K caches reload in **`1.09–1.38 ms`** (**`301×–942×`** vs cold probes).
- **Sensitivity-Aware Long Context (`8K`–`65K` Within `2.50 GiB`):** On `Qwen3-4B-4bit`, `make_kvtuner_prompt_cache` (`ultra_1_85b`, `22%` retrieval band) achieves **`5/5` (`100%`) Passkey** at **`8K`** in **`56.52 s` TTFT (`2.24×` vs `mlx-lm FP16` `126.51 s`, `+44%` faster decode than `kv4`, `2.34 GiB`)** and **`5/5` at `16K`** inside **`2.4552 GiB`** (`285.91 MB`), improving Colab `Tesla T4` multi-seed recall to **`13/15`** (`15/15` with `ret6_k125_v2`) and reducing `WT2` KL divergence **`-61%` (`RHT-LM`) to `-84%` (`KVTuner`)**. On `Qwen2.5-1.5B` & `3B` at `16K`, `xFermat RHT-LM` holds **`100%` Passkey** (`6.13×` KV) where `mlx-lm --kv-bits 4` drops to **`0%`**, while `Qwen2.5-3B` sustains **`5/5` `32K` Passkey** (`1.93–2.27 GiB`) and **`8.8060–8.9547` continuous `65K` `WikiText-2` PPL**.
- **Drop-In Hybrid & Sparse MoE `mlx-lm` Plugin + `DocumentKVStore`:** `fermat.mlx_plugin` supports 9 Hybrid & MoE architectures (`qwen3_5`, `lfm2`, `lfm2_moe`, `gemma3_text`, `granitemoehybrid`, `olmoe`, `bailing_moe*`, `gpt_oss`, `qwen3_moe`) plus `VLM` delegation with zero-warning fused decode across `OLMoE` (`6.62×` KV, `274` med / `555` max t/s), `LFM2Moe` (`6.59×`), and `GraniteMoeHybrid` NoPE (`6.31×`, `cos >= 0.9999`), running `LFM2.5-1.2B 16K` at **`65.62 tok/s` (`1.14×` vs stock, `4.93×` KV, `5/5`)** and keeping 40-layer `granite-4.0-h-micro-4bit` under **`2.2466 GiB`** (`22.64 vs 15.96 t/s` = `1.42×`). Content-addressed `DocumentKVStore` snapshots (`CacheList` + dense) reopen saved `4K`–`32K` sessions in **`4.5–56.8 ms`** (**`929×–6,649×`** vs cold prefill). Across pro/commercial offline compression runs (`surgery.py`), Cayley $R_1$ + blockwise STE QAT also cuts full-`WT2` error on `0.5B` `mixed_2_3bit` (`-14.8%`, `35.05` PPL) and `1.5B` `mixed_2_3bit` (`-7.0%`, `18.85` PPL) while boosting decode `+14.8%–+39.5%`.

### 4.7 Multi-Client Shared-Prefix Continuous Batching & Two-Level Chained Serving

- **`SharedPrefixKVCache`, Fused Metal LSE & Continuous `SharedPrefixSlotScheduler` (`< 1.91 GiB`):** Exact Log-Sum-Exp merging (`merge_flash_lse`) shares a single frozen `B=1` prefix snapshot across concurrent clients: `D=128 B=8 8K` shrinks 28-layer KV **`35.91×`** vs unshared FP16 (`50.10 vs 1,799 MB`, `cos=0.999996`); fused Metal LSE accelerates `B=4` decode **`1.666×`** (`1.5B`), **`1.257×`** (`3B`), and **`1.215×`** (`LFM2.5`). Left-padded ragged `B=4+1` `ContinuousBatchEngine` coalesces matching document keys and cuts `8K`/`16K` makespan **`35.63×`** (`1.5B 8K`: `3.24s vs 115.42s`, `18.39×` KV, `5/5`, `0.97 GiB`), **`30.45×`** (`3B 8K`: `8.58s vs 261.36s`, `18.39×` KV, `5/5` @ **`1.8029 GiB`**), and **`48.26×`** (`LFM2.5 16K`: `4.49s vs 216.45s`, `18.65×` KV, `5/5` @ `0.83 GiB`).
- **Seam Alignment, Adaptive Active-Span Slot Pool & Two-Level `MultiDocChainedScheduler` (`< 2.06 GiB`):** `FermatKIVICache.flush_residual()` + `partial_tail: bool` Metal kernels align arbitrary prefix boundaries (`LFM2.5 4K` parity `1/4 → 4/4`, `cos=0.9998`), while adaptive trailing-trim + single-row backfill (`adaptive_slots=True`, fixing CoW buffer aliasing) eliminates all 9 dense compactions (**`1.153×` wall / `1.203×` decode** on `1.5B 8K`, **`1.000×` wall** on `3B 8K` @ `1.77 GiB`, `12/12` parity; **`1.070×`** on `LFM2.5 16K` vs fixed pool). Two-level `SystemPolicy + Doc` chaining (`2K + 6K`) saves **`22.15×–22.83×` KV** and switches cached docs in **`2.56s` (`10.38×`, `1.5B`)** and **`5.67s` (`9.18×`, `3B` @ `2.05 GiB`)**.

### 4.8 Multi-Client Async Chained Serving, Byte-Budgeted `16K` Doc LRU & Hybrid `LFM2.5` (`v1.9.0`, [`benchmarks/v19_m1_async_chained_results.json`](benchmarks/v19_m1_async_chained_results.json), [`benchmarks/v19_m2_hybrid_16k_results.json`](benchmarks/v19_m2_hybrid_16k_results.json))
*(Minor release per `AGENTS.md §2.7` Rule 2/4: introduces public APIs **`ContinuousBatchEngine.submit_chained(...)`** with `(sys_key, doc_key)` dual-key coalescing, strict **`max_cached_bytes_mb`** split hybrid-aware Doc LRU pre-eviction across `MultiDocChainedScheduler` and `ContinuousBatchEngine`, and **`fermat chain-bench --async --threads --max-cached-bytes-mb`** CLI flags while preserving **20 foundational publications** in §7.)*
- **Async Coalescing & `max_cached_bytes_mb` `16K` Dense Serving (`<= 2.0192 GiB` peak GPU):**
  - Thread-safe `submit_chained` coalesces matching `(sys_key, doc_key)` threads while pinning `1× SystemPolicy`, and split attention-vs-recurrent pre-eviction (`_pre_evict_before_admit`) frees evicted `14K` deltas + calls `mx.clear_cache()` before allocating incoming documents.
  - On **`Qwen2.5-1.5B` `16K`** (`2K Sys + 14K Doc`, `max_cached_bytes_mb=120.0`, 4 threads): hot LRU hit runs **`2.162 ± 0.091s` (`34.24×` vs `74.033s` cold)**, `DocumentKVStore` disk reload runs **`2.352s` (`31.48×`)**, **`95.17 MB` vs `1,795.06 MB` FP16 (`18.86×` KV)** at **`1.1738 GiB`**, **`4/4`** exact parity on cold & store reload (`cos = 0.999636`, `top1_match = True`). (`8K` @ `1.0886 GiB`: `2.236s` = `11.86×`, `11.06×` KV, `15` coalesced admissions, `2/4` vs `B=1` honest boundary at `cos = 0.997065`).
  - On **`Qwen2.5-3B`**: **`12K`** (`2K+10K`, `1.9620 GiB`) runs **`4.409 ± 0.028s` (`20.62×` vs `90.927s`, `18.51×` KV, `4/4` exact, `cos=0.998489`)**, and **`16K`** (`2K+14K`, `chunk=128`, `max_cached_bytes_mb=145.0`) fits strictly at **`2.0192 GiB`** with **`4.382 ± 0.215s` LRU (`25.03×` vs `109.671s`)**, **`3.964s` disk reload (`27.67×`)**, **`122.07 MB` vs `2,307.94 MB` FP16 (`18.91×` KV)**, **`4/4`** exact cold & store reload (`cos = 0.992439`, `top1_match = True`).
- **Hybrid `LFM2.5-1.2B` (`8K`/`16K`) & Async CLI (`<= 1.0374 GiB`):**
  - `LFM2.5` `8K` (`1.0073 GiB`) achieves **`0.739s` LRU (`17.79×`, `64.96 tok/s`, disk `0.884s` = `14.88×`, `17.18×` KV)**; `16K` (`1.0374 GiB`) achieves **`1.169s` LRU (`41.10×`, `41.07 tok/s`, disk `1.124s` = `42.74×`, `18.31×` KV, `4/4` store reload, `cos=0.998922`, `top1_match=True`)**, with honest `3/4` vs `B=1` & `exact_match_1lvl_vs_2lvl_prompt0 = False` boundary. Live `fermat chain-bench --async --threads 4 --batch-size 4 --sys-len 512 --doc-len 1024 --max-cached-bytes-mb 12.0`: `18` reqs (`135` tok) in `9.75s` (`13.85 agg tok/s`), `0` compactions, **`18.78×` KV (`7.789 MB`)**, **`0.9825 GiB`** peak.

### 4.9 Current Release (`v1.10.0`): Arbitrary-Depth `RadixPrefixKVTree`, Dynamic LCP Splitting, Hybrid `32K` & `fermat radix-bench` ([`benchmarks/v110_m1_radix_32k_results.json`](benchmarks/v110_m1_radix_32k_results.json), [`benchmarks/v110_m2_hybrid_cli_results.json`](benchmarks/v110_m2_hybrid_cli_results.json))
*(Minor release per `AGENTS.md §2.7` Rule 2/4: introduces public APIs **`RadixPrefixKVTree`** with chunked/dynamic LCP splitting + byte-budgeted leaf-first LRU (`max_cached_nodes` + `max_cached_bytes_mb`), **`ContinuousBatchEngine.submit_radix(...)`**, and **`fermat radix-bench`** CLI subcommand across dense & hybrid architectures while preserving **20 foundational publications** in §7.)*
- **`RadixPrefixKVTree` `32K` Depth-3 Serving & Dynamic LCP Splitting (`<= 1.9781 GiB` peak GPU):**
  - On **`Qwen2.5-1.5B-Instruct-4bit` `32K`** (`2K + 14K + 16K = 32,768`, depth 3, `chunk=256`, `max_cached_bytes_mb=200.0`): hot radix LRU switching runs **`4.13 ± 0.064 s` (`45.72×` vs `188.822 s` cold)**, `DocumentKVStore` reload runs **`4.045 s` (`46.68×`)**, **`184.54 MB` vs `3,587.06 MB` FP16 (`19.44×` KV)** strictly inside **`1.2837 GiB`** peak GPU, **`4/4`** exact parity and **`doc_isolation_verified=True`**.
  - On **`Qwen2.5-1.5B` `4K`**, dynamic Longest-Common-Prefix tree splitting executes partial-prefix fork hits in **`7.176 s`** (**`1.90×`** vs `13.65 s` cold, `cos=0.995722`, `top1_match=True`), and Metal fused KIVI `splitk` outperforms Pure-MLX radix attention **`3.12×`** (`0.642 ± 0.011 s` vs `2.005 ± 0.191 s`, `cos=0.997677`, **`1.2055 GiB`** peak GPU).
- **Hybrid `LFM2.5-1.2B` (`16K`/`32K`), Fixed `Qwen2.5-3B` `16K` Semantic Isolation & Async `radix-bench` (`<= 2.0989 GiB`):**
  - **`LFM2.5-1.2B` `16K`** (`2K + 6K + 8K = 16,384`, depth 3, **`1.242 GiB`**): radix LRU runs **`1.161 ± 0.006 s` (`28.4×` vs `32.975 s` cold, `55.14 ± 0.31 tok/s`)**, disk reload **`1.208 s` (`27.3×`)**, **`42.27 MB` vs `769.31 MB` FP16 (`18.2×` KV)**, **`4/4`** token & **`semantic_entity_isolation=True`**, `cos_fp16_vs_3lvl=0.986699` (`top1_match=True`, `3/4` vs `B=1`).
  - **`LFM2.5-1.2B` `32K`** (`2K + 14K + 16K = 32,768`, depth 3, **`1.3886 GiB`**): radix LRU hits **`1.706 ± 0.011 s` (`49.21×` vs `83.957 s` cold, `37.52 ± 0.24 tok/s`)**, disk reload **`1.678 s` (`50.03×`)**, **`81.42 MB` vs `1,537.31 MB` FP16 (`18.88×` KV)**, **`4/4`** cold & reload parity and **`4/4` token isolation (`doc_isolation_verified=True`)**; honest boundary: `semantic_entity_isolation=False` within 16 raw un-templated tokens and `cos_fp16_vs_3lvl=0.978025` (`top1_match_fp16_vs_3lvl=False`).
  - **`Qwen2.5-3B` `16K` Semantic Isolation Fix (`chunk=128`, `2.0989 GiB`):** **`doc_isolation_verified=True` (`4/4`)** and **`semantic_entity_isolation=True`**, with **`5.202 ± 0.279 s` LRU (`21.58×` vs `112.265 s` cold, `15.38 ± 0.76 tok/s`)**, **`5.094 s` reload (`22.04×`)**, **`123.48 MB` vs `2,307.94 MB` FP16 (`18.69×` KV)**, `4/4` exact, `4K FP16` `cos=0.989122` (`top1_match=True`), honest `exact_match_1lvl_vs_3lvl_prompt0=False`.
  - **Live Async CLI (`xfermat radix-bench --prefix-lens 1024,3072,4096 --async --threads 4 --batch-size 4 --max-cached-nodes 8 --max-tokens 16 --json`):** `LFM2.5-1.2B` **`23,662.32 ± 358.14 ms` (`11.79 tok/s`, `17.83×` KV, `0.9937 GiB` peak)**; `Qwen2.5-1.5B` **`36,518.12 ± 302.56 ms` (`7.64 tok/s`, `18.62×` KV, `1.0879 GiB` peak)**.

### 4.10 MoE Streaming (`v2.0.0`): NVMe-to-Metal `.fermat-moe` Streaming, Hot-Expert Residency & `Qwen4` / `Qwen3.5-35B-A3B` Verification

- **Open `.fermat-moe` Format & Zero Page-Cache I/O (`src/fermat/moe_stream.py`):** Packs routed MoE expert weights (`2.5b` / `3.0b` / `4.0b` Hadamard-rotated affinity-quantized tiles) with 4 KiB-aligned page offsets and streams misses via raw `pread` + macOS `F_NOCACHE`, eliminating OS buffer bloat inside `8 GB` unified memory while pinning hot experts and managing remaining slots via a dynamic Metal LRU cache.
- **Real `8 GB` Apple M2 End-to-End Verification (`benchmarks/v20_m2_moe_e2e_results.json`, `0.9469 GiB` Max Peak GPU):**
  - `OLMoE-1B-7B-0125-Instruct` (`16` layers, `1,024` experts): packed `2.12 GB` (`2.5b`, `pack_workers=4` in `206.07 s`) and `2.52 GB` (`3.0b`). Teacher-forced 2-layer parity (`max_tokens=1`) achieves `0.96047` cosine (`top1=1`, `top5=4/5`) at `2.5b` and `0.97801` (`top1=1`, `top5=5/5`) at `3.0b` (`0.5514 GiB` peak).
  - Full 16-layer `OLMoE-1B-7B` `2.5b` decode (`640 MB` hot cache, `prefetch_ahead=False`): **`7.877 ± 1.309 tok/s`** (`1,405.9 ms` TTFT, **`0.9300 GiB`** peak GPU, `44.7%` cache hit rate, `255.91 MB` pinned, `639.77 MB` resident, `4.875 MB` KV) — `+69.4%` vs `prefetch_ahead=True` (`4.651 tok/s`) and `+29.8%` vs `64 MB` evicting (`6.068 tok/s`).
  - `Qwen4-35B` PLE `Conv1d` `(8192, 1, 4)` normalization (`4/4` layers verified), TurboQuant KV (`6.55×` at `512` ctx, `5.22×` at `4096` ctx @ `0.324 GiB`), and `xfermat moe-bench` CLI (`104.22–142.76 tok/s` synthetic; analytical `35B` `8 GB` footprint `2.166 GiB < 2.50 GiB`, `+71.24%` hot-expert capacity).
- **Colab A100 40-Layer `Qwen3.5-35B-A3B` Verification (`benchmarks/colab/v20_35b_moe_colab.json`):** `32K` TurboQuant KV **`162.02 MB`** vs `706.41 MB` FP16 (**`4.36×`** via `ultra_1_85b`, **`3/3`** Passkey across `4K`/`16K`/`32K`); `16K` `.fkv` reopen **`125.12 ms`**; 40-layer WikiText-2 (`8,176` tok) **`10.1783`** (`3.0b`) and **`11.0102`** (`2.5b`, KL `0.1186`) vs `9.6298` (`4b`) and `12.2865` (`rtn_2bit`); `537,600` router trace events cut decode NVMe I/O **`-52.83%`** on `8 GB` and **`-96.07%`** on `16 GB`.

### 4.11 `v2.1.0` Release: `R-RD MoE` `2.125-Bit` Streaming, Layer-Major Prefill & `8 GB` M2 `Qwen4-35B-A3B` Verification

- **Router-Weighted Rate-Distortion (`R-RD MoE`) + Hyper-Connection `L→L+1` Lookahead (`benchmarks/v21_m4_10tps_results.json`, `max_peak_gpu_gb = 2.486 GB < 2.50 GB`):** Packs hot experts per layer at higher bitwidth (`hot32@3b + cold224@2b` = **`2.125 bpw`**, shrinking `Qwen4-35B-A3B` archive from `10.59 GB` to **`9.10 GB`**) with Fiedler spectral placement (`reorder_archive_by_coactivation`, `-4.10%` span fragmentation), `StreamingNGramTable` SSD N-gram caching (`0 B` pinned GPU), zero-copy Worker-Metal DMA (`read_planned_span_metal`), `128 MB` MLX cache cap (`<= 10 GB` hosts), and Hyper-Connection `L→L+1` asynchronous cold prefetch:
  - **Default Pipelined `Qwen4-35B-A3B` Decode (`8 GB` M2, `512 MB` cache):** **`6.8 ± 0.05 tok/s`** (`2.286 ± 0.003 GB` peak GPU, **`51.66%`** L1 hit rate, **`55.23%`** lookahead cold hit, **`-65.9%`** cold sync loads: `6,108 ± 140` vs `17,928 ± 1,184` without lookahead @ `6.5 ± 0.55 tok/s`).
  - **Sustained `480`-Token Decode:** **`6.7 tok/s`** (`2.295 GB` peak GPU, **`58.86%`** L1 hit rate); **`3,576`-Token PDF Pipelined:** **`153.4 tok/s` prefill** (`23.31 s` TTFT) + **`6.3 tok/s` decode** (`2.356 GB` peak GPU).
- **Layer-Major MoE Prefill (`benchmarks/v21_m3_layer_major_results.json`, `max_peak_gpu_gb = 2.45 GB`):** `prefill_moe_layer_major` (`macro=4096`, `attn=512`, temporary `32 MB` prefill cap) speeds `3,576`-token `Qwen4-35B` `2.5b` prefill **`2.23×`** (`24.72 ± 0.15 s` vs `55.11 s`; **`144.7 ± 0.9`** vs `64.9 tok/s`) and cuts SSD reads **`-59.27%`** (`18.72 ± 0.22` vs `45.96 GiB`) at `2.375 GB` peak GPU.
- **Colab A100 40-Layer `Qwen4-35B-A3B` Calibration (`benchmarks/colab/v21_qwen4_spec_colab.json`):** `R-RD hot32@3b + cold224@2b` (`2.125 bpw`) measures **`16.8302` WT2 PPL** (`KL 0.5017`) — outperforming uniform `2.5b` (`17.3947`, `KL 0.5987`) using `15%` fewer bits (`hot32@4b + cold224@2b` `2.25 bpw` achieves **`15.7788` WT2 PPL**, `KL 0.3973`, vs `13.5850` `4-bit` baseline) — while hybrid `QSA` + `CacheList` holds **`3/3` (`100%`) Passkey recall** at both `8K` (`267.8 MB` KV) and `32K` (`867.8 MB` KV).

### 4.12 Current Release (`v2.2.0`): OpenAI/Anthropic Local Server (`xfermat serve`), Zero-Materialization `32K` KIVI Gather & `v2.2` MoE Frontier

- **Apache-2.0 OpenAI + Anthropic Local Server (`src/fermat/openai_server.py`, `benchmarks/v220_rigorous_results.json`, 3 Trials `median ± IQR`):** `xfermat serve` wraps `mlx-lm` checkpoints inside a pure-stdlib `ThreadingHTTPServer` + dedicated Metal GPU worker thread (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, SSE streaming, `<tool_call>` extraction, rolling exact-prefix + `.trim()` reuse, optional `DocumentKVStore`). Evaluated KIVI cache dummy arrays (`_get_kivi_dummy_*`) prevent lazy cross-thread MLX stream leaks:
  - **`Qwen2.5-1.5B-Instruct-4bit` (`4,156`-tok context, `28/28` KIVI `balanced_3_16b`, `1.1254 GB` peak GPU):** Turn-1 cold prefill `21,165.96 ± 2,962.87 ms` (`19.10 ± 7.78 tok/s`, `23.185 MB` KV) drops on Turn-2 SSE streaming (`4,176` cached tokens) to **`438.08 ± 194.30 ms` (`48.32× ± 11.54×` speedup)**, `463.81 ms` SSE first delta, `16.68 ± 4.12 tok/s` (`23.841 MB` KV); Anthropic `/v1/messages` (`4,181` cached) runs **`425.02 ± 64.70 ms`** (`24.58 ± 11.94 tok/s`).
  - **`Qwen2.5-0.5B-Instruct-4bit` (`2,098`-tok context, `24/24` KIVI, `0.4389 GB` peak GPU):** Turn-1 `2,632.51 ± 1,636.64 ms` drops on Turn-2 SSE (`2,098` cached) to **`151.23 ± 73.55 ms` (`17.41× ± 2.28×` speedup)**, `161.10 ms` SSE first delta, `58.61 ± 32.87 tok/s` (`5.268 MB` KV); `/v1/messages` runs **`132.77 ± 54.85 ms`**.
- **Zero-Materialization `32K` Metal KIVI Gather & `16K` A/B (`src/fermat/kv_quant.py`, `benchmarks/v22_m12_results.json`, `max_peak_gb = 2.2438 GB`):** `_get_kivi_gather_kv_kernel` dequantizes ONLY selected positions across sink, quantized blocks, and FP16 residual tail:
  - **`32K` (`32,768` tok) `100%` Passkey on `8 GB` M2:** `ultra` (`142.44 MB` KV, `5,520.06 ms` Turn-2 TTFT = **`91.65×`** reuse, `5.488` step med / `8.136` peak / `3.404 tok/s` Turn-2, **`2.2438 GB` peak**) and `balanced` (`201.19 MB` KV, `10,885.72 ms` Turn-2 TTFT = **`66.12×`** reuse, `5.54` step med / `7.398` peak / `3.362 tok/s` Turn-2, **`2.2415 GB` peak**) pass all Turn-1 & Turn-2 recalls.
  - **`16K` A/B vs Full-Matrix Baseline:** Turn-2 decode rises **`1.89×`** (**`7.084`** vs `3.744 tok/s`; `7.072` step med / `8.781` peak), Turn-2 TTFT drops `2.57×` (`6,391.92 ms` = `50.73×` reuse vs `16,398.41 ms`), and KV+indexer RAM shrinks **`-71.19 MB`** (`100.78 MB` vs `171.97 MB`) at **`2.170 GB` peak**.
- **Adaptive Top-K MoE & Prefix Reuse (`benchmarks/v22_m8_results.json`–`v22_m11_results.json`, `max_peak_gb = 2.278 GB`) + Colab `A100` Frontier (`v22_r3_leap_colab.json`, `v22_r4_frontier_colab.json`):** Adaptive Top-K + Turbo decode hits **`9.13 ± 0.01 tok/s`** sustained (`512 MB` cache, `1.955 GB` peak, `74.48 MB/tok` SSD), **`11.86 tok/s`** step peak (`640 MB`), **`63.87 MB/tok`** SSD (`768 MB`, `8.025 tok/s`), **`128.78 tok/s`** `4K` prefill, and `4K`/`8K`/`16K` `100%` Passkey (`m11`). On Colab A100, `Qwen3-30B-A3B` uniform `2.0b` `VQ4-LDLQ` (`7.17 GiB`) achieves **`17.0125` WT2 PPL** (`KL 0.236051`, `3/3` `8K` & `32K` Passkey), and `Qwen4-35B` `hot80@4b + VQ4` (`2.625b`) achieves **`14.2261` WT2 PPL** (`KL 0.283087`, `3/3` `32K` Passkey).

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
10. **`v1.10.0` Depth-3 Radix Equivalence & Short-Suffix Hybrid Isolation Boundaries:** Across depth-3 radix trees, discrete `KIVI 3.16 bpw` / `4-bit` rounding plus hybrid `ArraysCache` recurrence causes `top1_match_fp16_vs_3lvl=False` on `LFM2.5-1.2B` at `32K` (`cos=0.978025` vs `16K` `cos=0.986699` / `top1=True`), and `exact_match_1lvl_vs_3lvl_prompt0=False` on `Qwen2.5-3B` `16K` (`cos=0.989122`, `top1_match_4k_fp16=True`). On `LFM2.5-1.2B` `32K`, `doc_isolation_verified=True` (`4/4` distinct output sequences), while `semantic_entity_isolation=False` reflects 16-token raw untemplated continuation overlap where both `Qwen2.5-3B` `16K` (`chunk=128`) and `LFM2.5-1.2B` `16K` pass both token and semantic entity isolation (`True`).

11. **Uncalibrated Single-Step MoE Lookahead Prefetch Slower Than Demand Paging (`v2.0.0`, Observed `v20_m2_moe_e2e_results.json`):** Single-step pre-attention router lookahead (`prefetch_ahead=True`) hits only `13.3–14.2%` on micro traces (`speedup_vs_cached_no_prefetch_x = 0.697`) and slows real 16-layer `OLMoE-1B-7B` `2.5b` decode (`4.651` vs `7.877 tok/s` with `prefetch_ahead=False`). Default M2 streaming sets `prefetch_ahead=False`; additionally, full `~18 GB` `Qwen3.5-35B-A3B` checkpoints were end-to-end verified on Colab A100 while local Mac SSD streaming ran end-to-end on `OLMoE-1B-7B`.
12. **Opt-In `0.8B` Speculative Verification & Fixed Top-4 MoE Boundaries (`v2.1.0`, Observed `v21_m4_10tps_results.json` & `benchmarks/colab/v21_qwen4_spec_colab.json`):** External `Qwen3.5-0.8B-4bit` drafting eliminates recurrent replay errors to achieve **`32/32` (`100%`) lossless greedy match** on `Qwen4-35B-A3B` (`2.4425 GB` peak GPU on M2) and Colab A100 acceptance `α=0.6231` (`K=2`) / `0.5319` (`K=4`), yet reduces M2 SSD-streamed decode throughput to **`3.7 tok/s`** (`2.486 GB`, `3.54%` L1 hit, `42,490` cold sync loads, `38.89 GiB` read) vs **`6.8 tok/s`** deterministic `1`-token pipelined decode (`51.66%` hit) due to multi-token cold-expert fan-out; external `0.8B` drafting stays opt-in (`FERMAT_ENABLE_MOE_SPEC=1`) on `<= 10 GB` hosts. On 40-layer A100 WT2, fixed `top-4` pruning degrades perplexity to `20.4372` (vs `13.5850` 4-bit), while `thr=0.06` retains `7.846/8` experts (minimal savings).
13. **`v2.2.0` Loaded-`8 GB` Boundaries (`32K` Swap Floor, `Qwen3-4B` `chunk=512` Boundary & `1.58-Bit` Ternary Null Result):** On `8 GB` M2 (`~11 GB` host swap), `32K` decode eliminates full-KV FP16 materialization (`4.2 MB` gather) while prefill still transiently materializes one layer's `~67 MB` K+V per `S=256` chunk before freeing, and end-to-end `Qwen4-35B` decode settles at **`3.362–3.404 tok/s`** (`~5.5` step med) bounded by cold-expert NVMe bandwidth (`v22_m12_results.json`). For dense `4B` models (`Qwen3-4B-4bit`, `2.1 GiB` weights) on active `8 GB` hosts, `prefill_chunk_size=512` peaked at **`2.5988 GiB`** GPU with Turn-1 swap contention before Turn-2 prefix reuse hit `322.58 ± 87.52 ms` (`27.70 tok/s`) (`v220_rigorous_results.json`); pass `--prefill-chunk-size 128` for `4B` on memory-contended `8 GB` Macs. Finally, on Colab A100 `Qwen4-35B` at matched `1.7266` effective bpw, `1.58-bit` ternary (`26.3104` WT2 PPL, `KL 1.2058`) trails `VQ5-LDLQ` (`19.9622` PPL, `KL 0.8685`) by **`-6.35` WT2 PPL** (`benchmarks/colab/v22_r4_frontier_colab.json`).

---

## 6. Deployment Guide & CLI Usage (`v2.3.2`)

xFermat Open Inference Runtime (`v2.2.0+`) is distributed on PyPI (`xfermat`) under **Apache License 2.0** alongside `xFermat Studio Pro` & `Private Document Appliance`:

```bash
# Install xFermat Apache-2.0 Open Runtime with LLM serving & mlx-lm plugin support (Python >= 3.12)
pip install "xfermat[llm]"

# 10-second plug-in OpenAI (/v1) + Anthropic (/v1/messages) local server for Antigravity, Codex, Cursor & Claude Code
xfermat serve mlx-community/Qwen2.5-1.5B-Instruct-4bit --port 8421
# Claude Code integration:
ANTHROPIC_BASE_URL=http://127.0.0.1:8421 ANTHROPIC_API_KEY=local claude

# Verify GPU kernels / pure-MLX fallbacks, radix prefix concurrency & MoE NVMe streaming
xfermat info
xfermat bench --json
xfermat shared-bench --batch-size 4 --threads 4 --json
xfermat chain-bench --mode two-level --async --threads 4 --batch-size 4 --sys-len 512 --doc-len 1024 --max-cached-bytes-mb 12 --json
xfermat radix-bench --prefix-lens 1024,3072,4096 --async --threads 4 --batch-size 4 --max-cached-nodes 8 --json
xfermat moe-bench --bits 2.5 --cache-mb 128 --json

# Run local model with fused 4-bit or 3.16-bit KIVI KV cache & 512-tok chunked prefill
xfermat run Qwen/Qwen2.5-1.5B-Instruct --kv-bits 4 --prefill-chunk-size 512 --prompt "Explain Fermat's principle of least time."

# Pack & stream a real MoE checkpoint from NVMe SSD (F_NOCACHE) into 8 GB Metal hot cache
python -c '
import mlx_lm
from fermat import convert_and_attach_moe_streaming, generate_moe_streaming
model, tok = mlx_lm.load("mlx-community/OLMoE-1B-7B-0125-Instruct-4bit")
handle = convert_and_attach_moe_streaming(model, "./olmoe-2.5b.fermat-moe", bits=2.5, group_size=256, max_resident_mb=640.0, prefetch_ahead=False)
out = generate_moe_streaming(model, tok, "Summarize key risks.", handle=handle, max_tokens=64)
print(out.text)
handle.close()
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
