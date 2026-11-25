# xFermat Technical White Paper (`v0.6.0`)

**Algebraic Weight-and-KV Compression with Hardware-Aware Dispatch on Unified-Memory Apple Silicon**

- **Document ID:** `XF-WP-2026-06`
- **Version:** `v0.6.0` (November 2026)
- **Hardware Reference:** Apple Silicon Unified GPU (`8 GB` tier, `5.33 GB` max recommended working set, `mlx 0.32.4`, `mlx-lm 0.32.2`)
- **Verification Suite:** `36/36` automated unit & integration tests (`tests/test_fermat.py`), disjoint out-of-domain `WikiText-2` evaluation, and reproducible public benchmark artifacts (`benchmarks/`)

---

## Executive Summary

Consumer workstations built on unified-memory Apple Silicon architectures share a single physical memory pool between CPU and GPU. While this removes discrete PCIe host-to-device transfers, local inference reliability and throughput are strictly governed by two physical constraints: **memory capacity** and **memory bandwidth**, not raw FP16 FLOPs. On an `8 GB` system, a `1.5B`-parameter model in BF16 occupies `2.94 GB` in static weights alone (`3.17 GB` peak GPU working set), saturating memory pressure alongside OS allocations and degrading token generation to swap-throttled speeds (`21.3 tok/s`).

Existing compression toolkits force practitioners into an unsatisfactory compromise: naive 3-bit and 4-bit round-to-nearest (RTN) quantization destroys activation outlier channels (`167.9` vs. `45.6` BF16 perplexity on `Qwen2.5-0.5B-Instruct`), while sub-3-bit vector quantization suffers catastrophic slowdowns during calibration and out-of-domain overfitting. Meanwhile, academic linear-algebra optimizations (Winograd–Strassen, rank-48 tensor bilinear schemes, ternary bit-slicing, and modular FP64 rings) frequently run *slower* than vendor Metal GEMMs on real dense matrix shapes when launched uncalibrated.

**xFermat** resolves this engineering gap by unifying **18 peer-reviewed publications** alongside bespoke Metal Shading Language kernels and an **empirical shape autotuner**. Rather than chasing theoretical FLOP counts in isolation, every layer and kernel in xFermat is audited against native Apple Silicon baselines:

1. **Outlier-Free 3-Bit & 4-Bit Weight Surgery (`Clip-GPTQ`):** Combines offline `RMSNorm`-folded random Hadamard rotations (`R1`) and stateless Metal Walsh–Hadamard transforms (`R4`) with sequential full-Hessian GPU GPTQ and per-row group scale clipping. On `Qwen2.5-0.5B-Instruct`, **3-bit KL divergence vs. BF16 drops 47% below `mlx_lm.awq`** (`0.423` vs. `0.792`; `WikiText-2` PPL `34.50` vs. `36.67`) while generating **47% faster (`144.1 tok/s` vs. `98.3 tok/s`)** in `287.6 MB`. On `Qwen2.5-1.5B-Instruct`, 3-bit cuts KL **12% below AWQ** (`37.36` vs. `40.81` PPL) in `783.9 MB` (`3.76×` compression) with **`~0.70 s` cold safetensors reload**.
2. **Contention-Free 2-Bit 4D Vector Quantization & Differentiable Block Reconstruction (`vptq_2bit`):** Replaces scattered GPU atomic M-step contention with row-sliced Metal threadgroup-SRAM reductions (`fermat_vq4_mstep_reduce`), Bayesian MAP Tikhonov shrinkage toward Gaussian Lloyd-Max priors, a 2-step post-GPTQ full-Hessian Gauss-Newton codebook polish, vectorized `uint32`/`float4` Metal SRAM GEMV, and opt-in per-block AdamW reconstruction (`--block-ft-steps`). On `Qwen2.5-0.5B-Instruct`, this slashes 2-bit VQ surgery **4.85×** (`572.4 s → 118.0 s`), lowers `WikiText-2` PPL to `106.47`, and drives in-domain perplexity down **15.3× below scalar 2-bit GPTQ** (`159.12` vs. `2,434.93`; KL `1.281` vs. `4.027`) at **`145.2 tok/s`** in `234.6 MB`. *(We explicitly note below that coherent open-ended 2-bit generation still requires full QAT.)*
3. **Live Block-Grouped KIVI KV-Cache (`--kv-bits 4|2`):** Compresses live autoregressive KV caches in-register without FP16 materialization using block-grouped (`G=64`) per-channel Keys and per-token Values. At `8K` context (`D=128`), Stage-1 SRAM buffer aliasing delivers **`5.06×` KV reduction (`3.16 MB` vs. `16.0 MB`) in `0.710 ms`** while raising RoPE-outlier decode cosine from `0.533` (naive per-token) to **`0.923`**. Integrated directly into `mlx_lm` via `FermatKIVICache`, 4-bit and 2-bit KV caching shrink live `424`-token `Qwen2.5-0.5B` KV footprints **2.86×** (`65.5 tok/s`) and **3.66×** (`62.5 tok/s`).
4. **Linear-Time 3:1 Hybrid SSMs & Empirical Dispatch Honesty:** Combines a `3:1` Mamba-2 SSD + causal SDPA research backbone (**3.99× smaller 8K cache**, **`1.21×` faster decode at `8K`**) with 2-stage teacher distillation (**`52.60` vs. `210.28` equal-step scratch PPL**), explicit 120-bit CRT-Ozaki FP64 recovery (`7.56e-16` relative error), and median+`10%`-hysteresis autotuning that rejects slow theoretical paths on dense shapes.

| Proof Metric (`Qwen2.5-0.5B` & `1.5B` on `8 GB` Apple Silicon GPU) | Strongest Native / Baseline | **xFermat `v0.6.0`** | Verified Advantage |
| :--- | :--- | :--- | :--- |
| **`Qwen2.5-0.5B` 3-Bit KL Divergence & Decode Speed** | `mlx_lm.awq`: `0.792` KL (`98.3 tok/s`) | **`0.423` KL (`144.1 tok/s`)** | **47% lower KL**, **1.47× faster decode** |
| **`Qwen2.5-0.5B` 4-Bit Out-of-Domain `WikiText-2` PPL** | `mlx_lm.awq`: `23.86` PPL (`0.132` in-dom KL) | **`23.61` PPL (`0.100` KL @ `150.4 tok/s`)** | **25% lower in-dom KL**, beats AWQ WT2 |
| **`Qwen2.5-1.5B` 3-Bit Held-Out Perplexity & Size** | `mlx_lm.awq`: `40.81` PPL (`0.425` KL) | **`37.36` PPL (`0.374` KL, `783.9 MB`)** | **12% lower KL**, **3.76× smaller**, `0.70 s` reload |
| **`Qwen2.5-0.5B` 2-Bit 4D VQ Surgery Time & Accuracy** | `v0.5.0` atomic EM: `572.4 s` / Scalar 2b: `2,434.9` PPL | **`118.0 s` (`135.1 s` FT) / `159.1` PPL (`145.2 tok/s`)** | **4.85× faster surgery**, **15.3× lower PPL** |
| **`8K` KIVI KV Cache (`D=128, G=64`)** | FP16 `16.0 MB` / Per-token 2b `0.533` cos | **`3.16 MB` (`5.06×`), `0.710 ms`, `0.923` cos** | Live Qwen KV cut **`2.86×–3.66×`** |
| **`8K` 3:1 Hybrid Cache & MOHAWK Teacher Distillation** | Flash `65.5 MB` (`378.7 tok/s`) / Scratch `210.28` PPL | **`16.4 MB` (`457.4 tok/s`) / `52.60` PPL** | **3.99× smaller KV**, **1.21× faster**, **4.00× < PPL** |

---

## 1. The Unified-Memory Problem Statement

Running language models locally on consumer laptops and desktops (`8 GB`–`16 GB` unified memory) fails under three compounding bottlenecks:

1. **Co-Resident Capacity Cliff:** At FP16/BF16 precision, weights share unified RAM with the macOS kernel, compositor, activations, and growing autoregressive KV caches. Crossing the recommended working set limit (`5.33 GB` on an `8 GB` Apple Silicon GPU) forces page-ins from SSD swap, slashing generation speed (`21.3 tok/s` for `Qwen2.5-1.5B` BF16 vs. `60.0–66.4 tok/s` quantized).
2. **Activation & Rotary Channel Outliers:** Standard transformer activations (`RMSNorm` outputs and SwiGLU `down_proj` intermediates) and rotary-embedded attention keys (`Qwen2.5` uses $\theta_{\text{base}} = 10^6$) concentrate energy in a handful of outlier coordinates. Scalar group quantization wastes almost its entire representable range preserving outliers, collapsing accuracy at 3-bit (`mlx_native_3bit` `167.94` PPL on `0.5B`) and producing pure gibberish at 2-bit (`284,867.5` PPL).
3. **Asymptotic Traps on Modern SIMD Metal GPUs:** Sub-cubic matrix algorithms (`O(n^{2.807})` Winograd–Strassen or rank-48 decompositions), bit-sliced ternary LUTs, and software FP64 modular emulation reduce arithmetic operations on paper but incur extra additions, workspace allocations, register pressure, and non-coalesced reads on GPU. Without an objective runtime autotuner, "faster algorithms" frequently degrade latency compared to hardware-tuned vendor kernels.

xFermat was designed from first principles around a simple rule: **spread variance orthogonally before quantizing, match kernel memory layout to Metal SIMD threadgroups, and dispatch against empirical wall-clock truth.**

---

## 2. System Architecture & How 18 Papers Interlock

xFermat unifies **18 peer-reviewed research papers** across five orthogonal subsystems (`src/fermat/`), ensuring theoretical techniques reinforce rather than fight hardware constraints:

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                     xFermat v0.6.0 FIVE-PILLAR ARCHITECTURE                  │
├──────────────────────────────────────────────────────────────────────────────┤
│ OFFLINE WEIGHT SURGERY (src/fermat/surgery.py, structured.py, codebook.py)   │
│   BF16 Weights ─► R1 Hadamard Absorbed in RMSNorm (SpinQuant)                │
│                ─► Sequential Calibration + Cholesky Hessian (GPTQ / VPTQ)    │
│                ├── 4-bit / 3-bit: Row Scale Clipping + R4 Metal FWHT (QuIP#) │
│                └── 2-bit VPTQ: SRAM MAP M-Step + GN Polish + Block FT (AQLM) │
├──────────────────────────────────────────────────────────────────────────────┤
│ ONLINE RUNTIME & KV ENGINE (src/fermat/io_algebra.py, kv_quant.py, ssd_mamba)│
│   backend="auto" ─┬─► Dense Prefill/Decode: Apple SDPA / Split-KV Metal      │
│                   ├─► Memory-Constrained KV (--kv-bits 4|2): Fused KIVI (G=64)│
│                   └─► Long-Context Research: 3:1 Mamba-2 SSD + MOHAWK Distill│
├──────────────────────────────────────────────────────────────────────────────┤
│ EMPIRICAL DISPATCH GUARD (src/fermat/engine.py, rns_ozaki.py, bilinear.py)   │
│   FermatEngine(mode="auto"): Median + 10% Hysteresis Benchmark Per Shape     │
│   Routes FP64 to CPU BLAS (0.88 ms), Dense to mx.matmul; keeps CRT (120-bit) │
│   and Bilinear Tensors opt-in for explicit accuracy/research guarantees.     │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Why Combining All 18 Sources Was Necessary
Each group of papers covers a blind spot left by the others:
- **Precision & Sub-Cubic Linear Algebra (`01`–`05`, `09`):** *Ozaki Scheme I/II* + CRT recover FP64 precision on integer/low-bit pipelines; *Flip Graphs*, *AlphaEvolve*, *AlphaTensor/OpenTensor*, and *Winograd CNNs* supply exact bilinear decompositions and polynomial reductions. Paired with `FermatEngine(mode="auto")`, xFermat preserves exact math when requested while preventing slower paths from running by default.
- **Incoherence + Second-Order Weight Surgery (`06`, `07`, `11`–`15`):** *SpinQuant* and *QuIP#* flatten weight/activation outliers via orthogonal Hadamard transforms (`R1`, `R4`) without inference overhead at 4-bit, while *GPTQ*, *VPTQ*, *AQLM*, and *OmniQuant* minimize multi-dimensional quantization distortion layer-by-layer and block-by-block. *Monarch* enables compact structured MLPs in trainable architectures.
- **Attention IO & KV Compression (`08`, `16`):** *FlashAttention* eliminates `O(L^2)` HBM materialization via Metal SRAM tiling; *KIVI* solves pretrained KV-cache memory growth at test time using asymmetric per-channel Key and per-token Value quantization.
- **Sub-Quadratic Memory & Teacher Recovery (`10`, `17`, `18`):** *Mamba-2 SSD* provides constant-state token mixing, while *MOHAWK* and *MambaInLlama* bridge the accuracy gap when distilling transformer teachers into `3:1` hybrids.

---

## 3. Mathematical & Kernel Foundations

### 3.1 Incoherent Orthogonal Folding & Hessian-Clipped GPTQ
Given a Transformer RMSNorm weight $\mathbf{g}$ and linear weight $\mathbf{W} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, an orthogonal block-Hadamard matrix $\mathbf{Q} = \mathbf{H}\mathrm{diag}(\mathbf{s})$ satisfies $\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$. Absorbing $\mathbf{Q}$ offline into $\mathbf{W}' = \mathbf{W}\mathbf{Q}$ leaves the normalized residual stream invariant without modifying network semantics at 4-bit (`hadamard_4bit` executes via native `nn.QuantizedLinear` with **zero online Hadamard ops**). At 3-bit (`hadamard_3bit`), an inverse stateless **Fast Walsh–Hadamard Transform Metal kernel (`R4`)** executes in shared SRAM directly before `down_proj`.

For each linear projection calibrated on activations $\mathbf{X}$, xFermat computes the regularized empirical Hessian $\mathbf{H} = \frac{1}{N}\mathbf{X}^\top\mathbf{X} + \lambda \mathbf{I}$ (`damp=0.05`) and its upper-triangular inverse Cholesky factor $\mathbf{U} = \mathrm{chol}(\mathbf{H}^{-1})^\top$. During block-column sequential quantization (`gptq_quantize_linear`), rounding errors $(\mathbf{w}_{:,j} - \hat{\mathbf{w}}_{:,j}) / U_{j,j}$ cancel across unquantized weights within the block, while **Hessian-weighted per-row group scale clipping** (`v0.4+`) searches down-scaled quantization bounds minimizing $(\mathbf{w} - \hat{\mathbf{w}})\mathbf{H}(\mathbf{w} - \hat{\mathbf{w}})^\top$—cutting `Qwen2.5-0.5B` 3-bit KL divergence to **47% below `mlx_lm.awq`**.

### 3.2 Contention-Free 2-Bit 4D Vector Quantization & Block Reconstruction (`v0.6.0`)
Scalar grids have only 4 levels per weight at 2 bits/element. Replacing scalar rounding with **4D Vector Quantization** (`FermatVectorQuantLinear`, `codebook.py`) maps 4 consecutive rotated weights onto a shared `256 × 4` antipodal codebook ($\mathbf{C}_{128:} = -\mathbf{C}_{:128}$, $\mathbf{C}_0 = \mathbf{0}$, indexed via `uint8` -> `2.0 bits/dim`). Three `v0.6.0` engineering derivations make this practical on Apple Silicon:

1. **Contention-Free Metal SRAM M-Step (`4.85×` Faster Surgery):** Earlier GPU E-M steps suffered massive `.at[pair_k].add()` atomic write contention when mapping `~114k` vectors onto `128` buckets (`572.4 s`). `fermat_vq4_mstep_reduce` tiles reduction across row slices in Metal threadgroup SRAM with deterministic `uint` accumulators, cutting total `Qwen2.5-0.5B` 2-bit surgery to **`117.95 s`**.
2. **Bayesian MAP Regularization & 2-Step Gauss-Newton Polish:** On compact calibration sets (`2,539` tokens), unregularized EM overfit tail buckets (`120.69` WT2 PPL), and GPTQ Cholesky feedback altered weights after centroids were fixed. Regularizing the normal equations toward analytical Gaussian Lloyd-Max priors $\mathbf{C}^{(0)}$ via Tikhonov penalty $\lambda = \alpha \bar{d}_A$ and applying two damped full-Hessian Gauss-Newton steps (`_full_h_gn_polish`) after GPTQ lowers out-of-domain `WikiText-2` PPL to **`106.47`** (beating both `v0.4.0` and `v0.5.0`).
3. **Sign-Folded Block Reconstruction & Vectorized SRAM GEMV:** Freezing discrete `uint8` indices while optimizing continuous half-codebooks $\mathbf{C}_{:128}$, group scales, and block `RMSNorm` gains against BF16 activations via `mx.value_and_grad` (`finetune_vq_blocks`, `--block-ft-steps 40`) drops in-domain PPL to **`159.12`** (**15.3× lower** than scalar 2-bit GPTQ). At inference time, `fermat_vq4_gemv` keeps the entire codebook resident in threadgroup SRAM and streams packed `uint32` index tetrads alongside `float4` activation loads—achieving **`1.15×–1.41×`** micro-GEMV speedups (`0.646 ms` at `M=4, 4096²`) and **`145.2 tok/s`** end-to-end decoding.

### 3.3 Block-Grouped Asymmetric KIVI KV-Cache (`kv_quant.py`)
In standard transformers, Keys exhibit persistent channel magnitudes warped by high-base RoPE frequencies ($\theta = 10^6$), whereas Values lack channel dominance but shift token-by-token. `QuantizedKVCache` implements:
- **Block-Grouped Per-Channel Keys (`k_group_size=64`):** Quantizes Key vectors per channel within 64-token time chunks using least-squares-refined affine scales/zero-points (`_quant_opt_affine`), preventing a single distant token from saturating early context scales.
- **Per-Token Values + Streaming FP16 Residual Window (`R=64`):** Newest tokens stay in FP16 for exact local attention before flushing to packed `uint32` words.
- **Fused Register-Unpacking Metal Decode (`L_q == 1`):** Stage-1 Metal kernels (`sh_qs_o` SRAM aliasing + incremental bit-shifts) dequantize 2-bit/4-bit words directly in GPU registers without ever writing FP16 KV tensors to DRAM—cutting `8K` (`D=128`) KV footprints **5.06× (`3.16 MB` vs. `16.0 MB`)** at `0.710 ms` and **`0.923` cosine vs. FP16 SDPA** (vs. `0.533` naive per-token 2-bit). `FermatKIVICache` wraps any `mlx_lm` model via `xfermat run --kv-bits 4|2`.

---

## 4. Empirical Verification Results

All measurements below were captured on an **`8 GB` Apple Silicon Unified GPU (`mlx 0.32.4`, `mlx-lm 0.32.2`)** after restoring allocator cache limits post-surgery so decode throughput reflects steady-state Metal execution. Evaluation splits calibration texts (`2,539` tokens) cleanly from held-out in-domain technical prose (`2,255` tokens) and the public `Salesforce/wikitext` `wikitext-2-raw-v1` test slice (`3,064` tokens). Both `Qwen2.5-0.5B` and `1.5B` tie `lm_head` to 8-bit quantized `embed_tokens`.

### 4.1 Real Pretrained LLM Weight Compression (`Qwen2.5-0.5B` & `1.5B`)

| Model | Method | Surgery (s) | Total MB (`Comp ×`) | In-Dom PPL | In-Dom KL | WT2 PPL (`WT2 KL`) | Decode (`tok/s`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B`** | BF16 Baseline | — | `942.3` (`1.00×`) | `45.63` | `0.000` | `21.39` (`0.000`) | *`74.0` (8 GB ref)* |
| `Qwen2.5-0.5B` | `mlx_native` 4-Bit (RTN) | `0.08` | `330.0` (`2.86×`) | `59.04` | `0.210` | `25.03` (`0.183`) | `163.2` |
| `Qwen2.5-0.5B` | `mlx_lm.awq` 4-Bit | `80.64` | `330.0` (`2.86×`) | `54.26` | `0.132` | `23.86` (`0.120`) | `164.4` |
| `Qwen2.5-0.5B` | **xFermat `R1+Clip-GPTQ` 4-Bit (`v0.6`)** | `71.56` | `330.0` (`2.86×`) | **`50.49`** | **`0.100` (`-25%`)** | **`23.61` (`0.130`)** | **`150.4`** (`0.72 s` load) |
| `Qwen2.5-0.5B` | `mlx_native` 3-Bit (RTN) | `0.19` | `287.4` (`3.28×`) | `167.94` | `1.320` | `53.83` (`1.003`) | `139.3` |
| `Qwen2.5-0.5B` | `mlx_lm.awq` 3-Bit | `110.21` | `287.4` (`3.28×`) | `106.22` | `0.792` | `36.67` (`0.593`) | `98.3` |
| `Qwen2.5-0.5B` | **xFermat `R1+R4+Clip-GPTQ` 3-Bit (`v0.6`)** | `57.39` | `287.6` (`3.28×`) | **`71.10`** | **`0.423` (`-47%`)** | **`34.50` (`0.514`)** | **`144.1`** (`0.87 s` load) |
| `Qwen2.5-0.5B` | `mlx_native` 2-Bit (RTN) | `0.11` | `244.7` (`3.85×`) | `284,867.5` | `8.971` | — | `145.7` |
| `Qwen2.5-0.5B` | Scalar `R1+R4+GPTQ` 2-Bit | `85.85` | `245.0` (`3.85×`) | `2,434.93` | `4.027` | — | `141.0` |
| `Qwen2.5-0.5B` | `vptq_2bit` (MAP EM + GN Polish) | `117.95` | `234.6` (`4.02×`) | `189.66` | `1.500` | **`106.47`** (`1.659`) | *`30.9` (cold post-eval)* |
| `Qwen2.5-0.5B` | **xFermat `vptq_2bit_ft` (`--block-ft-steps 40`)** | `135.08` | **`234.6` (`4.02×`)** | **`159.12`** | **`1.281` (`-68%`)** | `108.45` (`1.675`) | **`145.2`** (Metal GEMV) |
| **`Qwen2.5-1.5B`** | BF16 Baseline | — | `2,944.4` (`1.00×`) | `26.53` | `0.000` | — | *`21.3` (swap-limited)* |
| `Qwen2.5-1.5B` | `mlx_lm.awq` 4-Bit | `335.10` | `939.6` (`3.13×`) | `29.57` | `0.087` | — | `65.7` |
| `Qwen2.5-1.5B` | **xFermat `R1+GPTQ` 4-Bit** | `425.74` | `939.6` (`3.13×`) | **`28.49`** | **`0.085`** | — | **`63.8`** (`0.72 s` load) |
| `Qwen2.5-1.5B` | `mlx_lm.awq` 3-Bit | `355.35` | `783.4` (`3.76×`) | `40.81` | `0.425` | — | `63.1` |
| `Qwen2.5-1.5B` | **xFermat `R1+R4+GPTQ` 3-Bit** | `357.48` | `783.9` (`3.76×`) | **`37.36`** | **`0.374` (`-12%`)** | — | **`60.0`** (`0.70 s` load) |

### 4.2 KIVI KV Compression, Split-KV Kernels & Hybrid SSD Scaling

- **Live `mlx_lm` `Qwen2.5-0.5B` KV Compression (`424` tokens, BF16 weights):**
  - `bf16_kv`: `4.969 MB` KV cache, `1.237 GB` peak RAM, `66.95 tok/s` generation.
  - `kivi_4bit` (`--kv-bits 4`): **`1.734 MB` KV (`2.86×` smaller)**, **`1.108 GB` peak RAM**, **`65.45 tok/s`**.
  - `kivi_2bit` (`--kv-bits 2`): **`1.359 MB` KV (`3.66×` smaller)**, **`1.013 GB` peak RAM**, **`62.49 tok/s`**.
- **Fused Metal KIVI Microbenchmarks (`B=1, Hq=16, Hkv=4, D=128, Lk=8192`):**
  - 4-bit KIVI: **`4.50 MB` (`3.56×` vs. `16.0 MB`)**, `0.5656 ms`, **`0.98123` cosine vs. SDPA**.
  - 2-bit KIVI (`k_group_size=64`): **`3.164 MB` (`5.06×`)**, **`0.7102 ms`** (down from `0.8340 ms` in `v0.5.0`), **`0.92322` cosine** (vs. `0.53298` naive per-token 2-bit).
  - Unquantized Split-KV `L_q=1` Metal FlashDecode: **`0.4723 ms`** vs. `0.4390 ms` Apple SDPA (`cos = 1.0`).
- **3:1 Hybrid SSD + MOHAWK Progressive Distillation (`L=512..8192`, `D=256`, `PreallocatedKVCache`):**
  - Cache drops **`3.77×` (`L=512`) to `3.99×` (`L=8192`: `16.4 MB` vs. `65.5 MB`)**, crossing over in speed at `L >= 2048` to hit **`1.21×` faster decode (`457.4 vs. 378.7 tok/s`)** and **`1.53×` faster prefill (`73.3 vs. 112.2 ms`)** at `8K`.
  - Two-stage teacher distillation lifts hybrid SSD mixer cosine from `0.0845 → 0.8967` (`D=128, 4L`), reaching **`52.60` val PPL (`0.0655` KL vs. `55.77` teacher)** vs. **`210.28` PPL** for equal-step scratch training (**4.00× lower PPL**).

---

## 5. Honest Engineering Boundaries & Null Results

Technical white papers earn trust by documenting where methods do **not** win:

1. **2-Bit Post-Training Coherence Limit:** Although MAP 4D VQ + Gauss-Newton + block tuning slashes 2-bit in-domain perplexity **15.3×** vs. scalar 2-bit (`159.1` vs. `2,434.9`) and **1,790×** vs. native RTN (`284,867.5`), open-ended generation on compact `0.5B` models still drifts semantically relative to BF16 (`45.6` PPL). **Production deployments must use 3-bit or 4-bit PTQ** until end-to-end Quantization-Aware Training (QAT) is added in `v0.7.0`.
2. **Dense Latency of Sub-Cubic & Ternary Kernels:** Winograd–Strassen (`11.15 ms` vs. `6.64 ms` dense at `2048²`), AlphaEvolve rank-48 (`12.76 ms` vs. `3.48 ms` complex64 native), 1-slice ternary Metal (`1.69 ms` vs. `0.92 ms` FP16 at `2000²` Batch 8), and explicit CRT FP64 (`9.40 ms` vs. `0.88 ms` CPU BLAS at `512²`) trade higher latency for memory reduction or 64-bit precision. xFermat's autotuner therefore disables slow paths automatically under `mode="auto"`.
3. **KIVI Breakeven Context Length:** On short prompts (`424` tokens) when weights + KV fit easily in RAM, live KIVI trades ~`2%–7%` decode overhead (`65.5 / 62.5 tok/s` vs. `67.0 tok/s`) for immediate `2.86×–3.66×` KV savings; wall-clock speedups appear at multi-thousand-token contexts where FP16 caches trigger memory bandwidth saturation or swap.
4. **Synthetic MQAR Seed Sensitivity:** Seven-hundred-step synthetic Multi-Query Associative Recall shows training phase-transition variance across random seeds (`18.8%–91.0%`), so xFermat excludes synthetic MQAR from architectural advantage claims.

---

## 6. Deployment Guide & `v0.7.0+` Roadmap

| Workload Objective | Recommended xFermat Mode | Outcome Summary |
| :--- | :--- | :--- |
| **Max Fidelity + Native Speed** | `xfermat compress ... --method hadamard_4bit` | `-25%` KL vs. AWQ, `23.61` WT2 PPL (`0.5B`), `0.72 s` reload, `150.4 tok/s` |
| **Smallest Accurate Production Model** | `xfermat compress ... --method hadamard_3bit` | `-47%` (`0.5B`) / `-12%` (`1.5B`) KL vs. AWQ, `3.76×` smaller (`1.5B`), `144.1 / 60.0 tok/s` |
| **Long Context on Tight Memory** | `xfermat run ./model --kv-bits 4` (or `2`) | Cuts live KV RAM `2.86×–5.06×` directly inside `mlx_lm` |
| **Extreme 2-Bit Research Prototype** | `--method vptq_2bit --block-ft-steps 40` | `15.3×` lower PPL than scalar 2-bit (`159.1` PPL @ `145.2 tok/s`), needs QAT for production |
| **Exact Scientific GPU Linear Algebra** | `FermatEngine().matmul(a64, b64, mode="crt_fp64")` | `7.56e-16` relative error via 120-bit CRT reconstruction (`mode="auto"` uses CPU BLAS) |

### Planned `v0.7.0+` Research & Engineering Milestones
1. **End-to-End 2-Bit QAT / STE over Frozen `vptq_2bit` Structures:** Propagating straight-through estimators across the entire model graph to close the remaining gap between `159.1` and sub-`60` perplexity at 2 bits/weight.
2. **`3B / 7B` Parameter & `32K` Context Validation:** Jointly evaluating 3-bit `Clip-GPTQ` weights with `--kv-bits 2` KIVI caches where unified-memory savings unlock native execution without swap stalls.
3. **Pretrained MambaInLlama Hybrid Conversion:** Applying Weight Surgery + MOHAWK distillation directly onto mid-sized open weights for `O(1)` long-context edge deployment.

---

## 7. Complete Bibliography (18 Peer-Reviewed Foundations)

| # | Citation | Key Mechanism Adopted in xFermat |
| :---: | :--- | :--- |
| **01** | Ootomo, Ozaki & Yokota (2023), *DGEMM on Integer Matrix Multiplication Unit*, [`arXiv:2306.11975`](https://arxiv.org/abs/2306.11975) | Ozaki Scheme I mantissa splitting for integer/low-bit accumulation |
| **02** | Uchino, Ozaki & Imamura (2025), *Ozaki Scheme II: Modular FP GEMM*, [`arXiv:2504.08009`](https://arxiv.org/abs/2504.08009) | Chinese Remainder Theorem (120-bit RNS) GPU FP64 reconstruction |
| **03** | Kauers & Moosbauer (2022), *Flip Graphs for Matrix Multiplication*, [`arXiv:2212.01175`](https://arxiv.org/abs/2212.01175) | Exact low-rank modular/real matrix tensor decompositions |
| **04** | Novikov et al., DeepMind (2025), *AlphaEvolve*, [`arXiv:2506.13131`](https://arxiv.org/abs/2506.13131) | `<4,4,4>` rank-48 complex matrix multiplication kernels |
| **05** | OpenTensor Contributors (2024), *OpenTensor*, [`arXiv:2405.20748`](https://arxiv.org/abs/2405.20748) | Bundled AlphaTensor real & $\mathbb{F}_2$ decompositions |
| **06** | Dao et al. (2022), *Monarch: Expressive Structured Matrices*, [`arXiv:2204.00595`](https://arxiv.org/abs/2204.00595) | `O(D sqrt(D))` block-diagonal + permutation layers for scratch/distill models |
| **07** | Tseng et al. (2024), *QuIP#: Hadamard Incoherence & Lattice Codebooks*, [`arXiv:2402.04396`](https://arxiv.org/abs/2402.04396) | On-chip Walsh–Hadamard incoherence & 4D antipodal codebook foundations |
| **08** | Dao et al. (2022), *FlashAttention: Exact IO-Aware Attention*, [`arXiv:2205.14135`](https://arxiv.org/abs/2205.14135) | Online-softmax SRAM tiling eliminating `O(L^2)` attention memory |
| **09** | Lavin & Gray (2015), *Fast Algorithms for Convolutional Neural Networks*, [`arXiv:1509.09308`](https://arxiv.org/abs/1509.09308) | Winograd minimal filtering & polynomial CRT transforms |
| **10** | Dao & Gu (2024), *Transformers are SSMs (Mamba-2 SSD)*, [`arXiv:2405.21060`](https://arxiv.org/abs/2405.21060) | Chunked `Q_c=64` SSD metal scan & reverse-VJP linear-time layers |
| **11** | Liu et al. (2024), *SpinQuant: LLM Quantization with Learned Rotations*, [`arXiv:2405.16406`](https://arxiv.org/abs/2405.16406) | Basis for QuaRot-style offline `RMSNorm`-folded `R1/R4` Hadamard rotations |
| **12** | Frantar et al. (2022/2023), *GPTQ*, [`arXiv:2210.17323`](https://arxiv.org/abs/2210.17323) | Cholesky inverse-Hessian block column error feedback (`gptq_quantize_linear`) |
| **13** | Liu et al. (2024), *VPTQ: Extreme Low-Bit Vector PTQ*, [`arXiv:2409.17066`](https://arxiv.org/abs/2409.17066) | Hessian-weighted 4D vector quantization extended with MAP EM + GN polish |
| **14** | Egiazarian et al. (2024), *AQLM: Additive Quantization*, [`arXiv:2401.06118`](https://arxiv.org/abs/2401.06118) | Frozen-index block-wise differentiable codebook reconstruction (`--block-ft-steps`) |
| **15** | Shao et al. (2023/2024), *OmniQuant*, [`arXiv:2308.13137`](https://arxiv.org/abs/2308.13137) | Joint block-level scale, clipping & normalization refinement (`finetune_vq_blocks`) |
| **16** | Liu et al. (2024), *KIVI: Tuning-Free 2-Bit KV Cache*, [`arXiv:2402.02750`](https://arxiv.org/abs/2402.02750) | Per-channel Keys (`G=64`), per-token Values, and FP16 tail (`FermatKIVICache`) |
| **17** | Bick et al. (2024), *Transformers to SSMs (MOHAWK)*, [`arXiv:2408.10189`](https://arxiv.org/abs/2408.10189) | Progressive two-stage mixer-cosine + logit distillation (`distill_attention_to_ssd`) |
| **18** | Wang et al. (2024), *The Mamba in the Llama*, [`arXiv:2408.15237`](https://arxiv.org/abs/2408.15237) | Hybrid attention-to-SSM architectural conversion roadmap |
