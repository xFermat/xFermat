# xFermat (`v0.6.0`) — Apple Silicon Open Inference Runtime

**xFermat Open Runtime** provides Apple Silicon Metal GPU kernels, native-speed Safetensors loading, fused 2-bit/4-bit **KIVI KV-cache** decoding (`--kv-bits 4|2`), **3:1 Mamba-2 SSD + SDPA** hybrid layers (`FermatModel`), and an empirical shape autotuner ([`FermatEngine`](https://github.com/xFermat/xFermat/blob/main/src/fermat/engine.py)) unifying 18 peer-reviewed foundations.

> **Open-Core Architecture:** This public repository and PyPI runtime distribute the transparent, pure-source inference engine (`xfermat info`, `xfermat bench`, `xfermat run`, `load_compressed_model`, `FermatKIVICache`, and verified Metal kernels). Proprietary offline weight compression (`Clip-GPTQ`, `4D VPTQ`) and `MOHAWK` distillation modules remain private commercial tools under [`aopas software development`](https://xfermat.com/pricing).

---

## Measured Apple Silicon Summary (`Qwen2.5-0.5B` & `1.5B`)

Full disjoint evaluations, null-result boundaries, and reproducible JSON logs live in [`WHITEPAPER.md`](https://github.com/xFermat/xFermat/blob/main/WHITEPAPER.md) and [`benchmarks/`](https://github.com/xFermat/xFermat/tree/main/benchmarks):

| Benchmark (`8 GB` Apple Silicon GPU, `mlx 0.32.4`) | Strongest Native / Baseline | **xFermat `v0.6.0`** | Verified Gain |
| :--- | :--- | :--- | :--- |
| **`Qwen2.5-0.5B` 3-Bit KL & Decode** | `mlx_lm.awq`: `0.792` KL (`98.3 tok/s`) | **`0.423` KL (`144.1 tok/s`)** | **-47% KL**, **1.47× faster** |
| **`Qwen2.5-0.5B` 4-Bit `WikiText-2` PPL** | `mlx_lm.awq`: `23.86` PPL (`0.132` KL) | **`23.61` PPL (`0.100` KL, `150.4 tok/s`)** | **-25% in-dom KL**, beats AWQ |
| **`Qwen2.5-1.5B` 3-Bit Footprint & Reload** | `2,944.4 MB` BF16 (`21.3 tok/s` swap) | **`783.9 MB` (`3.76×`), `0.70 s` reload, `60.0 tok/s`** | **-12% KL vs AWQ** (`37.36` PPL) |
| **`8K` KIVI KV Cache (`D=128, G=64`)** | FP16 `16.0 MB` / 2b per-token `0.533` cos | **`3.16 MB` (`5.06×`), `0.710 ms`, `0.923` cos** | Live `mlx_lm` KV cut **`2.86×–3.66×`** |
| **`8K` 3:1 Hybrid SSD State & Decode** | Flash `65.5 MB` (`378.7 tok/s`) | **`16.4 MB` (`3.99×`), `457.4 tok/s`** | **`1.21×` decode / `1.53×` prefill** |

*(Honest engineering caveat: 3-bit and 4-bit remain the recommended production PTQ tiers; compact `0.5B` 2-bit post-training weights still trail BF16 on open-ended chat until QAT lands in `v0.7.0`. Under `mode="auto"`, sub-cubic Winograd–Strassen, AlphaEvolve rank-48, ternary LUTs, and 120-bit CRT FP64 stay opt-in where native Apple GEMM/BLAS wins.)*

---

## Runtime Modules Included (`src/fermat/`)

| Module | Capability |
| :--- | :--- |
| [`src/fermat/kv_quant.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/kv_quant.py) | `QuantizedKVCache`, `FermatKIVICache`, fused Metal `L_q=1` register-unpack KIVI (`--kv-bits 4/2`) |
| [`src/fermat/persistence.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/persistence.py) | Sub-second sharded `.safetensors` serialization & `load_compressed_model` |
| [`src/fermat/engine.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/engine.py) | `FermatEngine(mode="auto")` per-shape median + 10% hysteresis autotuner |
| [`src/fermat/io_algebra.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/io_algebra.py) | `flash_tiled_attention` (SDPA auto-routing + Split-KV Metal `FlashDecode`) & `WinogradConv2d` |
| [`src/fermat/ssd_mamba.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/ssd_mamba.py) | Chunked `Q_c=64` Mamba-2 State Space Duality Metal forward + reverse-VJP scan |
| [`src/fermat/structured.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/structured.py) | `HadamardQuantLinear`, `FermatFinalNorm`, `MonarchLinear`, fused Metal SRAM FWHT (`R4`) |
| [`src/fermat/bilinear.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/bilinear.py) | AlphaEvolve `<4,4,4>`, AlphaTensor, Gauss 3M, Winograd-Strassen + bundled `.npz` tables |
| [`src/fermat/rns_ozaki.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/rns_ozaki.py) | Explicit 120-bit CRT-Ozaki II GPU FP64 reconstruction (`7.56e-16` rel. err.) |
| [`src/fermat/ternary.py`](https://github.com/xFermat/xFermat/blob/main/src/fermat/ternary.py) | `OzakiHadamardTernaryLinear` (`T-MAC` Metal SRAM LUTs) |

---

## Quickstart & Security Verification

```bash
# Install runtime (add [llm] to load & stream Hugging Face / mlx-lm models with KIVI)
pip install "xfermat[llm]"

# Verify pure-source package integrity & Metal GPU runtime
xfermat info
xfermat bench --json

# Stream any Hugging Face / mlx-lm model with fused 4-bit KIVI KV cache
xfermat run Qwen/Qwen2.5-0.5B-Instruct --kv-bits 4 --prompt "Explain Fermat's principle."

# Or load a saved compressed xFermat safetensors checkpoint in ~0.7s
xfermat run ./path-to-compressed-model --kv-bits 4 --prompt "Explain Fermat's principle."

# Verify runtime suite
pytest -q
```

- **Supply-Chain Transparency ([`SECURITY.md`](https://github.com/xFermat/xFermat/blob/main/SECURITY.md)):** Pure `py3-none-any` source Python + runtime-compiled Metal shaders (zero compiled `.dylib`/`.so` blobs, zero `pickle` checkpoint loading, zero telemetry).
- **Licensing ([`LICENSE`](https://github.com/xFermat/xFermat/blob/main/LICENSE)):** Free (`€0`) for solo personal & academic use on **1 personal Mac**. Commercial redistribution and business fleets (`€39/seat` Pro, `From €750/mo` Enterprise) are licensed via [xfermat.com/pricing](https://xfermat.com/pricing).
