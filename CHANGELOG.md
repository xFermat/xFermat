# Changelog

Release notes for the **xFermat (`fermat`)** Python package, custom Metal GPU kernels, LLM quantization surgery engine, and CLI.

---

## `v2.3.2` — 2026-12-25

**SemVer Rationale (`PATCH` per `AGENTS.md §2.7` Rule 1 & Rule 4):** `v2.3.2` is a pure bug-fix and existing-path optimization patch on `src/fermat/moe_stream.py`, `src/fermat/openai_server.py`, and `src/fermat/kv_quant.py` — adding an active-slot filter to existing `L2` prefill, calibrating the existing `L1` lookahead `k` default (`10 → 8`), and fixing three production correctness bugs (`_dynamic_decode_moe_cache_cap_mb` KIVI attribute lookup, partial-trim SSM double-trim / corrupt `doc_cache` quarantine, and `QuantizedKVCache._ensure_residual` sink preservation) with **zero new public APIs and zero new mathematical/research primitives** (preserving **20 foundational publications: 17 peer-reviewed + 3 arXiv preprints**).

### Highlights (`8 GB` Apple M2, 100% Apache-2.0 Public Path, `all_under_2_45_gb: true`)
- **`L2` Active-Slot Prefill Filter (`src/fermat/moe_stream.py`, `benchmarks/v232_l2_active_filter_results.json`):**
  - Eliminates dummy-padded inactive expert slots in `_L2GatherPrefetcher.forward_layer` and caches unpacked `qmm_args` on `MetalPackedMatrix` with early unused lookahead cancellation.
  - Isolated 1-layer `1,024`-tok R-RD (`n=10`): `56.76 ± 1.30 → 30.25 ± 1.87 ms` (**`1.88×`, `−46.7%`, `max_abs_diff = 0.0`**).
  - E2E 40L `Qwen3.5-35B-A3B` (`n=5` interleaved AB/BA, `10/10` wins): short `242`-tok `8.232 → 7.109 s` (**`1.16×`**, `2.343 GB`, `identical=True`), `712`-tok `10.834 → 6.684 s` (**`1.62×`, `106.5 tok/s`**, `2.368 GB`).
- **`L1` Lookahead Default Calibration `10 → 8` (`FERMAT_MOE_L1_LOOKAHEAD_K=8`, `benchmarks/v232_public_k8_m2_results.json`):**
  - Interleaved `n=5` AB/BA (`4K`, `800 MB`): `7.54 ± 0.29 → 7.94 ± 0.22 tok/s` (**`+5.31%`, `4/5` wins, max `8.10 t/s`**), cutting SSD reads **`−16.11%`** (`199.08 → 167.01 MB/tok`), raising prefetch hit ratio `54.2% → 65.2%` (`identical_greedy_text=True`, `peak = 2.321 GB`).
- **KIVI Long-Context MoE Cache Cap Fix & Calibration (`src/fermat/openai_server.py`, `benchmarks/v232_32k_kv_cap_fix_results.json`):**
  - Fixed `_dynamic_decode_moe_cache_cap_mb()` reading non-existent `.compressed_layers` instead of `KVAttachmentReport.n_fermat_kv`, which previously misestimated FP16 KV and crushed `16K`/`32K` MoE cache caps (`460 → 675 MB` at `16K`, `128 → 515 MB` at `32K` under calibrated `2150 MB` KIVI budget).
  - Cuts `16K` SSD traffic **`−11.0%`** (`286.3 → 254.8 MB/tok`, `477 → 695` resident experts, `peak = 2.310 GB`) and `32K` SSD traffic **`−23.6%`** (`342.3 → 261.6 MB/tok`, `137 → 502` resident experts, `peak = 2.295 GB`, `identical_greedy_text=True`).
- **Production Correctness Fixes (`src/fermat/openai_server.py`, `src/fermat/kv_quant.py`):**
  - Prevented partial `trim()` failures from falling through into `_ssm_checkpoint` double-trim corruption and auto-quarantined corrupt non-security `doc_cache` descriptors (`tests/test_openai_server.py`: `90 passed`).
  - Fixed `QuantizedKVCache._ensure_residual()` never to zero already-populated `k_sink`/`v_sink` attention sinks when lazily recreating `k_res`/`v_res` (`tests/test_mlx_plugin_and_doc_cache.py`: `72 passed`).

### Honest Boundaries
- `32K` KIVI decode wall speed was neutral (`4.51 → 4.41 tok/s`, `2/5` wins under `7.5–8.6 GB` host swap + `32K` attention overhead) despite the `−23.6%` SSD reduction.
- Standalone `shared_expert` SSD overlap on public `affine2b` (`benchmarks/v232_public_shared_overlap_m2_results.json`) measured `+1.88%` (`2/5` wins, within noise) and was honestly reverted from public `moe_stream.py`.
- Peak Metal GPU (`1.88–2.37 GB`) counts **Metal GPU memory only**; macOS host swap remains active on `8 GB` Macs during `35B` runs.

---

## `v2.3.1` — 2026-12-22

**SemVer Rationale (`PATCH` per `AGENTS.md §2.7` Rule 1 & Rule 4):** `v2.3.1` is a pure bug-fix and existing-path optimization patch on `src/fermat/moe_stream.py` and `src/fermat/openai_server.py` — fixing a 4-release (`v2.0–v2.3.0`) pre-quantization gate-binding bug and optimizing existing MoE lookahead/prefill paths with **zero new public APIs and zero new mathematical/research primitives** (preserving **20 foundational publications: 17 peer-reviewed + 3 arXiv preprints**).

### Highlights (`8 GB` Apple M2, 100% Apache-2.0 Public Path, `all_under_2_45_gb: true`, `max_peak = 2.3291 GB`, `all_ok: true`)
- **4-Release Gate-Rebind Bug Fix (`_rebind_streaming_gates` in `src/fermat/moe_stream.py`):**
  - `_wire_streaming_layers()` previously bound `sw.gate_module`, `sw.next_gate`, and `_HC_LOOKAHEAD_HOOKS` **before** `_try_quantize_pinned_mlx_model()` replaced `block.gate` with `QuantizedLinear`, leaving gate references pointing at uninitialized random weights (`self r@8 = 3.35%`).
  - Rebinding live post-quantization gates across all 40 `Qwen3.5-35B-A3B` layers restores **`self r@8 = 98.98%`** and exposes zero-shot **`gate_{L+1}(h_L) -> true_{L+1}` recall@8 = `83.05%`, recall@12 = `93.83%`, recall@16 = `96.64%`** (0 CU, 0 training).
- **Staged Zero-Shot `L1` Lookahead (`k=10`, `FERMAT_MOE_L1_LOOKAHEAD_K=10`, `benchmarks/v231_delta_results.json`):**
  - Piggybacks `next_gate(flat_x)` into layer `L`'s single GPU→CPU `indices` sync with demand-first priority and non-polluting `F_NOCACHE` staged spans (`openai_server.py` preserves `prefetch_ahead=True` when `next_gate` + `router_lookahead` are live).
  - Exact `v2.3.0` `4K` `512 MB` `n=10` AB/BA: `L1=0` `7.79 ± 0.54 tok/s` (`145.5 MB/tok`, `1.19 GB/s`, `1.877 GB`) → **`L1=1` `8.55 ± 0.44 tok/s` (`+9.69%`, `10/10` wins, `231.0 MB/tok`, `2.07 GB/s` SSD, `prefetch_hit_ratio=0.5605`, `1.884 GB` peak GPU, `all_pairs_identical_text=true`)**.
  - Interleaved `k`-sweep (`k ∈ {0, 6, 8, 9, 10}`, `n=3`) confirmed `k=10` as optimal (`+6.2%`, `8.93 t/s`, `233 MB/tok`); fresh-prompt `n=5` AB/BA hit **`8.92 ± 0.19` vs `7.41 ± 0.23 tok/s` (`+20.3%`, `5/5` wins, `1.891 GB` peak, identical)**.
- **`L2` Double-Buffered `F_NOCACHE` + Sorted `mx.gather_qmm` Prefill (`FERMAT_MOE_L2_GATHER=1`):**
  - Scoped strictly to `64 <= macro_len <= 1536` hybrid pre-norm MoE prefills (`L+1` only, `pool_meta=1`, `pool_io=4` × `32 MB` preads; cleanly falls back on `2.5`-bit / VQ / CRC / mmap).
  - `n=3` AB/BA (`6/6` wins): **`341` tok `7.713 → 5.500 s` (`1.40×`, `−28.7%`, `1.784 GB`)**, **`1,024` tok `10.162 → 6.059 s` (`1.68×`, `−40.4%`, `169.0 t/s`, `2.053 GB`)**.
- **Real Subprocess `xfermat serve` Verification (`benchmarks/v231_server_smoke_results.json`):**
  - `boot_s = 4.071 s`, strict `version = 2.3.1` / `X-Fermat-Version: 2.3.1`, `peak_gpu_gb = 2.3291 GB`, `last_decode_tok_s = 7.69`, `4/4` OpenAI SSE coding-agent steps (`list_files → read_file → edit_file → stop`), `2/2` Anthropic `/v1/messages` (`tool_use → end_turn`), `0` XML / `</think>` leaks, `SIGTERM rc = 0`, `0` tracebacks.

### Honest Boundaries
- Peak Metal GPU (`1.784–2.329 GB`) counts **Metal GPU memory only**; macOS host swap was active (`7.90 → 8.54 GB` in `L1` `n=10`, `7.14 → 8.90 GB` in server smoke) on an `8 GB` M2.
- `L2` sorted `mx.gather_qmm` introduces minor floating-point accumulation rounding vs baseline: `341`-tok greedy 32-step exact match = **`True`** (`mean KL = 0.001011`), `1,024`-tok `top1_match = True` (`step0 KL = 0.002864`); set `FERMAT_MOE_L2_GATHER=0` to disable.
- `L2` is intentionally disabled above `macro_len > 1536` (`4K` with `L+2` lookahead previously spiked to `3.39 GB`).

---

## `v2.3.0` — 2026-12-22

**SemVer Rationale (`MINOR` per `AGENTS.md §2.7` Rule 2 & Rule 4):** `v2.3.0` promotes the public Apache-2.0 Open Runtime to a clean `MINOR` release uniting **self-contained Hugging Face `.fermat-moe` auto-download bundles** (`xfermat serve xFermat/Qwen3.5-35B-A3B-rrd-2.375bit-moe`, zero external 17 GB source snapshot required), **thinking-tag stripping & structured Anthropic `thinking` blocks** (`_split_thinking`, upgraded `_ToolStreamFilter`), **strict runtime version resolution** (removing the silent `"2.2.0"` fallback), **default `512 MB` MoE cache restored via `n=10` interleaved AB/BA proof**, **real `16K` warm + `3.1K` tool-output suffix prefill**, and **tag-triggered PyPI publishing CI** — preserving **20 foundational publications (17 peer-reviewed + 3 arXiv preprints)**.

### Highlights (`8 GB` Apple M2, 100% Apache-2.0 Public Path, `all_under_2_45_gb: true`, `max_peak = 2.3885 GB`, `all_agent_checks_ok: true`)
- **2-Command Standalone Hugging Face Bundle (`https://huggingface.co/xFermat/Qwen3.5-35B-A3B-rrd-2.375bit-moe`):**
  - `10/10` files live (`11.0 GB` / `10.26 GiB` disk: `8.95 GiB` `experts.fermat-moe` + `1.28 GiB` non-expert `model.safetensors` + tokenizer/config, `"source_model_dir": "."`, `2.375 bpw effective` = `hot32@3b + cold224@2b`).
- **Interleaved `n=10` AB/BA (`4K`, `ultra_1_85b`, `benchmarks/v230_rigorous_results.json`) — `512 MB` Default Wins `9/10`:**
  - **`512 MB` default (`moe_cache_auto=False`):** median **`7.48 ± 0.81 tok/s`** (`mean 7.49`, range `6.85–8.04`), SSD `142.2 MB/tok` (`~1.12 GB/s`), **`1.876 GB` peak Metal GPU** (`-320 MB` leaner than `896 MB`).
  - **`896 MB` (honest negative reversal):** median `6.565 ± 0.99 tok/s` (`-12.23%`, `1/10` wins), SSD `121.5 MB/tok` (`0.83 GB/s`), `2.196 GB` peak Metal GPU — the extra `+320 MB` GPU allocation starved macOS unified-memory page cache under swap.
- **`16K` Warm Coding-Agent Prefix (`--doc-cache`) + `3.1K` Tool-Output Suffix (`0` `.pkl`):**
  - Cold `11,277` tok: `65.9 s` (`171.0 tok/s`), `2.152 GB`, `stop=tool_use`, `0` `</think>` leaks.
  - Cold-process restart reopen: `doc_hit=True`, `11,273/11,277` cached in **`1,185.3 ms` (`55.6×` faster)**, `97.51 MB` `.safetensors`, `2.034 GB`.
  - Appended `3,125`-token tool output suffix: **`22.8 s` (`137.0 tok/s`, `moe_layer_major_prefill=True`)**, `6.42 tok/s` decode, **`1.989 GB` peak GPU**.
- **Clean Coding-Agent Loop & Thinking-Tag Fixes (`512 MB` default, `version=2.3.0`, `SIGTERM rc=0`):**
  - OpenAI 4-step SSE (`list_files → read_file → edit_file → stop`, `role: "developer"`, `include_usage: true`): **`7.11 / 7.04 / 6.01 / 7.35 tok/s`**, **`1.925–2.013 GB`** peak GPU, `0` XML / `0` `</think>` leaks, `X-Fermat-Version: 2.3.0`.
  - Anthropic `/v1/messages` 2-turn SSE: `tool_use → end_turn` (`"The weather in Berlin is currently 19°C and clear."`), `0` `</think>` leaks, `thinking` blocks emitted only when `thinking.type="enabled"`.
- **Dense `Qwen3-4B-4bit` Regression (`ultra_1_85b`, auto-`chunk=128`, `SIGTERM rc=0`):**
  - `16K`: **`20.48 tok/s`** cold (`76.8 s`, `2.389 GB`, `T1 hit=True`) → Turn-2 **`45 ms`** (`22.28 t/s`, `2.322 GB`, `T2 hit=True`).
  - `8K`: **`23.83 tok/s`** cold (`33.9 s`, `2.295 GB`, `T1 hit=True`) → Turn-2 **`48 ms`** (`2.240 GB`, honest note: T2 hit `max_tokens=96` narrating before printing final digits).
- **CI & Packaging Fixes:** Removed silent `"2.2.0"` fallback in `_runtime_version()`, moved `__version__` to top of `fermat/__init__.py`, and added `push: tags: ["v*"]` to `.github/workflows/publish-pypi.yml`.

### Honest Boundaries
- Peak Metal GPU (`1.876–2.389 GB`) counts **Metal GPU memory only**; macOS host swap grew `5,275.6 → 9,077.4 MB` during `35B` runs on an `8 GB` M2.
- The standalone `Qwen3.5-35B-A3B` bundle occupies **`11.0 GB` on disk** and runs at **`2.375` effective bpw** (Colab `L4`: `KL 0.152`, WT2 PPL `9.65 → 11.50`, `+19%` vs 4-bit).
- `16 GB+` Mac benchmarks, notarized Studio `.dmg`/`.pkg` (requires Apple Developer ID), and real anonymized scanned *Akte* + 5-client Mac mini LAN proofs remain pending.

---

## `v2.2.18` — 2026-12-21

**SemVer Rationale (`PATCH` per `AGENTS.md §2.7` Rule 1 & Rule 4):** `v2.2.18` updates the public GitHub `README.md` from stale `v2.2.1` numbers (`2.57 tok/s`) to current verified `v2.2.11`–`v2.2.18` metrics and adds end-to-end real subprocess `xfermat serve` CLI + `Qwen3-4B` `8K/16K` regression proof (`benchmarks/v2218_public_subprocess_cli_and_qwen3_regression_results.json`) — **with zero `src/` changes, zero new public APIs, and zero new mathematical/research primitives** (preserving **20 foundational publications: 17 peer-reviewed + 3 arXiv preprints**).

### Highlights (`8 GB` Apple M2, 100% Apache-2.0 Public Path, `all_under_2_45_gb: true`, `max_peak = 2.4452 GB`)
- **Real Subprocess `python -m fermat serve` Proof (`Qwen3.5-RRD-2.125b`, default auto-`896 MB`):**
  - Booted in `4.993 s` (`moe_cache=896 MB`, `ultra_1_85b`). Ran a **4-step realistic OpenAI SSE coding-agent loop** (`role: "developer"`, `include_usage: true`: `list_files` → `read_file` → `edit_file` → final answer `"The file \`config.py\` was edited to set \`TIMEOUT\` to 30."`): **`6.54 / 6.36 / 5.19 / 5.08 tok/s`**, **`<= 2.2473 GB` peak GPU**, `0` XML leaks, `usage` chunks + `2` `X-Fermat-*` headers on all 4 steps.
  - Anthropic `/v1/messages` multi-turn SSE (`tool_use` → `tool_result`): exact 6-event order, `0` XML leaks, recalled `"19C, clear"`, `cache_read_input_tokens: 264`. Graceful `SIGTERM` (`rc=0`, `0` tracebacks).
- **Dense `Qwen3-4B-4bit` Subprocess Regression (`ultra_1_85b`, auto-`chunk=128`, `SIGTERM rc=0`):**
  - `8K` (`'492817'` HIT): **`20.56 tok/s`** cold (`139.8 MB` KV, `2.3352 GB`) → T2 **`852.40 ms`** (`13.77 t/s`, `2.2964 GB`).
  - `16K` (`'673519'` HIT): **`19.79 tok/s`** cold (`276.2 MB` KV, **`2.4452 GB`**, `+0.6 MB` vs `v2.2.6`) → T2 **`735.57 ms`** (`17.83 t/s`, `2.4131 GB`).
- **Refreshed Public GitHub `README.md`:** Replaced stale `v2.2.1` table (`2.57 tok/s`) with verified `v2.2.11`–`v2.2.18` metrics, removed obsolete `--prefill-chunk-size 128` / `--moe-cache-mb 512` quickstart flags, and added `48K` `398.6×` restart + `Qwen3-4B 16K` parity vs `mlx-lm`.

### Honest Boundaries
- Anthropic Turn-2 hit `max_tokens=48` (`stop_reason="max_tokens"`) while narrating reasoning before the concise answer (still recalled `"19C, clear"` cleanly). `16K` `Qwen3-4B` cold reused `3,979` shared prefix tokens from the `8K` document.

---

## `v2.2.17` — 2026-12-21

**SemVer Rationale (`PATCH` per `AGENTS.md §2.7` Rule 1 & Rule 4):** `v2.2.17` adds reproducible long-context safety and speed proof (`benchmarks/v2217_public_auto896_longctx_and_warm_ids_results.json`) for `v2.2.16`'s `moe_cache_auto=True` (`32K` `Qwen3.5-RRD` + standalone `Qwen4-35B` `8K`/`16K`) and records an honest negative A/B declining eager `hot_ids.json` prewarm — **with zero `src/` changes, zero new public APIs, and zero new mathematical/research primitives** (preserving **20 foundational publications: 17 peer-reviewed + 3 arXiv preprints**).

### Highlights (`8 GB` Apple M2, 100% Apache-2.0 Public Path, `all_under_2_45_gb: true`, `max_peak = 2.4089 GB`)
- **`Qwen3.5-RRD 32K` (`32,085` tok) Safety & Speed (`moe_cache_auto=True → 896 MB`, `post_close=0.4 MB`):**
  - **Cold `32K` (`'739184'` HIT):** **`3.30 tok/s` (`+29.4%` vs `v2.2.11`'s `2.55 tok/s` at `512 MB`)**, `101.23 tok/s`, `194.496 MB` KV, **`2.2313 GB` peak** (`-11.4 MB` vs `v2.2.11`).
  - **Turn-2 `32K` (`cached=32,081` HIT):** **`3.98 tok/s` (`+35.4%` vs `v2.2.11`'s `2.94 tok/s`)**, **`4,232.45 ms` (`74.9×` vs cold)**, **`1.8689 GB` peak**.
  - Verified `48K` cap math (`1,315.0 MB` pinned): prefill `73.0 MB` (`<= 128 MB`), decode est `605.0 MB`.
- **`Qwen4-35B` Standalone `8K` & `16K` (`512 MB` preserved, `0` wasted HC prefetches):**
  - **`8K` (`'582914'` HIT):** cold `6.11 tok/s` (`111.19 t/s`, `261.55 MB` KV, `2.2351 GB`, `1,526` HC hits / `0` wasted) → T2 **`6.30 tok/s`** (`2,909 ms`, `2.2112 GB`).
  - **`16K` (`'614829'` HIT):** cold `3.83 tok/s` (`111.97 t/s`, `455.30 MB` KV, **`2.4089 GB`**, `1,984` HC hits / `0` wasted) → T2 **`6.06 tok/s`** (`2,777 ms`, **`2.2011 GB`**). Post-`close()`: `0.40–0.41 MB`.

### Honest Boundaries
- Eager zero-pickle `hot_ids.json` warm-start (`3,468 B`, `891` IDs) doubled `tok 1–15` cold-restart hit rate (`0.23 → 0.46`) and cut `541–599 MB` (`-7.2%`) SSD reads, but eager `+685–2,789 ms` loading regressed TTFT (`1.0 s → 1.83–11.37 s`) and total 42-tok wall time (`8.29 → 9.15 s`, `8.97 → 18.18 s`). Declined cleanly from default path.

---

## `v2.2.16` — 2026-12-21

**SemVer Rationale (`PATCH` per `AGENTS.md §2.7` Rule 1 & Rule 4):** `v2.2.16` tunes the existing default MoE cache sizing inside `fermat.openai_server` / `xfermat serve` (`512 → 896 MB` auto-expansion strictly for `<= 1,400 MB` pinned MoE models on `<= 6,000 MB` working-set Macs, keeping `prefill <= 512 MB` / `>= 40K <= 128 MB`, `Qwen4` at `512 MB`, and explicit `--moe-cache-mb` respected) — **with zero new mathematical/research primitives** (preserving **20 foundational publications: 17 peer-reviewed + 3 arXiv preprints**).

### Highlights (`8 GB` Apple M2, 100% Apache-2.0 Public Path, `all_under_2_40_gb: true`, `max_peak = 2.2890 GB`)
- **Auto-`896 MB` Low-Pinned MoE Cache (`src/fermat/openai_server.py`, `src/fermat/cli.py`, `benchmarks/v2216_public_moe_io_and_hit_rate_opt_results.json`):**
  - **Root cause:** Prior `512 MB` decode hit rate (decode-only, excluding prefill misses) was `0.359–0.381` (`173.8–183.0 MB/tok`). Expanding to `896 MB` under `v2.2.15`'s zero-copy `qmm` lifts decode hit rate **`+33.7%` (`0.359 → 0.480`, `0.506` in sweep)** while staying comfortably below `2.29 GB`.
  - **Interleaved `n=3` A/B (`Qwen3.5-RRD 4K`, `40` tok, bit-exact parity):** **`6.158 ± 3.306 → 6.910 ± 2.654 tok/s` (`+12.21%` median, `+16.1%` r1, `+41.7%` r3 under swap)**, SSD read **`183.00 → 148.53 MB/tok` (`-18.84%`)**, `2.269–2.275 GB` peak.
  - **Default `ServerConfig` Live HTTP (`<= 2.289 GB`):** `Qwen3.5-RRD` auto-sized to `896 MB` (`4K` `5.94 ± 1.54` cold / `7.19` r2, `6.21` T2, `<= 2.219 GB`; `16K` HIT `113.9 t/s`, `4.33 t/s` cold / `5.74` T2, **`2.162 / 1.984 GB`**); `Qwen4-35B` (`1,546.7 MB` pinned) preserved at `512 MB` (`6.02 / 6.41 tok/s`, `5,919` HC hits, `0` wasted, `2.289 GB`).
  - **Also fixed:** `None`-safe `_validate_serve_args` in `src/fermat/cli.py` and synced `OPEN_RUNTIME_CLI` in `scripts/export_public_github.py` (`--moe-cache-mb` default `None`).

### Honest Boundaries
- `1024 MB` hit `2.3933 GB` (too close to `2.40 GB` headroom) and `1152 MB` hit `2.5176 GB` (exceeds `2.50 GB` cap), so auto-expansion caps cleanly at `896 MB`. Span gap overhead was measured at `0.01%` (`925.9 KB` avg) and `30× GDN` already uses `mlx_lm`'s fused Metal kernel (`0.36 ms/layer`).

---

## `v2.2.15` — 2026-12-21

**SemVer Rationale (`PATCH` per `AGENTS.md §2.7` Rule 1 & Rule 4):** `v2.2.15` replaces dequant-scratch `2-bit` MoE matmuls in existing `fermat.moe_stream` with zero-copy worker-thread `uint32` views for MLX native `mx.quantized_matmul` (`gs=128` bit-exact, `gs=256→128` `max_abs_diff=7.6e-6`) plus `as_completed` non-HC streaming — **with zero new public APIs and zero new mathematical/research primitives** (preserving **20 foundational publications: 17 peer-reviewed + 3 arXiv preprints**).

### Highlights (`8 GB` Apple M2, 100% Apache-2.0 Public Path, `all_under_2_40_gb: true`, `max_peak = 2.2998 GB`)
- **Zero-Copy `mx.quantized_matmul` Fast Path (`src/fermat/moe_stream.py`, `benchmarks/v2215_public_moe_compute_overlap_opt_results.json`):**
  - **Isolated `64`-distinct `2-bit` kernel speedup:** `Qwen3.5` (`gs=128`, `0.0` `max_abs_diff`) **`51.68 → 19.32 ms` / `26.42 → 17.12 ms` (`2.68× / 1.54×` faster)**; `Qwen4` (`gs=256→128`, `7.6e-6`) **`29.10 → 11.23 ms` / `16.33 → 11.74 ms` (`2.59× / 1.39×` faster)**.
  - **`1.2K` low-swap (`30/30` exact tokens):** `512 MB` **`6.28 → 7.27 tok/s` (`+15.8%`)** / **`6.55 → 7.22 tok/s` (`+10.2%`)**, **`-33 to -46 MB` peak (`2.043–2.050 GB`)**; `896 MB` opt-in **`7.78–8.37 tok/s` (`2.244–2.249 GB`)**.
  - **Live HTTP `16K` (`Qwen3.5-RRD 512 MB`, `'846273'` HIT):** Cold **`2.1744 GB` (`-103 MB` vs `v2.2.14`)**, Turn-2 **`6.59 tok/s` (`+23.9%` vs `v2.2.14`'s `5.32`), `4,099.72 ms`, `1.9843 GB` (`-103 MB`)**. `896 MB` opt-in: `4K` **`6.40 tok/s` (`2.1999 GB`)**, `16K` **`2.0942 GB`**.
  - **`Qwen4-35B` HC preserved:** `prefetch_hits=11,702`, `prefetch_wasted=0`, `max_peak=2.2964 GB`, `0.4 MB` post-close GPU.

### Honest Boundaries
- At `4K` `512 MB` (`hit_rate=0.181`, host swap `9.16 → 11.92 GB`), interleaved `n=3` A/B median was flat (`6.275 ± 0.277 → 6.292 ± 0.431 tok/s`, `+0.27%`, exact parity) because **`186 MB/tok ÷ ~2.7 GB/s` NVMe ceiling** (`70.31 ms/tok` `os.pread`) dominates over GPU compute when hit rate is low.

---

## `v2.2.14` — 2026-12-21

**SemVer Rationale (`PATCH` per `AGENTS.md §2.7` Rule 1 & Rule 4):** `v2.2.14` fixes a real performance defect inside existing `fermat.openai_server` (`_disable_non_hc_blind_prefetch`): non-Hyper-Connection MoE models (`Qwen3.5-35B-A3B`) previously ran blind next-layer prefetch guessing that wasted `~95%` of prefetches and nearly doubled NVMe read traffic — **with zero new public APIs and zero new mathematical/research primitives** (preserving **20 foundational publications: 17 peer-reviewed + 3 arXiv preprints**).

### Highlights (`8 GB` Apple M2, 100% Apache-2.0 Public Path, `all_under_2_40_gb: true`, `max_peak = 2.3109 GB`)
- **Disabled Blind Non-HC Prefetch (`src/fermat/openai_server.py`, `benchmarks/v2214_public_qwen35_decode_profile_and_opt_results.json`):**
  - **Root cause:** `prefetch_ahead=True` was hardcoded across all MoE models. On non-HC `Qwen3.5-35B-A3B-rrd-2.125bit-moe`, blind hot-expert guessing wasted `4,319–4,339` prefetches vs `230–253` hits per 30-tok decode, inflating NVMe traffic from `189.51` to `361.28 MB/tok` and starving real demand reads.
  - **Fix:** `_disable_non_hc_blind_prefetch(handle.model)` disables `sw.prefetch_ahead` strictly when `not sw._hc_lookahead_active`, preserving Hyper-Connection `L→L+1` lookahead on `Qwen4-35B-A3B` (`prefetch_hits=3,548`, `prefetch_wasted=0`, `6.08 tok/s` client / `6.35` server @ `2.3109 GB`).
  - **Interleaved `n=3` A/B (`4K`, `30` tok, bit-exact greedy parity):** **`4.583 ± 0.088 → 6.128 ± 1.029 tok/s` (`+33.71%`!)**, SSD read **`361.28 → 189.51 MB/tok` (`-47.54%`!)**, `0` wasted prefetches, `2.2167 GB` peak.
  - **Live HTTP `4K` (`n=3` cold+T2, parity verified):** **`174.49 ± 2.23 tok/s`** prefill (`+41.7%` vs `123.42` forced-ON `t1`), **`6.12 ± 1.17 tok/s`** client decode (`+51.5%` vs `4.04` forced-ON `t1`; server `6.39`), T2 **`5.77 ± 0.34 tok/s`** (`4,930.63 ms`, `2.0167 GB`), `16K` Passkey HIT (T2 `5.32 tok/s`, `4,152 ms`, `2.2776 GB` max peak).
- **Per-Token Decode Profile (`1K`, `25` tok, `159.2 ms/tok` = `6.28 tok/s`):** Identified next optimization target — `StreamingSwitchGLU` Python+matmul+shared (`78.6 ms/tok`) now exceeds `finish_cold_loads` I/O wait (`66.6 ms/tok`), with non-MoE GDN+Attn+head at `11.9 ms/tok`.

### Honest Boundaries
- Host `vm.swapusage` rose `9,269 → 11,359 MB` during the sweep; keeping `nocache=True` and `workers=6` avoids OS page-cache thrashing and outperformed `w=8` in interleaved `n=3` A/B on both `Qwen3.5` and `Qwen4`.

---

## `v2.2.13` — 2026-12-21

**SemVer Rationale (`PATCH` per `AGENTS.md §2.7` Rule 1 & Rule 4):** `v2.2.13` fixes a deterministic EOS test flake in `tests/test_openai_server.py`, empirically calibrates the `8 GB` `moe_cache_mb` default (confirming `512 MB` optimal vs `896`/`1024`/`1152 MB`), and proves zero-pickle `48K` `--doc-cache` cold-process restart (`398.58×` faster!) on `Qwen3.5-35B-A3B-rrd-2.125bit-moe` (`benchmarks/v2213_public_qwen35_rrd_cache_tuning_and_48k_restart_results.json`) — **with zero runtime API changes and zero new mathematical/research primitives** (preserving **20 foundational publications: 17 peer-reviewed + 3 arXiv preprints**).

### Highlights (`8 GB` Apple M2, 100% Apache-2.0 Public Path, Zero Pickle)
- **`48K` (`48,093` tok) Zero-Pickle `--doc-cache` Cold-Process Restart (`ultra_1_85b`, `cap <= 128 MB`, `all_48k_restart_under_2_45_gb: true`):**
  - **Session 1 cold `48K` (`50%`, `'904217'`):** **HIT**, `89.02 tok/s` (`540,451.26 ms` / `9.01 min`), `2.69 tok/s`, `209.549 MB` KV, **`2.4097 GB` peak**, saved **`1` `.safetensors` (`210.42 MB`, `0` `.pkl`)**. Post-`close()` active GPU: **`0.4 MB`**.
  - **Session 2 full restart `48K`:** **`doc_cache_hit=True` (`cached=48,089`)**, **`1,355.93 ms` (`398.58×` faster!)**, `2.57 tok/s`, `209.549 MB` KV, **`1.9021 GB` peak**, `'904217'` **HIT**.
- **`8 GB` `moe_cache_mb` Sweet-Spot Calibration (`512`–`1408 MB`):**
  - **`512 MB` (kept default):** `164.57 ± 15.02 tok/s` prefill, **`3.925 ± 0.765` cold / `4.290 ± 0.300` T2 tok/s**, `5,252.8 ± 34.1 ms` T2 TTFT, **`2.2605 GB` peak** (`408.8 MB` implied scratch vs `420.0 MB` configured).
  - `896 MB` raised hit rate (`0.1563 → 0.2133`) and cut SSD read `-5.0%` at `2.3031 GB`, but slowed prefill (`151.0 tok/s`) and T2 TTFT (`5,913.9 ms`); `1024 MB` swap-regressed (`3.28 / 3.87 tok/s`); `1152 MB` hit `2.5175 GB` and was aborted (`1408 MB` skipped).
- **Deterministic Test Fix (`tests/test_openai_server.py`):** Seeded `mx.random.seed(42)` + sentinel `eos_token_id = 64` eliminates intermittent random-init EOS on token 1 (`5/5` consecutive passes).

---

## `v2.2.12` — 2026-12-21

**SemVer Rationale (`PATCH` per `AGENTS.md §2.7` Rule 1 & Rule 4):** `v2.2.12` adds reproducible live `35B` MoE end-to-end verification and `48K` `< 2.45 GB` benchmark proof (`benchmarks/v2212_public_qwen35_rrd_agent_and_48k_results.json`) for the `>= 40K` prefill cache cap tightened in `v2.2.11` and the coding-agent wire protocol fixed in `v2.2.10` — **with zero code changes, zero new public APIs, and zero new mathematical/research primitives** (preserving **20 foundational publications: 17 peer-reviewed + 3 arXiv preprints**).

### Highlights (`8 GB` Apple M2, 100% Apache-2.0 Public Path, `all_under_2_45_gb: true`, `max_peak = 2.4101 GB`)
- **Live `35B` MoE Multi-Turn Coding-Agent Tool Loops (`Qwen3.5-35B-A3B-rrd-2.125bit-moe`, `max_peak = 1.9629 GB`):**
  - **OpenAI `/v1/chat/completions` (`role: "developer"` + `tool_calls` → `role: "tool"`):** Turn-1 emitted `get_weather({"city": "Athens"})` (`finish_reason="tool_calls"`, `X-Fermat-*` headers, `4.24 tok/s`, **`1.9629 GB`**); Turn-2 replied `"The weather in Athens is currently sunny with a temperature of 21°C."` (`4.34 tok/s`, **`1.9302 GB`**).
  - **Anthropic `/v1/messages` (`tool_use` → `tool_result` SSE):** Turn-1 emitted `tool_use` (`get_weather({"city": "Berlin"})`, `stop_reason="tool_use"`, `4.83 tok/s`, **`1.9533 GB`**); Turn-2 streamed exact 6-event SSE order (`message_start → content_block_start → content_block_delta → content_block_stop → message_delta → message_stop`), returning `"The current weather in Berlin is 14°C and clear."` (**`1.9431 GB`**).
  - **`response_format: {"type": "json_object"}`:** returned exact `{"answer": 42}` (`4.43 tok/s`, **`1.9250 GB`**).
- **`Qwen3.5-RRD-2.125b` `48K` (`48,093` tok, `ultra_1_85b`, `cap <= 128 MB`, `209.55 MB` KV):**
  - **Cold `48K` (`50%`, `'904217'`):** **HIT**, **`95.27 tok/s`** (`504,975 ms`, `-7.3 s` vs `2.5-bit`), **`2.52 tok/s`** (`+6.8%` vs `2.5-bit`'s `2.36`), **`2.4101 GB`** (**`-67.2 MB`** vs `v2.2.10`'s `2.4773 GB`, **`39.9 MB` under `2.45 GB`**).
  - **Turn-2 `48K`:** **HIT (`cached=48,089`)**, **`4,711.98 ms` (`107.17×` faster!)**, **`2.93 tok/s`** (`+26.3%` vs `2.5-bit`'s `2.32`), **`2.0083 GB`**.

### Honest Boundaries
- Optional `64K` was skipped cleanly per the safety/latency gate (`cold_peak=2.4101 GB > 2.30 GB`, `prefill_s=504.8 s > 450 s`); projected `64K` prefill exceeds `11.5 min` and would likely require `cap <= 64 MB` on `8 GB` Macs.

---

## `v2.2.11` — 2026-12-21

**SemVer Rationale (`PATCH` per `AGENTS.md §2.7` Rule 1 & Rule 4):** `v2.2.11` tightens the `>= 40K` prefill cache cap (`kv_est_mb <= 512 MB`, `prefill_cache_cap_mb <= 128 MB`) in existing `fermat.openai_server` and adds reproducible head-to-head benchmarks for the pure Apache-2.0 `Qwen3.5-35B-A3B-rrd-2.125bit-moe` (`8.946 GiB` / `9.606 GB`) packing format already shipped in `fermat.moe_stream` — **with zero new public APIs and zero new mathematical/research primitives** (preserving **20 foundational publications: 17 peer-reviewed + 3 arXiv preprints**).

### Highlights (`8 GB` Apple M2, 100% Apache-2.0 Public Path, `all_under_2_45_gb: true`, `max_peak = 2.2654 GB`)
- **`Qwen3.5-35B-A3B-rrd-2.125bit-moe` (`8.946 GiB` / `9.606 GB`) vs `2.5-bit` (`9.884 GiB` / `10.613 GB`, `-1.007 GB` / `-9.5%`, `benchmarks/v2211_public_qwen35_rrd2125_vs_25b_results.json`):**
  - Packed purely via Apache-2.0 `fermat.moe_stream.convert_safetensors_moe_to_fermat_moe` (`hot32@3b + cold224@2b`, `gs=128`, `10,240` experts, zero `VQ4` / zero proprietary code).
  - **`4K` `512 MB` cache (`n=2`):** cold decode **`3.28 → 4.37 tok/s` (`+33.4%`)**, Turn-2 **`3.66 → 4.51 tok/s` (`+23.2%`)**, Turn-2 TTFT `5,598 → 5,243 ms`, **`561` resident experts (`+43`)**, **`-6.2%` SSD bytes read** (`2.237 GB` peak).
  - **`4K` `896 MB` warm-start (`n=2`):** cold decode **`3.66 → 4.45 tok/s` (`+21.4%`)**, Turn-2 **`3.71 → 4.60 tok/s` (`+24.2%`)**, Turn-2 TTFT **`5,455 → 5,080 ms`**, `122.80 tok/s` prefill, **`883` resident (`+69`)**, **`-6.7%` SSD bytes read** (`2.259 GB` peak).
  - **`16K` Passkey (`n=3` true-cold, `512 MB`):** **`3/3` HITS**, **`118.4 ± 7.22 tok/s`** prefill, **`3.48 ± 0.84 tok/s`** decode (Turn-2 **`4.56 tok/s`**, `4,144 ms`, `2.099 GB`), `128.13 MB` KV, **`2.1687 GB` max peak**.
  - **`32K` (`32,085` tok) zero-pickle `--doc-cache` restart:** cold **`105.88 tok/s` (`+20.3%` vs `2.5-bit`'s `88.01`)**, `2.55 tok/s`, `2.2427 GB` → **restart `1,292.14 ms` (`234.59×` faster!)**, **`2.94 tok/s`**, **`1.8076 GB`**, `195.59 MB` `.safetensors`, `0` `.pkl`, Passkey HIT.
- **Tightened `>= 40K` Prefill Cache Cap (`openai_server.py`):**
  - Uncaps `kv_est_mb` to `512 MB` and bounds `prefill_cache_cap_mb <= 128 MB` when `n_total >= 40960` (live `48K` verification queued in `v2.2.12`).

### Honest Boundaries
- `48K` live re-run was not repeated inside `v2.2.11` (unit-tested `cap_48k <= 128.0 MB` vs `265 MB` prior); scheduled next on the faster `R-RD 2.125-bit` archive alongside live `35B` MoE OpenAI/Anthropic agent tool loops.

---

## `v2.2.10` — 2026-12-21

**SemVer Rationale (`PATCH` per `AGENTS.md §2.7` Rule 1 & Rule 4):** `v2.2.10` fixes real coding-agent wire-protocol defects inside existing `fermat.openai_server` (`xfermat serve`) — Anthropic `tool_use`/`tool_result` preservation, OpenAI `tool_calls` JSON-string→dict normalization, `role: "developer"`, `response_format` JSON guidance, `n != 1` validation, `X-Fermat-*` / `anthropic-beta` CORS headers, and Anthropic SSE `message_delta` usage — and adds a live `Qwen3.5-35B 48K` boundary probe — **with zero new public APIs and zero new mathematical/research primitives** (preserving **20 foundational publications: 17 peer-reviewed + 3 arXiv preprints**).

### Highlights (`8 GB` Apple M2, 100% Apache-2.0 Public Path, `all_under_2_50_gb: true`)
- **Coding-Agent Multi-Turn Tool Loops Fixed (`benchmarks/v2210_public_agent_protocol_and_longctx_results.json`, `max_peak = 2.3954 GB`):**
  - **Anthropic `/v1/messages` (`_normalize_anthropic_messages_for_chat`):** Previously `_extract_text_content()` silently dropped `tool_use` and `tool_result` blocks! Now round-trips `tool_use` → `tool_calls` and `tool_result` → `role: "tool"` with `tool_call_id` + `is_error`, exact 6-event SSE ordering, and `input_tokens` / `cache_read_input_tokens` / `x_fermat` in `message_delta`. Live `Qwen3-4B`: `"The current temperature in Berlin is 14 C, and the weather is clear."` (`2.2901 GB`).
  - **OpenAI `/v1/chat/completions`:** Normalizes JSON-string `function.arguments` → dict for HF Qwen Jinja templates, maps `role: "developer"` → `"system"`, injects strict-JSON guidance for `response_format` (`json_object` → `"{\"answer\": 42}"`, `2.3165 GB`), rejects `n != 1` with HTTP `400`, exposes `anthropic-beta` in CORS `Allow-Headers`, and attaches `X-Fermat-*` telemetry headers on JSON responses. Live `Qwen3-4B`: `"The weather in Athens is 21°C and sunny."` (`prefix_hit: true`, `2.2291 GB`).
- **Live `Qwen3.5-35B 48K` (`48,093` tok) Boundary Probe (`ultra_1_85b`, `kv = 209.55 MB`):**
  - **Cold `48K` (`50%`, `'904217'`):** **HIT**, `93.90 tok/s`, `512.28 s` (`8.54 min`), `2.36 tok/s`, **`peak = 2.4773 GB`** (`< 2.50 GB`).
  - **Turn-2 `48K`:** **HIT**, **`prefix_hit: true`, `cached = 48,089`, `ttft = 5,197.52 ms` (`98.6×` faster!)**, `2.32 tok/s`, **`peak = 1.9721 GB`**.

### Honest Boundaries
- **`Qwen3.5 48K` Cold Peak (`2.4773 GB`):** `+27.3 MB` above `2.45 GB` (strictly `< 2.50 GB`, Turn-2 `1.9721 GB`) because `kv_est_mb` capped at `320 MB` left `265 MB` prefill cache; tightening `>= 40K` prefill cap queued for `v2.2.11`. `64K` was not run due to `8.54 min` cold prefill time at `48K`.

---

## `v2.2.9` — 2026-12-21

**SemVer Rationale (`PATCH` per `AGENTS.md §2.7` Rule 1 & Rule 4):** `v2.2.9` tightens the existing `_dynamic_decode_moe_cache_cap_mb` budget (`2280.0 → 2240.0 MB`) in `fermat.openai_server` so all three `Qwen4-35B 16K` depths fit strictly below `2.45 GB`, and proves live `32K` (`32,085` tok) zero-pickle hybrid `--doc-cache` restart on `Qwen3.5-35B` inside `1.81–2.24 GB` — **with zero new public APIs and zero new mathematical/research primitives** (preserving **20 foundational publications: 17 peer-reviewed + 3 arXiv preprints**).

### Highlights (`8 GB` Apple M2, 100% Apache-2.0 Public Path, Zero Pickle, `all_under_2_45_gb: true`, `max_peak = 2.4123 GB`)
- **`Qwen3.5-35B 32K` Zero-Pickle `--doc-cache` Cold-Restart (`258.23×` Faster, `benchmarks/v229_public_qwen35_32k_restart_and_qwen4_results.json`):**
  - Persisted cache: **`1` `.safetensors` file (`195.59 MB`), `0` `.pkl` files**; post-S1 `close()` active GPU **`12.02 MB`**.
  - **S1 cold `32K` (`32,085` tok, `50%` passkey `'739154'`):** **HIT**, `88.01 tok/s`, `ttft = 364,634.56 ms` (`6.08 min`), `2.11 tok/s`, **`kv = 194.50 MB`**, **`peak = 2.2445 GB`**.
  - **S1 Turn-2 `32K`:** **HIT**, `prefix_hit: true`, `cached = 32,081`, **`ttft = 4,940.65 ms`** (**`73.8×`** faster), `2.56 tok/s`, **`peak = 1.8515 GB`**.
  - **S2 RESTART `32K` T1:** **`doc_cache_hit: true`, `cached = 32,081`, `ttft = 1,412.07 ms` (`258.23×` faster!)**, `2.65 tok/s`, **`kv = 194.50 MB`**, **`peak = 1.8073 GB`**, **HIT**.
  - **Anthropic `/v1/messages` `32K` T1:** **HIT**, **`prefill_ms = 788.83 ms`** (in-memory SSM checkpoint hit, `cached = 32,081`), **`peak = 1.8152 GB`**.
- **`Qwen4-35B 16K 15%` Under `2.45 GB` (`2240 MB` Steady-State Budget):**
  - Cold `15%`: **HIT**, **`142.70 tok/s`**, `4.12 tok/s`, `455.30 MB` KV, **`peak = 2.4123 GB`** (`-40.2 MB` vs `v2.2.8`'s `2.4525 GB`).
  - Turn-2 `15%`: **HIT**, `prefix_hit: true`, **`2,632.16 ms`**, **`5.96 tok/s`**, **`peak = 2.2380 GB`** (`-50.4 MB` vs `v2.2.8`).
  - Combined `3/3` depths (`15%`/`50%`/`85%` with `v2.2.7`): **`2.4114 / 2.4123 / 2.4211 GB`** cold, **`2.2380 / 2.2662 / 2.2779 GB`** Turn-2 (`100% < 2.45 GB`).

### Honest Boundaries
- Single-trial (`n=1`) measurements per scenario in `v229_public_qwen35_32k_restart_and_qwen4_results.json`. On `Qwen3.5 32K`, Anthropic T1 hit the live in-memory SSM checkpoint (`doc_hit: false`, `prefix_hit: true`, `788.83 ms` prefill) because it ran immediately after S2's OpenAI restart request.

---

## `v2.2.8` — 2026-12-21

**SemVer Rationale (`PATCH` per `AGENTS.md §2.7` Rule 1 & Rule 4):** `v2.2.8` fixes `--doc-cache` restart lookup for hybrid `<think>`-boundary checkpoints, merges the trailing `<think>` stub into 2 sweeps, and fixes a `1.73 GB` GPU retention leak in `FermatOpenAIEngine.close()` inside existing `fermat.openai_server` — **with zero new public APIs and zero new mathematical/research primitives** (preserving **20 foundational publications: 17 peer-reviewed + 3 arXiv preprints**).

### Highlights (`8 GB` Apple M2, 100% Apache-2.0 Public Path, Zero Pickle, `all_under_2_50_gb: true`)
- **Zero-Pickle Hybrid `--doc-cache` Cold-Restart (`121.77×` Faster, `benchmarks/v228_public_hybrid_doc_cache_and_qwen4_results.json`):**
  - `_prepare_cache_for_prompt` now checks `prompt_ids[:cp_rel]` (`<think>` boundary) in `.safetensors` `--doc-cache` (`129.44 MB`, **`0` `.pkl` files**) and seeds `self._ssm_checkpoint` immediately from restored `ArraysCache` layers.
  - **`Qwen3.5-35B-A3B-2.5bit-moe 16K` (`10/40` KIVI, `max_peak = 2.1681 GB`):**
    - S1 cold `16K`: `127.95 tok/s`, `ttft = 125,723.4 ms`, `128.19 MB` KV, `2.1681 GB`, Passkey HIT.
    - **S2 RESTART `16K` T1:** **`doc_cache_hit: true`, `cached = 16,073`, `ttft = 1,032.44 ms` (`121.77×` faster!)**, **`4.00 tok/s`**, **`peak = 2.0111 GB`**, Passkey HIT.
    - S2 Turn-2 after restart: `prefix_hit: true`, `ttft = 4,556.81 ms`, `3.45 tok/s`, **`2.0359 GB`**, Passkey HIT.
    - **Anthropic `/v1/messages` `16K`:** T1 **`prefill_ms = 773.47 ms`** (`doc_hit: true`, `2.0405 GB`, `3.97 tok/s`, HIT), T2 `4,682.87 ms` (`2.0357 GB`, HIT).
    - **`enable_thinking=True` live check:** T2 hits exact `<think>\n` boundary (`cached = 24/26`, `prefix_hit: true`, `1.9372 GB`).
- **`FermatOpenAIEngine.close()` GPU Leak Fix (`1.73 GB → 12.1 MB`):**
  - Clears `_ssm_checkpoint`, `_prompt_cache`, `_cached_ids`, `model`, `tokenizer` + `gc.collect()` + `mx.clear_cache()` on shutdown so back-to-back server restarts never stack weights in Unified Memory.
- **`Qwen4-35B 16K 15%` Depth Completion (`3/3` Depths Combined with `v2.2.7`):**
  - Cold `15%`: `118.36 tok/s`, `4.18 tok/s`, `455.30 MB` KV, `2.4525 GB`, Passkey HIT | Turn-2: **`2,720.53 ms`**, **`6.03 tok/s`**, **`2.2884 GB`**, Passkey HIT.

### Honest Boundaries
- **`Qwen4-35B 16K 15%` Cold (`2.4525 GB`):** Exceeded `2.45 GB` by `+2.5 MB` (still `< 2.50 GB`, Turn-2 `2.2884 GB`); tightening `2280 → 2240 MB` decode budget in `v2.2.9`.
- **`Qwen3.5` Multi-Turn Suffix (`4.56–5.04 s`):** Dominated by SSD reads for `25` new tokens across 40 layers (`reader_nocache=True`), whereas `--doc-cache` restart only ran `4` tokens (`1.03 s`).

---

## `v2.2.7` — 2026-12-21

**SemVer Rationale (`PATCH` per `AGENTS.md §2.7` Rule 1 & Rule 4):** `v2.2.7` fixes `Qwen3.5` (and generic hybrid `ArraysCache` + thinking-template) `/v1/chat/completions` Turn-2 prefix misses and dynamically caps `Qwen4-35B 16K` native-KV MoE decode memory inside existing `fermat.openai_server` (`xfermat serve`) — **with zero new public APIs and zero new mathematical/research primitives** (preserving **20 foundational publications: 17 peer-reviewed + 3 arXiv preprints**).

### Highlights (`8 GB` Apple M2, 100% Apache-2.0 Public Path, `all_under_2_45_gb: true`, `max_peak_gpu_gb = 2.4211 GB`)
- **`Qwen3.5-35B 16K` Turn-2/Turn-3 Prefix Reuse Fix (`30.9×` Faster, `benchmarks/v227_public_qwen35_turn2_and_qwen4_16k_results.json`):**
  - Diagnosed Qwen3.5 Jinja dropping trailing `<think>\n\n</think>\n\n` across assistant turns while 30 `ArraysCache` linear layers cannot call `trim()`. Added `_find_thinking_checkpoint_rel`, lossless CPU-byte `_snapshot_non_trimmable_states` (`bf16` via `uint16` view = **`0.0 MB` GPU**, `61.41 MB` CPU), and recursive `_materialize_prompt_cache`.
  - **T1 (cold `16,077` tok):** **`152.14 tok/s`** prefill, `3.22 tok/s`, `128.19 MB` KV, `peak = 2.2022 GB`, Passkey HIT.
  - **T2:** **`prefix_hit: true`, `cached = 16,073`, `ttft = 4,938.87 ms`** (**`30.9×` faster** than `v2.2.6`'s `152,477 ms`!), `3.43 tok/s`, **`peak = 2.0834 GB`**, Passkey HIT.
  - **T3 (rolling checkpoint):** **`prefix_hit: true`, `cached = 16,098`, `ttft = 4,720.25 ms`**, `3.28 tok/s`, **`peak = 2.0820 GB`**, Passkey HIT.
  - **Unrelated prompt isolation (`"What is 2 + 2?"`):** `prefix_hit: false`, `cached = 0`, `reply = '4'`, `1.8920 GB`, `isolated_ok: true`.
- **`Qwen4-35B 16K` Native `CacheList` Dynamic MoE Decode Cap (`-238.0 MB` Turn-2, `2/2` HIT):**
  - Added `_dynamic_decode_moe_cache_cap_mb` on constrained UMA (`<= 6000 MB`), keeping `pinned + est_kv + cache <= 2,280 MB` and restoring `max_bytes` cleanly to `512 MB` in `finally:`.
  - **Cold (`n=2`, `50%`/`85%`):** `121.51 ± 20.4 tok/s` prefill, `4.72 ± 3.35 tok/s` decode, **`peak = 2.4114–2.4211 GB`** (`-66.1 MB` vs `v2.2.6`).
  - **Turn-2 (`n=2`):** **`2,527.69 ± 763.89 ms` TTFT**, **`5.93 ± 1.17 tok/s`** (`6.32` / `5.54 tok/s`), **`peak = 2.2662–2.2779 GB`** (**`-238.0 MB`** vs `v2.2.6`'s `2.5042 GB`!), **`2/2` Passkey hits**.

### Honest Boundaries
- **`Qwen3.5` Turn-2/Turn-3 TTFT (`4.72–4.94 s`):** Restores `61.4 MB` CPU SSM bytes and runs `29` suffix tokens across 40 streamed SSD MoE layers (`reader_nocache=True`); suffix optimization and persistent hybrid `--doc-cache` restart reload queued in `v2.2.8`.
- **`Qwen4 16K` Cold `85%` Decode (`3.60 tok/s` vs `5.83 tok/s` at `50%`):** Reflects swap/expert locality variance on `8 GB` M2 (`n=2`).

---

## `v2.2.6` — 2026-12-21

**SemVer Rationale (`PATCH` per `AGENTS.md §2.7` Rule 1 & Rule 4):** `v2.2.6` tightens existing `12K+`/`16K+` dense `layer_step` scheduling and eliminates batched `reserve_blocks()` (`+218 MB`) and partial-prefix `trim()` (`+37 MB`) memory spikes in `fermat.kv_quant` / `fermat.openai_server`, plus adds reproducible live `16K` Passkey HTTP proofs across dense `4B` and `35B` MoEs alongside a guarded `mlx-lm` FP16 `16K` baseline — **with zero new public APIs and zero new mathematical/research primitives** (preserving **20 foundational publications: 17 peer-reviewed + 3 arXiv preprints**).

### Highlights (`8 GB` Apple M2, 100% Apache-2.0 Public Path)
- **Live `16K` Dense `4B` Under `2.45 GB` vs `mlx-lm` FP16 (`benchmarks/v226_public_16k_under_245_results.json`):**
  - Materializes each resized KIVI layer inside `reserve_blocks()` (fixing `+218 MB` batched resize spike), materializes trimmed layers (`trim_n >= 256`), and sets upfront `eff_layer_step = 2` (`>= 12K`) / `1` (`>= 16K`) with `post_res_mem` re-check.
  - **`mlx-lm` Plain FP16 `16K` (`Qwen3-4B-4bit`, `chunk=128`, guarded subprocess):** Aborted by swap guard after **`28.8 s`** (**`+3,892.2 MB`** swap growth: `10,261.9 → 14,154.1 MB`); already **`288.0 MB` KV** and **`2.7234 GB` peak GPU** at just **`pos=2,048 / 16,038` (`1/8th` context)**.
  - **`xFermat v2.2.6 ultra_1_85b` (`36/36` KIVI layers, `16,076` tok):** **`3/3` (`100%`) Passkey hits** inside **`276.21 MB` KV** and **`2.4324–2.4446 GB` peak GPU** (`-61.4` to `-73.7 MB` vs `v2.2.5`, strictly `< 2.45 GB` across all 3 depths + Turn-2!), `62.31 ± 13.49 tok/s` prefill, **`18.70 ± 1.03 tok/s`** decode, Turn-2 **`802.81 ms`** (`2.4131 GB`).
- **Live `16K` `35B` MoE Passkey Recall via HTTP (`8 GB` M2):**
  - **`Qwen3.5-35B-A3B-2.5bit-moe` (`10/40` KIVI, `512 MB` cache):** **`3/3` true-cold (`cached=0`) `16K` Passkey hits** (`15%`, `50%`, `85%`), **`128.19 MB` KV**, **`103.03 ± 6.97 tok/s`** prefill, `2.62 ± 0.83 tok/s` decode, **`peak = 2.1722–2.2265 GB`** (`all_under_2_45_gb: true`).
  - **`Qwen4-35B-A3B-rrd-2.125bit-moe` (`0/40` KIVI native `CacheList`, `50%` depth):** Passkey **HIT**, **`113.20 tok/s`** prefill, `455.30 MB` KV, `2.4872 GB` cold / `2.5042 GB` Turn-2 (`6.44 tok/s`, `2,677.84 ms` TTFT).
- **`Qwen3-4B 8K balanced_3_16b` Spotcheck:** `2.3893 GB` cold / `2.4188 GB` Turn-2 (`1,203.25 ms`, `15.69 tok/s`, `< 2.45 GB`).

### Honest Boundaries
- **`Qwen4-35B 16K` Native `CacheList` Turn-2 (`2.5042 GB`):** Exceeded `2.50 GB` by `+4.2 MB` (uncompressed `455.3 MB` KV + `1,546.7 MB` pinned); auto-capping MoE cache on `16K+` native KV in `v2.2.7`.
- **`Qwen3.5-35B 16K` `/v1/chat/completions` Turn-2 Prefix Miss (`152,477 ms`):** Qwen3.5's Jinja template strips `<think>\n` across turns and hybrid `ArraysCache` cannot roll back arbitrarily — checkpointed prompt-boundary reuse queued for `v2.2.7`.
- On `Qwen3-4B 16K`, `50%` (`cached=2,383`) and `85%` (`cached=7,952`) reused shared leading paragraphs via partial-prefix `trim()`; `15%` (`cached=0`) and all 3 `Qwen3.5` depths (`cached=0`) were full cold prefills.

---

## `v2.2.5` — 2026-12-21

**SemVer Rationale (`PATCH` per `AGENTS.md §2.7` Rule 1 & Rule 4):** `v2.2.5` fixes the dense `8K` Turn-2 `layer_step` peak-memory bug in `fermat.kv_quant` (`offset >= 2048`), caps Metal cache retention (`128 MB`) + inter-request `mx.clear_cache()` for dense `>= 1.5 GB` models in `fermat.openai_server`, and adds reproducible live `16K` Passkey HTTP and `mlx-lm` FP16 head-to-head parity proofs — **with zero new public APIs and zero new mathematical/research primitives** (preserving **20 foundational publications: 17 peer-reviewed + 3 arXiv preprints**).

### Highlights (`8 GB` Apple M2, 100% Apache-2.0 Public Path)
- **Dense `8K` Turn-2 Spike Fix (`-125.6 MB`, `benchmarks/v225_public_qwen3_16k_and_parity_results.json`):**
  - Triggers `eff_layer_step = 4` whenever `total_len > 2048 or first_kivi.offset >= 2048` and tracks `eff_pos = base_kivi_offset + start` across `8K`/`16K`/`24K` tiers, plus `128 MB` cache cap and inter-request `mx.clear_cache()`.
  - **`Qwen3-4B-4bit 8K balanced_3_16b` (`n=2`, `all_trials_under_2_50_gb: true`):** Turn-2 drops **`2.5141 → 2.3885–2.4188 GB`** (`-125.6 MB`!), cold `2.4216–2.4233 GB`, prefill `105.88 tok/s`, decode `15.51 / 15.60 tok/s`, Turn-2 TTFT `1,209.7 ms`, KV `232.47 MB`.
  - **`Qwen3-4B-4bit 8K ultra_1_85b` (`n=2`, `all_trials_under_2_50_gb: true`):** cold **`2.3345–2.3352 GB`** (`21.24 tok/s`), Turn-2 **`2.3072–2.3257 GB`** (`20.06 tok/s`, `947.9 ms`), KV **`143.45 MB`**.
- **Head-to-Head vs `mlx-lm` Plain FP16 KV (`Qwen3-4B-4bit 8K`, Identical Tokens, `chunk=128`):**
  - `mlx-lm` FP16 baseline: **`1,152.0 MB` KV**, **`3.604–3.624 GB` peak GPU** (`3.304 GB` Turn-2), `108.76 tok/s` prefill, `18.98 tok/s` cold / `16.36 tok/s` Turn-2 decode, `445.7 ms` Turn-2 TTFT.
  - **`xFermat ultra_1_85b`:** **`8.03×` leaner KV** (`143.45` vs `1,152 MB`), **`-1.29 GB` (`-35.6%`) lower peak GPU**, and **`+11.9%` faster cold decode** (`21.24` vs `18.98 tok/s`; `+22.6%` Turn-2 `20.06` vs `16.36 tok/s`).
  - **`xFermat balanced_3_16b`:** **`4.95×` leaner KV** (`232.47` vs `1,152 MB`), **`-1.20 GB` (`-33.1%`) lower peak GPU**.
- **Live `16K` (`16,076` tok) Passkey Recall via HTTP (`Qwen3-4B-4bit ultra_1_85b`):**
  - **`3/3` (`100%`) exact recall** across `15%`, `50%`, `85%` depths inside **`276.21 MB` KV** (`~8.34×` leaner vs `~2,304 MB` FP16), Turn-2 **`1,089.76 ms`** (`peak=2.4303 GB`).
- **`Qwen3.5-35B` Cold-vs-Warm Variance Cleared:**
  - Confirmed `v2.2.4`'s `2.38 tok/s` dip was host swap pressure: warm-start (`716.78 MB`) delivered **`3.54` vs `3.19 tok/s` (`+11.0%`)**, `hit_rate` `0.2347` vs `0.2021` (`+3.26%`), and **`-456` sync loads** (`2.2934 GB`).

### Honest Boundaries
- **`Qwen3-4B 16K` Cold `50%`/`85%` Peak (`2.5060–2.5061 GB`):** Exceeded `2.50 GB` by `+6.1 MB` under heavy swap (`8.6 → 12.6 GB`); tightening `eff_pos >= 12288` layer-step/chunk in `v2.2.6`.
- **Turn-2 TTFT Tradeoff vs FP16:** `xFermat` Turn-2 `8K` TTFT (`948 ms` ultra / `1,210 ms` balanced) trails uncompressed `mlx-lm` FP16 (`446 ms`) due to KIVI quantize/dequantize overhead in exchange for `4.95×–8.03×` leaner KV and `1.20–1.29 GB` lower peak RAM.

---

## `v2.2.4` — 2026-12-21

**SemVer Rationale (`PATCH` per `AGENTS.md §2.7` Rule 1 & Rule 4):** `v2.2.4` replaces the hardcoded `32.0 MB` MoE prefill cache cap with `_dynamic_prefill_cache_cap_mb` and adds a single-line `_memory_budget_summary` boot/health string inside existing `fermat.openai_server` (`xfermat serve`), plus verifies live `Qwen3-4B-4bit` `8K` serving (`ultra_1_85b` vs `balanced_3_16b`) — **with zero new public APIs and zero new mathematical/research primitives** (preserving **20 foundational publications: 17 peer-reviewed + 3 arXiv preprints**).

### Highlights (`8 GB` Apple M2, 100% Apache-2.0 Public Path, All MoE Trials `<= 2.3191 GB`)
- **Dynamic MoE Prefill Cache Cap (`benchmarks/v224_public_warm_and_8k_results.json`):**
  - Replaces hardcoded `32.0 MB` with `2320.0 - pinned_mb - kv_est_mb - act_est_mb` (clamped `[32.0, min(moe_cache_mb, 512.0)]`).
  - **`Qwen3.5-35B-A3B-2.5bit-moe` (`896 MB` cache, `454.4 MB` prefill cap):** Warm-vs-cold eviction gap cut **`-61%`** (`+777 → +301`, `evictions 2,155 → 2,001`), **`+337` hits** (`+1.71%` hit rate), **`-405` sync loads**, peak **`2.2934 GB`**.
  - **`Qwen4-35B-A3B-rrd-2.125bit-moe` (`512 MB` cache, `222.7 MB` `4K` / `95.8 MB` `8K` cap):** `8K` cold prefill **`95.91 tok/s`** (`+9.9%` vs `v2.2.3`), `8K` Turn-2 decode **`6.52 tok/s`** client (`6.47` server, **`+18.8%`** vs `5.49`), peak **`2.3162 GB`** (`4K` Turn-2 `6.24 tok/s`, peak `2.3191 GB` cold / `2.2247 GB` Turn-2).
- **Dense `Qwen3-4B-4bit` `8K` Live HTTP Proof (`chunk=128` auto-cap, `36` KIVI layers):**
  - **`ultra_1_85b` (`n=2`):** **`143.45 MB`** KIVI KV (`-89 MB` vs `balanced_3_16b`), cold **`16.10 tok/s`** (`70.42 tok/s` prefill, **`2.3345–2.3352 GB`**), Turn-2 **`1,675.58 ms`** (`12.78 tok/s`, **`2.3768–2.4263 GB`** — strictly `< 2.50 GB` across all trials).
  - **`balanced_3_16b` (`n=2`):** `232.47 MB` KIVI KV, cold **`14.32 tok/s`** (`72.47 tok/s` prefill, `2.4216–2.4233 GB`), Turn-2 **`1,317.10 ms`** (`14.33 tok/s`, `2.4488 GB` / **`2.5141 GB`**).
- **Startup Memory Budget Summary (`_memory_budget_summary`):**
  - Logs and prints a single-line budget summary (`params`, `effective_chunk`, `working_set`, `moe_cache`, `kv_preset`) on boot and exposes it on `metadata()` / `GET /health`.

### Honest Boundaries
- **`Qwen3-4B` `8K` `balanced_3_16b` Turn-2 Trial 2 (`2.5141 GB`):** Exceeded `2.50 GB` by `+14.1 MB` under elevated swap (`9.8 → 11.2 GB`). Recommend `--kv-preset ultra_1_85b` for strict `< 2.50 GB` `8K+` dense `4B` serving until `v2.2.5` fixes Turn-2 peak retention.
- **`Qwen3.5` Warm Cold-Pass Decode Variance:** `session2_warm` cold 4K decode dipped to `2.38 tok/s` (`3.26` cold session, `3.65` Turn-2 warm vs `3.89` Turn-2 cold) under host swap pressure; under investigation in `v2.2.5`.

---

## `v2.2.3` — 2026-12-21

**SemVer Rationale (`PATCH` per `AGENTS.md §2.7` Rule 1 & Rule 4):** `v2.2.3` hardens existing `fermat.openai_server` (`xfermat serve`) memory safety defaults for `8 GB` Macs (`dense 4B+ chunk=128` auto-cap, `MoE macro_chunk_size=4096`) and fixes split-token XML leakage in streaming `tool_use` SSE via `_ToolStreamFilter` — **with zero new mathematical/research primitives** (preserving **20 foundational publications: 17 peer-reviewed + 3 arXiv preprints**).

### Highlights (`8 GB` Apple M2, 100% Apache-2.0 Public Path, Hardened Configs `<= 2.3334 GB < 2.50 GB`)
- **Dense `4B+` `prefill_chunk_size=128` Auto-Cap (`benchmarks/v223_public_serve_hardening_results.json`):**
  - **`mlx-community/Qwen3-4B-4bit` (`36` KIVI `balanced_3_16b` layers, auto-capped `512 → 128`):** **`-285 MB`** peak GPU vs `v2.2.0`'s `2.5988 GiB` swap spike → **`2.3138 GB`** peak (`4K` prefill **`150.87 tok/s`**, Turn-2 reuse **`686.58 ms`** = `39.7×`, **`20.97 tok/s`** decode, `119.83 MB` KIVI KV).
- **`8 GB` MoE `macro_chunk_size=4096` Default (`Qwen4-35B-A3B-rrd-2.125bit-moe` `8K`):**
  - Cuts `8K` peak GPU by **`-123.2 MB`** (`2.4143 → 2.2910 GB`) while improving prefill (`76.47 → 87.23 tok/s`) and decode (`5.23 → 5.49 tok/s`) due to lower host swap pressure.
- **Leak-Free Streaming `tool_use` (`_ToolStreamFilter`):**
  - Fixes raw `<tool_call>` / `<function=...>` XML leaking into OpenAI `/v1/chat/completions` SSE `delta.content` across split token boundaries (verified 1-char-per-token on both OpenAI & Anthropic SSE, preserving prose `<`).
- **`Qwen3.5-35B` Restart Warm-Start Proof (`896 MB` cache):**
  - Fresh restart auto-loaded **`716.8 MB`** hot experts (`+7.8%` prefill `85.06 → 91.68 tok/s`, `+3.3%` decode `3.32 → 3.43 tok/s`, `-4.8%` Turn-2 TTFT `906.9 → 863.3 ms`, `-224` sync loads, `2.2917 GB` peak).

### Honest Boundaries
- **`Qwen3.5` Warm-Start Prefill Evictions:** `prefill_cache_cap_mb=32.0` evicted ~700 warm entries before the 4K prefill pass (`evictions 1,378 → 2,155` despite `-224` sync loads and faster TTFT/decode); addressed next in `v2.2.4`.

---

## `v2.2.2` — 2026-12-21

**SemVer Rationale (`PATCH` per `AGENTS.md §2.7` Rule 1 & Rule 4):** `v2.2.2` removes shape-cache GPU pipeline stalls in `fermat.structured`, cuts wasted non-HC MoE prefetches by `-85%`, adds TinyLFU-lite admission + persistent hot-expert warm-start in `fermat.moe_stream`, adds `xfermat --version`/`-V` + `serve` pre-flight validation in `fermat.cli`, and ships the rewritten plain-English Apache-2.0 `README.md` + `docs/PUBLIC_MODEL_ARCHIVE_GUIDE.md` — **with zero new mathematical/research primitives** (preserving **20 foundational publications: 17 peer-reviewed + 3 arXiv preprints**).

### Highlights (`8 GB` Apple M2, 100% Apache-2.0 Public Path, `max_peak_gpu_gb = 2.4142 GB < 2.50 GB`)
- **Shape-Cache GPU Stall Fix & Public MoE Decode Speedups (`benchmarks/v222_public_moe_opt_results.json`):**
  - Removed `5,493–7,697` `mx.eval` stalls per `4K` prefill (`+24.2%` back-to-back `Qwen4` `2K` prefill `45.8 → 56.8 tok/s`; evictions `-50%` on `Qwen4` and `-56%` on `Qwen3.5`).
  - **`Qwen3.5-35B-A3B-2.5bit-moe` (`10` KIVI layers, `512 MB` cold):** decode **`2.57 → 3.45 tok/s` (`+34.5%`)**, `4K` Turn-2 TTFT **`1,553 → 911 ms` (`-41.3%`)** at **`1.91–1.97 GB`** peak GPU (`78.48 MB` KV); with `896 MB` auto-warm-start: **`109.06 tok/s`** `4K` prefill, **`834 ms`** Turn-2 TTFT, **`3.57 tok/s`** Turn-2 decode at **`2.29–2.35 GB`** peak GPU.
  - **`Qwen4-35B-A3B-rrd-2.125bit-moe` (`512 MB`):** `8K` decode **`4.41 → 5.63 tok/s` (`+27.7%`)**, `8K` Turn-2 TTFT **`4,098 → 3,520 ms`** (`2.4142 GB` peak), `4K` decode **`5.69 ± 0.86 tok/s`** (`6.05 ± 0.24` Turn-2 @ `3,468 ms` TTFT, `2.199 GB` peak).
  - Live Anthropic `/v1/messages` `tool_use` JSON + SSE verified on both `Qwen4` and `Qwen3.5`.
- **Developer Experience & Clean-Room Readiness:**
  - Added `xfermat --version` / `-V` and `_validate_serve_args` pre-flight validation (exit `2` with actionable diagnostics before model load).
  - Rewrote public `README.md` around strictly Apache-2.0 reproducible numbers + honest caveats and exported `docs/PUBLIC_MODEL_ARCHIVE_GUIDE.md`.

### Honest Boundaries
- **`Qwen3.5` `8 GB` Ceiling (`3.45–3.57 tok/s`):** Oracle top-12 coverage is `0.413` on the larger `10.6 GB` uniform `2.5-bit` archive (raw NVMe contiguous `pread` ceiling `906.4 MB/s`). Higher throughput needs either a smaller `R-RD` archive or `16 GB+` RAM.
- **`Qwen4` `CacheList` Reporting & `8K` Peak:** `mlx_lm.models.qwen4_exp.layers.Attention` requires native `(keys, values)` for sparse attention (`compressed_layers: 0` reported honestly), and `8K` `macro_chunk_size=8192` peaks at `2.4142 GB` (`< 2.50 GB`).

---

## `v2.2.1` — 2026-12-21

**SemVer Rationale (`PATCH` per `AGENTS.md §2.7` Rule 1 & Rule 4):** `v2.2.1` wires existing public `prefill_moe_layer_major` into existing `xfermat serve` (`fermat.openai_server`), resolves `.fermat-moe` bundle sidecars automatically, extends `prefill_moe_layer_major` to hybrid linear+full-attention MoEs (`Qwen3.5`), and adds native Qwen XML `tool_use` + `</think>` reasoning separation so real 35B MoE tool-calling runs cleanly on the 100% Apache-2.0 open path — **with zero new public APIs and zero new mathematical/research primitives** (preserving **20 foundational publications: 17 peer-reviewed + 3 arXiv preprints**).

### Highlights (`8 GB` Apple M2, 100% Apache-2.0 Public Path, `max_peak_gpu_gb = 2.4133 GB < 2.50 GB`)
- **Live Public `xfermat serve` 35B MoE Streaming (`benchmarks/v221_public_moe_serve_results.json`):**
  - **`Qwen4-35B-A3B-rrd-2.125bit-moe` (`512 MB` cache, sidecar auto-resolved via `xfermat serve <bundle_dir>`):**
    - **`4K` Layer-Major Prefill (`n=3`, ~4,083 tok, `/v1/chat/completions` SSE):** **`145.64 ± 14.12 tok/s`** (`28.17 ± 3.01 s` TTFT) vs `21.15 tok/s` (`194.06 s`) chunked-512 baseline (**`6.89×` speedup**), **`5.52 ± 1.07 tok/s`** decode (`2.200 GB` peak GPU).
    - **`4K` Turn-2 Rolling Prefix Reuse (`n=3`, `4,106` cached tok):** **`3.59 ± 0.17 s`** TTFT (**`7.85×` vs cold 4K**, **`54×`** vs chunked-512), **`6.09 ± 0.26 tok/s`** decode (`2.218 GB` peak GPU).
    - **`8K` Layer-Major (`n=2`, 8,047 tok):** **`123.24 tok/s`** prefill (`66.27 s` TTFT, `4.41 tok/s` decode, **`2.4133 GB` peak GPU**), Turn-2 reuse **`4.10 s`** (`5.31 tok/s`).
    - **Native Qwen XML Anthropic `/v1/messages` `tool_use`:** Verified live HTTP `200` JSON + SSE (`input_json_delta`, `stop_reason: "tool_use"`).
  - **`Qwen3.5-35B-A3B-2.5bit-moe` (`10` KIVI `balanced_3_16b` layers, hybrid linear+full-attention prefill):**
    - **`4K` Layer-Major (`n=2`, 4,080 tok):** **`95.35 tok/s`** prefill (`45.71 s` TTFT), **`79.31 MB` KIVI KV**, **`1.9863 GB` peak GPU**, Turn-2 reuse **`1.55 s`**, live Anthropic `tool_use` HTTP `200`.

### Honest Boundaries
- **`Qwen3.5-35B-A3B-2.5bit-moe` Decode Throughput:** Public decode runs at **`2.57 tok/s`** (vs `5.52–6.09 tok/s` on `Qwen4-35B-A3B-rrd-2.125bit-moe`) because its archive is larger (`10.6 GB` vs `9.1 GB`) and lacks `hot_experts_by_layer` prewarm metadata.
- **`Qwen4` Sparse `CacheList` Reporting:** `compressed_layers` honestly reports `0` on `Qwen4` native `CacheList` (main + sparse indexer KV caches), whereas `Qwen3.5` reports `10` KIVI `balanced_3_16b` layers.

---

## `v2.2.0` — 2026-12-16

**SemVer Rationale (`MINOR` per `AGENTS.md §2.7`):** `v2.2.0` adds major new user-facing runtime capabilities while preserving `100%` backward compatibility with `v2.0`–`v2.1` APIs and **20 foundational publications (`17` peer-reviewed + `3` arXiv preprints)**:
1. **Apache-2.0 OpenAI & Anthropic Local Server (`fermat.openai_server`, `xfermat serve`):** Pure-stdlib `ThreadingHTTPServer` + dedicated MLX GPU worker thread exposing `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (streaming SSE + `stream_options.include_usage` + JSON + `<tool_call>` parsing), `POST /v1/completions`, and `POST /v1/messages` (Anthropic compatibility), with `attach_fermat_kv` KIVI compression, rolling exact-prefix + `FermatKIVICache.trim()` reuse, optional `--doc-cache`, and `--api-key`. Plugs into Google Antigravity local mode, Codex CLI, Cursor, Open WebUI, or Claude Code in 10 seconds (`http://127.0.0.1:8421/v1`).
2. **Zero-Materialization Metal KIVI Sparse Gather (`_get_kivi_gather_kv_kernel`, `FermatKIVICache.gather_dequant`, `supports_sparse_gather` in `fermat.kv_quant`) + Cross-Thread KIVI Stream Fix:** Dequantizes ONLY selected token indices (`M_sel` positions) directly across sink, quantized blocks, and FP16 residual tail without full-context FP16 materialization, unlocking `32K` `100%` Passkey recall on `8 GB` Macs; also evaluates module-level KIVI dummy/info MLX arrays (`_get_kivi_dummy_*`, `_get_kivi_arange_i16`, `_get_kivi_{v,p}_info`) on creation so multi-threaded `xfermat serve` workloads never leak unevaluated lazy graph arrays across worker threads.

### Highlights (`8 GB` Apple M2 & `A100 80 GB`, Verified `< 2.50 GB` Peak Metal GPU)
- **Live End-to-End `xfermat serve` Benchmarks (`benchmarks/v220_rigorous_results.json`, 3 Trials `median ± IQR`, `serve_max_peak_gpu_gb = 1.1254 GB`):**
  - **`mlx-community/Qwen2.5-1.5B-Instruct-4bit` (`4,156` cold / `4,195` Turn-2 tokens, `balanced_3_16b`, `28/28` compressed layers, `1.1254 GB` peak GPU):** Turn-1 cold prefill `21,165.96 ± 2,962.87 ms` (`19.10 ± 7.78 tok/s`, `23.185 MB` KV) → Turn-2 OpenAI SSE rolling prefix hit (`4,176` cached tokens) **`438.08 ± 194.30 ms` (`48.32× ± 11.54×` prefill speedup)**, `463.81 ms` SSE first delta, `16.68 ± 4.12 tok/s` (`23.841 MB` KV); Anthropic `/v1/messages` cross-protocol prefix hit (`4,181` cached) **`425.02 ± 64.70 ms`** (`24.58 ± 11.94 tok/s`).
  - **`mlx-community/Qwen2.5-0.5B-Instruct-4bit` (`2,098` cold / `2,127` Turn-2 tokens, `balanced_3_16b`, `24/24` layers, `0.4389 GB` peak GPU):** Turn-1 `2,632.51 ± 1,636.64 ms` (`53.30 ± 49.60 tok/s`, `5.607 MB` KV) → Turn-2 OpenAI SSE hit (`2,098` cached) **`151.23 ± 73.55 ms` (`17.41× ± 2.28×` prefill speedup)**, `161.10 ms` first delta, `58.61 ± 32.87 tok/s` (`5.268 MB` KV); `/v1/messages` hit **`132.77 ± 54.85 ms`** (`56.89 ± 60.69 tok/s`).
- **Zero-Materialization `32K` & `16K` `Qwen4-35B-A3B` Streaming on `8 GB` M2 (`benchmarks/v22_m12_results.json`, `max_peak_gb = 2.2438 GB`):**
  - **`32K` (`32,768` tok) `100%` Verbatim Passkey Recall Inside `< 2.25 GB` GPU:** Both `ultra` (`142.44 MB` total KV = `122.4` KIVI + `20.04` indexer; Turn-2 TTFT `5,520.06 ms` = **`91.65×`** reuse; `5.488` step med / `8.136` step peak / `3.404 tok/s` Turn-2 e2e; **`2.2438 GB`** peak GPU) and `balanced` (`201.19 MB` KV = `181.15` KIVI + `20.04` indexer; Turn-2 TTFT `10,885.72 ms` = **`66.12×`** reuse; `5.54` step med / `7.398` peak / `3.362 tok/s` Turn-2 e2e; **`2.2415 GB`** peak GPU) pass Turn-1 and Turn-2 Passkey recall (`4/4`).
  - **`16K` A/B Zero-Materialization vs Full-Matrix Baseline:** Cuts Turn-2 prefill **`2.57×`** (`6,391.92 ms` = **`50.73×`** reuse vs `16,398.41 ms`), lifts Turn-2 decode **`1.89×`** (**`7.084`** vs `3.744 tok/s`; `7.072` step med / `8.781` peak vs `4.729`), and cuts KV+indexer RAM by **`-71.19 MB`** (`100.78 MB` vs `171.97 MB`) at **`2.170 GB`** peak GPU (`turn1_token_exact_match = True`).
- **`v2.2` Adaptive Top-K MoE & Prefix Reuse (`benchmarks/v22_m8_results.json`–`v22_m11_results.json`, `max_peak_gb = 2.278 GB`):**
  - Adaptive Top-K + Turbo pipelined decode reaches **`9.13 ± 0.01 tok/s`** sustained (`512 MB` cache, `1.955 GB` peak, `74.48 MB/tok` SSD), peaks at **`11.86 tok/s`** (`640 MB` cache), cuts SSD traffic down to **`63.87 MB/tok`** (`768 MB` cache, `8.025 tok/s`, `2.221 GB`), speeds `4K` prefill up to **`128.78 tok/s`** (`m11`), and holds `4K` `3/3`, `8K` `3/3`, and `16K` Turn-1+2 `100%` Passkey recall (`m11`).
- **Colab `A100` `v2.2` Multi-Model Quantization Frontier (`benchmarks/colab/v22_r3_leap_colab.json`, `benchmarks/colab/v22_r4_frontier_colab.json`):**
  - **`Qwen3-30B-A3B` Uniform `2.0-bit` `VQ4-LDLQ` (`2.125` eff. bpw, `7.17 GiB` archive):** **`17.0125` WT2 PPL** (`KL 0.236051`) with **`3/3` `8K` & `3/3` `32K` Passkey recall** (`v22_r4` Stage B2).
  - **`Qwen4-35B-A3B` `R-RD hot80@GPTQ-4b + adapted VQ4` (`2.625` bpw):** **`14.2261` WT2 PPL** (`KL 0.283087`) with **`3/3` exact & adaptive `32K` Passkey** (`v22_r3` Stage 2).

### Honest Boundaries
- **`32K` Prefill Transient Window & Loaded-8GB SSD Floor (`v22_m12_results.json`):** M12 eliminates `100%` of full-KV FP16 materialization during `M=1..4` sparse decode (constant `~4.2 MB` `2,052`-token gather at `4K`–`32K`), while layer-major prefill still transiently materializes one layer's FP16 K+V (`~67 MB` at `32K`) per `S=256` chunk before `release_transient()`. At `32,768` tokens under `~11+ GB` host swap, end-to-end `Qwen4-35B` decode settles at **`3.362–3.404 tok/s`** (`~5.5` step median) bounded by NVMe cold-expert bandwidth.
- **`Qwen3-4B-4bit` Loaded `8 GB` `chunk=512` Swap Boundary (`v220_rigorous_results.json`):** Static `2.1 GiB` weights plus `prefill_chunk_size=512` (`balanced_3_16b`, `1,314` tokens) peaked at **`2.5988 GiB`** GPU on an active `8 GB` host (`~11 GB` swap), causing Turn-1 swap variance (`6,343 / 46,494 / 67,802 ms`), before Turn-2 prefix hits recovered to `322.58 ± 87.52 ms` (`27.70 tok/s`). Pass `--prefill-chunk-size 128` for `4B` dense models on memory-contended `8 GB` Macs.
- **Ultra-Low `1.58-Bit` Ternary vs `VQ5-LDLQ` Null Boundary (`v22_r4_frontier_colab.json`):** At identical `1.7266` effective bpw on 40-layer `Qwen4-35B-A3B`, uniform `1.58-bit` ternary (`26.3104` WT2 PPL, `KL 1.2058`) trails `VQ5-LDLQ` (`19.9622` PPL, `KL 0.8685`) by **`6.35` WT2 PPL**.

---

## `v2.1.0` — 2026-12-12

**SemVer Rationale (`MINOR`):** `v2.1.0` adds major new capabilities on top of the `v2.0` `.fermat-moe` runtime without breaking public APIs or archive compatibility: Router-Weighted Rate-Distortion (`R-RD MoE`) asymmetric `2.125-bit` packing/streaming (`reorder_archive_by_coactivation` + Fiedler spectral placement), Layer-Major MoE prefill (`prefill_moe_layer_major`), Hyper-Connection `L→L+1` lookahead prefetch + zero-copy Worker-Metal DMA (`read_planned_span_metal`), `StreamingNGramTable` SSD N-gram streaming for `Qwen4-35B-A3B`, plus `Studio-S169` (`What do you want to build today?` Chat/Build top-bar switcher, monotonic block/token/ETA prefill progress, agent `write_file`, and hybrid `CacheList`/`ArraysCache` exact-append prefix reuse).

### Highlights (`8 GB` Apple M2 & `A100 80 GB`, Verified `< 2.50 GB` Peak Metal GPU)
- **End-to-End `Qwen4-35B-A3B` (`40L`, `256` Experts/Layer, `R-RD 2.125-bit` `9.10 GB` Archive) Streaming on `8 GB` M2 (`benchmarks/v21_m4_10tps_results.json`):**
  - **Default Pipelined Decode (`512 MB` hot cache, Hyper-Connection `L→L+1` Lookahead):** **`6.8 ± 0.05 tok/s`** (`min 6.8, max 6.9`, `2.286 ± 0.003 GB` peak GPU, **`51.66%`** L1 hit rate, **`55.23%`** cold lookahead hit, `-65.9%` cold sync loads `6,108 ± 140` vs `17,928 ± 1,184` unpipelined `6.5 ± 0.55 tok/s`).
  - **Sustained `480`-Token Decode:** **`6.7 tok/s`** (`2.295 GB` peak GPU, **`58.86%`** L1 hit rate, `55.58%` lookahead cold hit).
  - **`3,576`-Token Math PDF (`Layer-Major Prefill` + `R-RD` Pipelined):** **`153.4 tok/s` prefill** (`23.31 s` TTFT) + **`6.3 tok/s` decode** inside **`2.356 GB` peak GPU**.
- **Layer-Major MoE Prefill & Shared `gate`/`up` Hadamard Seed (`benchmarks/v21_m3_layer_major_results.json`, `max_peak_gpu_gb = 2.45 GB`):**
  - On `3,576`-token `Qwen4-35B-A3B` `2.5b`, `prefill_moe_layer_major` (`macro=4096`, `attn=512`, temporary `32 MB` prefill cap) cuts TTFT **`2.23×`** (`24.72 ± 0.15 s` vs `55.11 s`; **`144.7 ± 0.9`** vs `64.9 tok/s`) and trims SSD reads **`-59.27%`** (`18.72 ± 0.22` vs `45.96 GiB`) at `2.375 GB` peak GPU.
- **Colab `A100` `40`-Layer `Qwen4-35B-A3B` Validation (`benchmarks/colab/v21_qwen4_spec_colab.json`):**
  - **`R-RD MoE hot32@3b + cold224@2b` (`2.125 bpw`, `9.10 GB` vs `10.59 GB` `2.5b`):** **`16.8302` WT2 PPL** (`KL 0.5017`) — beats uniform `2.5b` (`17.3947` PPL, `KL 0.5987`) using `15%` fewer weight bits; `hot32@4b + cold224@2b` (`2.25 bpw`) reaches **`15.7788` WT2 PPL** (`KL 0.3973`) vs `13.5850` `4-bit` baseline.
  - **Hybrid `QSA` + `CacheList` Passkey Recall:** **`3/3` (`100%`)** at `8K` (`267.8 MB` KV) and **`3/3` (`100%`)** at `32K` (`867.8 MB` KV).
  - **Fiedler Spectral NVMe Placement:** `-4.10%` contiguous span fragmentation (`7.79 -> 7.47` spans/step).
- **`xFermat Studio-S169` Upgrades (`CPU-ONLY` `51 passed` + `JS_SYNTAX_OK`):**
  - Monotonic `0% → 100%` prefill telemetry across MoE macro blocks (`prefill_block`/`prefill_total_blocks`, `prefill_processed_tokens`, `prefill_tps`, `prefill_eta_s`) and dense `prompt_progress_callback`; hybrid `CacheList`/`ArraysCache` exact-append KV prefix reuse; and top-bar **Chat / Build** switcher with `What do you want to build today?` (`DE`/`EN`) + `write_file` tool.

### Honest Boundaries
- **Opt-In External `0.8B` Speculative Verification (`8 GB` M2 vs `A100`):** External `Qwen3.5-0.8B-4bit` drafting passes **`32/32` lossless greedy match** on M2 (`2.4425 GB`) and hits `α=0.6231` (`K=2`) / `0.5319` (`K=4`) on A100, yet lowers `8 GB` SSD-streamed decode to **`3.7 tok/s`** (`2.486 GB`, `3.54%` hit rate, `42,490` cold sync loads, `38.89 GiB` read) due to multi-token cold-expert fan-out; remains opt-in (`FERMAT_ENABLE_MOE_SPEC=1`).
- **Fixed Top-4 Pruning Boundary:** Fixed `top-4` routing degrades 40-layer WT2 PPL to `20.4372` (vs `13.5850`), while calibrated `thr=0.06` retains `7.846/8` active experts.

---

## `v2.0.0` — 2026-12-09

**SemVer Rationale (`MAJOR`):** `v2.0.0` introduces xFermat's NVMe-to-Metal MoE streaming runtime (`.fermat-moe` v1 packed expert format with `pread`/`F_NOCACHE` zero page-cache bloat, hot-expert Metal residency pinning + LRU expert cache, PLE `Conv1d` state normalization, `generate_moe_streaming`, `convert_safetensors_moe_to_fermat_moe`, and the `xfermat moe-bench` CLI).

### Highlights
- **End-to-End MoE NVMe → Metal Streaming on `8 GB` Apple M2 (`< 2.50 GiB` Budget):**
  - Real 16-layer **`OLMoE-1B-7B-0125-Instruct`** (`1,024` experts) packed into `2.5b` (`2.12 GB`) and `3.0b` (`2.52 GB`) `.fermat-moe` bundles (`pack_workers=4` deterministic packing in `206.07 s`).
  - **Teacher-Forced 2-Layer Parity (`max_tokens=1`):** `2.5b` logit cosine **`0.96047`** (`top1=1`, `top5=4/5`) and `3.0b` logit cosine **`0.97801`** (`top1=1`, `top5=5/5`) at **`0.5514 GiB`** peak Metal GPU memory.
  - **16-Layer End-to-End `OLMoE-1B-7B` Decode (`640 MB` hot cache, `prefetch_ahead=False`):** **`7.877 ± 1.309 tok/s`** (`1,405.9 ms` TTFT, **`0.9300 GiB`** peak GPU, `44.7%` cache hit rate, `255.91 MB` pinned, `639.77 MB` resident, `4.875 MB` TurboQuant KV) — `+69.4%` faster than synchronous lookahead prefetch (`4.651 tok/s`) and `+29.8%` faster than evicting `64 MB` cache (`6.068 tok/s`).
  - **`Qwen4-35B` PLE `Conv1d` + TurboQuant KV:** `4/4` `(8192, 1, 4)` PLE tensors normalized cleanly; `4096`-token KV **`5.22×`** smaller (`3.257 MB` vs `17.0 MB`, `64.64 tok/s`, `0.324 GiB`), `512`-token KV **`6.55×`** smaller (`0.458 MB` vs `3.0 MB`, `111.91 tok/s`).
  - **Colab A100 `40L` `Qwen3.5-35B-A3B` Verification (`benchmarks/colab/v20_35b_moe_colab.json`):** `32K` KV **`162.02 MB`** vs `706.41 MB` FP16 (**`4.36×`** via `ultra_1_85b`, **`3/3`** Passkey across `4K`/`16K`/`32K`); `16K` `DocumentKVStore` reopen **`125.12 ms`**; 40-layer WikiText-2 (`8,176` tok) **`10.1783`** (`3.0b`) and **`11.0102`** (`2.5b`, KL `0.1186`) vs `9.6298` (`4b`) and `12.2865` (`rtn_2bit`); `537,600` real router trace events cut decode NVMe I/O **`-52.83%`** on `8 GB` and **`-96.07%`** on `16 GB`.
  - **New Public API & CLI (`Option-A` Open Runtime):** `fermat.moe_stream` (`StreamingMoEHandle`, `FermatMoEWriter`, `FermatMoEReader`, `HotExpertLRUCache`, `ExpertPrefetcher`, `StreamingSwitchGLU`, `estimate_moe_streaming_budget`, `convert_safetensors_moe_to_fermat_moe`, `convert_and_attach_moe_streaming`, `generate_moe_streaming`, `normalize_ple_conv1d_weight`) and `xfermat moe-bench`.

### Honest Boundaries
- **Lookahead Prefetch Overhead:** Uncalibrated single-step pre-attention prefetch (`prefetch_ahead=True`) hits `13.3–14.2%` on micro traces and slows real M2 `OLMoE-7B` decode (`4.651` vs `7.877 tok/s` with `prefetch_ahead=False`); `prefetch_ahead=False` is the M2 default until learned cross-layer routers land.
- **Local `35B` Weights:** Full `~18 GB` `Qwen3.5-35B-A3B` checkpoints have been end-to-end verified on Colab A100 (`v20_35b_moe_colab.json`) while real M2 SSD streaming was verified locally end-to-end on `OLMoE-1B-7B` (`1,024` experts, `0.9469 GiB` max peak GPU).

---

## `v1.10.0` — 2026-12-08

> **SemVer Rationale (`MINOR` per `AGENTS.md §2.7` Rule 2 & Rule 4):** Introduces genuinely new public multi-level prefix tree APIs and CLI subcommands ([`fermat.mlx_plugin`](src/fermat/mlx_plugin.py), [`fermat.kv_quant`](src/fermat/kv_quant.py), [`fermat.doc_cache`](src/fermat/doc_cache.py), [`fermat.cli`](src/fermat/cli.py)) — **`RadixPrefixKVTree`**, **`RadixPrefixNode`**, **`ContinuousBatchEngine.submit_radix(...)`** (arbitrary depth $n \ge 2$ `TenantPolicy -> Corpus -> SubDoc`, flush-aligned LCP dynamic node splitting, leaf-first byte-budgeted LRU + `DocumentKVStore` reload), **`split_kivi_cache_segment(...)`**, **`make_radix_path_key(...)`**, **`fermat radix-bench`** CLI, hybrid **`LFM2.5` `16K`/`32K` depth-3 radix serving**, and rotated **`BatchRotatingKVCache` ring-buffer `_move_cache_slot` fix** (`20/20` `PYTHONHASHSEED` parity) — verified end-to-end on uncontended Apple `M2` (`8 GB`, `<= 2.0989 GiB < 2.50 GiB` peak GPU, [`benchmarks/v110_m1_radix_32k_results.json`](benchmarks/v110_m1_radix_32k_results.json), [`benchmarks/v110_m2_hybrid_cli_results.json`](benchmarks/v110_m2_hybrid_cli_results.json)), while preserving **20 foundational bibliography papers** (`17` peer-reviewed + `3` arXiv preprints).

### Generalized Depth $\ge 3$ `RadixPrefixKVTree` & `32K` Async Multi-Doc Serving (`v1.10-M1`, [`benchmarks/v110_m1_radix_32k_results.json`](benchmarks/v110_m1_radix_32k_results.json))
- **Arbitrary-Depth Prefix Tree & Flush Splits (`src/fermat/kv_quant.py`, `src/fermat/doc_cache.py`, `src/fermat/mlx_plugin.py`):** Added `split_kivi_cache_segment`, `make_radix_path_key`, `RadixPrefixNode`, `RadixPrefixKVTree`, and `ContinuousBatchEngine.submit_radix(...)` with dynamic Longest-Common-Prefix node splitting, bottom-up leaf-first byte-budgeted LRU eviction (`max_cached_bytes_mb`), and pure-MLX non-Metal fallback.
- **Verified `8 GB M2` Results (`<= 1.9781 GiB < 2.50 GiB` peak GPU):**
  - **`Qwen2.5-1.5B` `32K` (`2K Tenant + 14K Corpus + 16K SubDoc`, `1.2837 GiB` peak):** LRU hit **`4.130 ± 0.064 s` (`45.72×` vs `188.822 s` cold)**, evicted `DocumentKVStore` reload **`4.045 s` (`46.68×`)**, **`184.54 MB` vs `3,587.06 MB` FP16 (`19.44×` KV savings)**, **`4/4` exact**, `doc_isolation_verified=True`.
  - **Dynamic LCP `4K` Split & Pure-MLX Parity (`Qwen2.5-1.5B`, `1.2055 GiB` peak):** LCP split **`7.176 s` (`1.90×` vs `13.650 s` cold, `cos = 0.995722`, `top1 = True`)**; Metal depth-3 **`0.642 ± 0.011 s` (`3.12×` vs `2.005 ± 0.191 s` pure-MLX, `cos = 0.997677`)**.

### Hybrid `LFM2.5` `32K` Radix, `3B` Isolation Resolution, SWA Fix & `fermat radix-bench` (`v1.10-M2`, [`benchmarks/v110_m2_hybrid_cli_results.json`](benchmarks/v110_m2_hybrid_cli_results.json))
- **`fermat radix-bench` CLI, Hybrid `ArraysCache` Split & `_move_cache_slot` Fix (`src/fermat/cli.py`, `src/fermat/mlx_plugin.py`):** Added `fermat radix-bench` (`--prefix-lens`, `--num-leaves`, `--max-cached-nodes`, `--max-cached-bytes-mb`, `--async`, `--threads`, `--json`, zero-download synthetic GQA default); extended `_split_child_node` & resident `store_key` persistence to hybrid `ArraysCache`; fixed rotated `BatchRotatingKVCache` full ring-buffer copies in `_move_cache_slot` (`20/20` `PYTHONHASHSEED` churn parity); and resolved `stage2_3b_radix_16k`'s `max_tokens=10` lead-in clip (`max_tokens=20` confirms `4/4` divergence & `semantic_entity_isolation=True`).
- **Verified Uncontended `8 GB M2` Benchmarks (`<= 2.0989 GiB < 2.50 GiB` peak GPU):**
  - **`LFM2.5-1.2B` `32K` (`2K + 14K + 16K`, `chunk=256`, `1.3886 GiB` peak):** LRU hit **`1.706 ± 0.011 s` (`49.21×` vs `83.957 s` cold)**, evicted disk reload **`1.678 s` (`50.03×`)**, **`37.52 ± 0.24 tok/s`**, **`81.42 MB` vs `1,537.31 MB` FP16 (`18.88×` KV)**, `4/4` cold & reload parity (`cos_1lvl_vs_3lvl = 0.995112`, `exact = True`; honest boundary: `semantic_entity_isolation = False` within 16 un-templated tokens, `top1_match_fp16_vs_3lvl = False` @ `cos = 0.978025`). `16K` (`1.242 GiB`): LRU **`1.161 ± 0.006 s` (`28.4×`)**, disk **`1.208 s` (`27.3×`)**, **`55.14 ± 0.31 tok/s`**, **`18.2×` KV**, `4/4` doc isolation & `semantic_entity_isolation = True`.
  - **`Qwen2.5-3B` `16K` (`2K + 6K + 8K`, `max_tokens=20`, `2.0989 GiB` peak):** **`4/4` doc isolation (`doc_isolation_verified = True`, `semantic_entity_isolation = True`)**, LRU hit **`5.202 ± 0.279 s` (`21.58×` vs `112.265 s` cold)**, disk reload **`5.094 s` (`22.04×`)**, **`123.48 MB` vs `2,307.94 MB` FP16 (`18.69×` KV)**, **`4/4` exact**, `4K FP16` parity `cos = 0.989122` (`top1 = True`).
  - **Live Async CLI (`fermat radix-bench --prefix-lens 1024,3072,4096 --async --threads 4 --batch-size 4 --max-cached-nodes 8 --json`, `n=3`):** `LFM2.5-1.2B` **`23,662.32 ± 358.14 ms`** (`11.79 tok/s`, **`17.83×` KV**, **`0.9937 GiB`** peak); `Qwen2.5-1.5B` **`36,518.12 ± 302.56 ms`** (`7.64 tok/s`, **`18.62×` KV**, **`1.0879 GiB`** peak).

---

## `v1.9.0` — 2026-12-08

> **SemVer Rationale (`MINOR` per `AGENTS.md §2.7` Rule 2 & Rule 4):** Introduces genuinely new public async two-level serving APIs ([`fermat.mlx_plugin`](src/fermat/mlx_plugin.py), [`fermat.cli`](src/fermat/cli.py)) — **`ContinuousBatchEngine.submit_chained(...)`** with `(sys_key, doc_key)` dual-key request coalescing, strict **`max_cached_bytes_mb`** split hybrid-aware byte-budgeted Doc LRU pre-eviction across `MultiDocChainedScheduler` and `ContinuousBatchEngine`, hybrid **`LFM2.5` two-level async serving**, and **`fermat chain-bench --async --threads --max-cached-bytes-mb`** CLI flags — verified end-to-end on uncontended Apple `M2` (`8 GB`, `<= 2.0192 GiB < 2.50 GiB` peak GPU, [`benchmarks/v19_m1_async_chained_results.json`](benchmarks/v19_m1_async_chained_results.json), [`benchmarks/v19_m2_hybrid_16k_results.json`](benchmarks/v19_m2_hybrid_16k_results.json)), while preserving **20 foundational bibliography papers** (`17` peer-reviewed + `3` arXiv preprints).

### Async Two-Level `ContinuousBatchEngine.submit_chained` & Byte-Budgeted `16K` Doc LRU (`v1.9-M1`, [`benchmarks/v19_m1_async_chained_results.json`](benchmarks/v19_m1_async_chained_results.json))
- **Dual-Key Coalescing & Memory-Budgeted Pool (`src/fermat/mlx_plugin.py`):** Added `ContinuousBatchEngine.submit_chained(system_prefix_tokens, doc_delta_tokens, suffix_tokens, *, sys_key=None, doc_key=None, ...)` coalescing matching `(sys_key, doc_key)` requests onto one batched `ChainedPrefixKVCache` scheduler while pinning `1× SystemPolicy`, `_normalize_store_key` for arbitrary human-readable or 64-hex `DocumentKVStore` keys, and byte-budgeted `max_cached_bytes_mb` LRU eviction + `mx.clear_cache()` cleanup.
- **Verified `8 GB M2` Multi-Thread Results (`< 1.97 GiB` peak GPU):**
  - **`Qwen2.5-1.5B` `16K` (`2K Sys + 14K Doc`, `max_cached_bytes_mb=120.0`, 4 threads):** Hot LRU hit serves in **`2.162 ± 0.091 s` (`34.24×` vs `74.033 s` cold)**, evicted `14K` `DocumentKVStore` disk reload serves in **`2.352 s` (`31.48×`)**, **`95.17 MB`** vs `1,795.06 MB` FP16 (**`18.86×`** KV savings), **`1.1738 GiB`** peak GPU, **`4/4`** exact parity on both cold & disk reload (`cos = 0.999636`, `top1_match = True`). At `8K` (`1.0886 GiB`): **`2.236 ± 0.140 s`** (**`11.86×`** vs cold, `11.06×` KV, `15` coalesced admissions, `2/4` exact vs `B=1` honest boundary at `cos = 0.997065`).
  - **`Qwen2.5-3B` `8K` (`1.9058 GiB`) & `12K` (`2K Sys + 10K Doc`, `1.9620 GiB`):** `8K` LRU hit **`3.537 ± 0.071 s` (`20.69×` vs `73.163 s` cold, `17.85×` KV)**; `12K` LRU hit **`4.409 ± 0.028 s` (`20.62×` vs `90.927 s` cold, `93.56 MB` vs `1,731.94 MB` = `18.51×` KV, `4/4` exact, `cos = 0.998489`)**.

### Hybrid `LFM2.5` + `Qwen2.5-3B 16K` Async Chained Serving & `fermat chain-bench --async` (`v1.9-M2`, [`benchmarks/v19_m2_hybrid_16k_results.json`](benchmarks/v19_m2_hybrid_16k_results.json))
- **Split Hybrid Pre-Eviction & Async CLI (`src/fermat/mlx_plugin.py`, `src/fermat/cli.py`):** Added split proportional-attention vs fixed-recurrent byte tracking (`_doc_fermat_bytes`, `_doc_other_bytes`, `_estimate_new_doc_bytes`, `_pre_evict_before_admit`) freeing stale `14K` caches cleanly before allocating incoming docs, plus `fermat chain-bench --async --threads --max-cached-bytes-mb`.
- **Verified `8 GB M2` `16K` Dense & Hybrid Results (`<= 2.0192 GiB` peak GPU `< 2.50 GiB`):**
  - **`Qwen2.5-3B` `16K` (`2K Sys + 14K Doc`, `chunk_size=128`, `max_cached_bytes_mb=145.0`):** Fits strictly at **`2.0192 GiB` peak GPU**: LRU hit **`4.382 ± 0.215 s` (`25.03×` vs `109.671 s` cold)**, evicted `DocumentKVStore` reload **`3.964 s` (`27.67×`)**, **`122.07 MB`** vs `2,307.94 MB` FP16 (**`18.91×`** KV savings), **`4/4`** exact parity on cold & store reload (`cos = 0.992439`, `top1_match = True`).
  - **`LFM2.5-1.2B` Hybrid (`8K`/`16K`, `<= 1.0374 GiB`):** `8K` hits **`0.739 ± 0.007 s` (`17.79×` vs `13.15 s` cold, `64.96 ± 0.58 tok/s`, disk `0.884 s` = `14.88×`, `17.18×` KV)**; `16K` hits **`1.169 ± 0.022 s` (`41.10×` vs `48.045 s` cold, `41.07 tok/s`, disk `1.124 s` = `42.74×`, `18.31×` KV, `cos = 0.998922`, `top1_match = True`, `4/4` store-reload match; honest boundary: `3/4` vs `B=1` & `exact_match_1lvl_vs_2lvl_prompt0 = False`)**.
  - **Live Async CLI (`chain-bench --async --threads 4 --batch-size 4 --sys-len 512 --doc-len 1024 --max-cached-bytes-mb 12.0`):** `18` requests / `135` tokens in `9.75 s` (`13.85 agg tok/s`), `0` compactions, **`18.78×`** KV (`7.789 MB`), **`0.9825 GiB`** peak GPU.

---

## `v1.8.0` — 2026-12-08

> **SemVer Rationale (`MINOR` per `AGENTS.md §2.7` Rule 2 & Rule 4):** Introduces genuinely new public multi-document serving capabilities and APIs ([`fermat.kv_quant`](src/fermat/kv_quant.py), [`fermat.mlx_plugin`](src/fermat/mlx_plugin.py), [`fermat.doc_cache`](src/fermat/doc_cache.py), [`fermat.cli`](src/fermat/cli.py)) — **`FermatKIVICache.flush_residual()`** + `partial_tail: bool` Metal kernels, two-level **`ChainedPrefixKVCache`**, **`make_chained_prefix_cache`**, **`prefill_prefix_segment`**, adaptive trailing-span/single-row-backfill **`SharedPrefixSlotScheduler`** (`adaptive_slots=True`), **`MultiDocChainedScheduler`** LRU manager (`SystemPolicy + DocA/DocB/DocC`), and the **`fermat chain-bench`** CLI command — verified end-to-end on uncontended Apple `M2` (`8 GB`, `< 2.06 GiB` peak GPU, [`benchmarks/v18_m1_slot_pool_results.json`](benchmarks/v18_m1_slot_pool_results.json), [`benchmarks/v18_m2_chained_serving_results.json`](benchmarks/v18_m2_chained_serving_results.json)), while preserving **20 foundational bibliography papers** (`17` peer-reviewed + `3` arXiv preprints).

### Flush-Aligned Prefix Seams, `ChainedPrefixKVCache` & Fixed-Slot Pool (`v1.8-M1`, [`benchmarks/v18_m1_slot_pool_results.json`](benchmarks/v18_m1_slot_pool_results.json))
- **Seam Quantization Alignment (`src/fermat/kv_quant.py`, `src/fermat/doc_cache.py`):** Added `tail_block_len`, `_pop_partial_tail_block`, `QuantizedKVCache.flush_residual()` / `FermatKIVICache.flush_residual()`, and specialized `partial_tail: bool` Metal Stage-1 decode & Flash/SIMD prefill kernels (`output_lse=True`). On `LFM2.5-1.2B-Instruct-4bit` (`4096`), `flush_residual=True` cuts prefix snapshot KV `10.384 -> 9.834 MB` and lifts 16-token greedy parity vs `B=1` shared baseline from **`1/4` to `4/4`** (`0.999778` min cos; `4/4` unshared prefill top-1, `2/4` vs `0/4` unshared 16-tok).
- **Two-Level Radix Chaining (`src/fermat/mlx_plugin.py`):** Added `ChainedPrefixKVCache`, `make_chained_prefix_cache`, and `prefill_prefix_segment`. On `Qwen2.5-1.5B-Instruct-4bit` (`L_sys=2048` + `L_doc=6144 = 8192`, `max_peak_gpu_gib=1.1582`), sharing `1× SystemPolicy` (`11.308 MB`) across `DocA` (`33.597 MB`) and `DocB` (`33.597 MB`) serves `B=8` concurrent requests across both documents in **`78.501 MB`** vs `92.39 MB` flat single-level (`1.177×`) and **`1,792.0 MB` unshared FP16 (`22.83×`)**, onboarding a new doc **`1.19×` faster** (`23.408s` vs `27.826s`, `cos = 0.99841`, `top1_match = True`).
- **Fixed-Slot Pool & Honest `v1.8-M1` `3B` Boundary:** On `Qwen2.5-1.5B` `8K` (`12` req churn, `n=3`), `in_place_slots=True` eliminated all `9` dense batch compactions (`10.786 ± 5.934s` vs `18.991 ± 8.064s` = **`1.761×` wall**, `0.9412 GiB`, `12/12` exact); however, fixed `B_phys=4` slot scatter regressed on `Qwen2.5-3B` `8K` (**`0.854×`** wall `13.883s` vs `11.863s`, diagnosed & fixed in `v1.8-M2`).

### Adaptive Active-Span Slot Pool, `MultiDocChainedScheduler` & `fermat chain-bench` (`v1.8-M2`, [`benchmarks/v18_m2_chained_serving_results.json`](benchmarks/v18_m2_chained_serving_results.json))
- **Adaptive Trailing-Trim & Single-Row Backfill (`adaptive_slots=True`):** Fixed CoW buffer aliasing in `_sync_dormant_slots` (`_invalidate_kivi_caches()` before row mutations), resolved dead `res_len <= block_step` checks, added `copy_slot`/`trim_batch`, and deferred active-span compaction (`trailing_trims` + single-row highest-to-lowest backfill `slot_swaps`). Verified round-robin (`n=3`, `12` churn reqs):
  - **`Qwen2.5-1.5B` `8K` (`0.9412 GiB` peak):** `adaptive_slot_pool` **`7.473 ± 4.087s`** (`48.96 tok/s`, `hits=8, trims=3, swaps=1, compacts=0`, `12/12`) = **`1.153×` wall / `1.203×` decode** vs `copy_compact` (`8.620s`, `compacts=9`) and **`1.077×` wall / `1.134×` decode** vs fixed `in_place_slots`.
  - **`Qwen2.5-3B` `8K` (`1.7709 GiB` peak):** `adaptive_slot_pool` **`11.777 ± 0.741s`** (`27.49 tok/s`, `compacts=0`, `12/12`) — **`1.000×` wall** vs `copy_compact` (`11.782s`, `compacts=9`) and **`1.055×` wall / `1.106×` decode** vs fixed `in_place_slots` (`12.419s`), **completely eliminating `v1.8-M1`'s `0.854×` regression** and all 9 dense compactions.
  - **`LFM2.5-1.2B` Hybrid (`8K`/`16K`, `< 0.79 GiB`):** `16K` **`4.802 ± 0.441s`** (`compacts=0`, **`1.070×`** vs fixed `in_place_slots`, `1.003×` vs `copy_compact`, `10/12` vs `B=1` from 1-ULP `bfloat16` logit ties matching `copy_compact`); `8K` `4.230 ± 0.381s` (`1.011×` vs fixed `in_place_slots`, `0.978×` vs `copy_compact`).
- **Multi-Document LRU Pool & CLI (`MultiDocChainedScheduler`, `fermat chain-bench`):** Pins `1× SystemPolicy` in unified RAM and switches cached `DocA/DocB/DocC` deltas (`max_cached_docs=2`) or reloads evicted deltas from `DocumentKVStore`:
  - **`Qwen2.5-1.5B` (`2K Sys + 6K DocA/B/C`, `1.1604 GiB` peak):** Hot LRU switch **`2.560 ± 0.212s` (`10.38×` speedup vs `26.576s` cold, `n=6`)**, disk store reload **`2.962s` (`8.97×`)**, **`80.908 MB` vs `1,792.0 MB` FP16 (`22.15×` KV savings)**, `cos = 0.994038`, `top1_match = True`, `compaction_copies = 0`.
  - **`Qwen2.5-3B` (`2K Sys + 6K DocA/B/C`, `2.0504 GiB` peak `< 2.50 GiB`):** Hot LRU switch **`5.665 ± 0.368s` (`9.18×` speedup vs `52.026s` cold, `n=6`)**, **`104.016 MB` vs `2,304.0 MB` FP16 (`22.15×` KV savings)**, `cos = 0.995617`, `top1_match = True`, `compaction_copies = 0`.

---

## `v1.7.0` — 2026-12-08

> **SemVer Rationale (`MINOR` per `AGENTS.md §2.7` Rule 2 & Rule 4):** Introduces genuinely new public runtime APIs and concurrent shared-prefix serving primitives ([`fermat.kv_quant`](src/fermat/kv_quant.py), [`fermat.mlx_plugin`](src/fermat/mlx_plugin.py), [`fermat.doc_cache`](src/fermat/doc_cache.py), [`fermat.cli`](src/fermat/cli.py)) — **`SharedPrefixKVCache`**, **`merge_flash_lse`**, **`make_shared_prefix_cache`**, **`DocumentKVStore.load_shared_prefix_cache`**, **`SharedPrefixSlotScheduler`**, **`ScheduledClientResult`**, **`ContinuousBatchEngine`**, and the **`fermat shared-bench`** CLI command — with full uncontended Apple `M2` (`8 GB`) verification across dense and hybrid architectures (`benchmarks/v17_shared_prefix_results.json`, `benchmarks/v17_m2_continuous_batch_results.json`, `benchmarks/v17_m3_release_results.json`), while preserving **zero** new foundational bibliography papers (stays at **20 papers**: `17` peer-reviewed + `3` arXiv preprints).

### Shared-Prefix KIVI Decode & `merge_flash_lse` (`v1.7-M1`, [`benchmarks/v17_shared_prefix_results.json`](benchmarks/v17_shared_prefix_results.json))
- **Multi-Client `1×` Prefix KV Sharing (`src/fermat/kv_quant.py`, `src/fermat/doc_cache.py`, `src/fermat/mlx_plugin.py`):** Added `SharedPrefixKVCache`, exact Log-Sum-Exp combination (`merge_flash_lse`), `make_shared_prefix_cache`, and `DocumentKVStore.load_shared_prefix_cache` so `B > 1` concurrent requests evaluate attention across a single frozen `B=1` quantized prefix snapshot (`1×` RAM) plus tiny per-client private suffix tails.
- **Kernel & Live `4K` Multi-Client `8 GB M2` Results (`< 1.04 GiB` Peak GPU):**
  - **Dense `D=128` LSE Merge (`L=8192`):** At `B=8`, delivers **`35.91×`** total KV savings vs unshared FP16 (`50.10` vs `1,799.0 MB`, `7.02×` vs unshared KIVI `351.77 MB`), **`6,263.25 agg tok/s/layer`** (`1.277 ± 0.111 ms`), cosine **`0.999996`** vs FP32, at `0.0111 GiB`; at `L=4096 B=8`, **`30.86×`** (`29.26` vs `903.0 MB`, `8,984.14 agg tok/s/layer`).
  - **`Qwen2.5-1.5B-Instruct-4bit` (`4096`, `n=3`):** `B=8` reaches **`120.91 ± 0.82 tok/s`** steady (`2.42×` vs single-client stock `49.85 tok/s`) in **`26.597 MB`** KV (`1.0292 GiB` peak); `B=4` reaches **`104.34 ± 0.70 tok/s`** (`2.78×` vs stock `B=4` `37.51 tok/s`) in **`25.198 MB`** KV (**`18.89×`** vs `476.0 MB`, `0.9698 GiB`, `3/4` exact 16-tok parity, `0.995369` prefill cos, `10.74 ms` reopen).
  - **`LFM2.5-1.2B-Instruct-4bit` (`4096`, hybrid, `n=3`, Honest Boundary):** `B=4` reaches **`70.78 ± 8.89 tok/s`** (`+28.9%` vs stock `B=4` `54.91`, `11.308` vs `204.312 MB` = **`18.07×`** KV, `0.8545 GiB`, `4.87 ms` reopen), while scoring **`-18.6%`** behind unshared KIVI `B=4` (`86.99 tok/s`) and `0/4` exact 16-tok greedy parity vs unshared BF16 (`min_prefill_logit_cos = 0.987586`) from discrete BF16 margin tie-flips.

### Fused Metal LSE & Ragged Continuous Slot Scheduler (`v1.7-M2`, [`benchmarks/v17_m2_continuous_batch_results.json`](benchmarks/v17_m2_continuous_batch_results.json))
- **Fused LSE Kernel & Heterogeneous Suffix Admission:** Added fused Metal LSE prefix+suffix merge + left-padded ragged `SharedPrefixSlotScheduler` (`ScheduledClientResult`, `position_ids` + causal prefix/suffix masks, dynamic slot compaction & pure-MLX non-Metal fallback).
- **`L=4096` Continuous `B=4+1` Scheduler Results (`n=3`, `< 1.79 GiB` Peak GPU):**
  - **Fused Kernel Speedups (`stage0`, `B=4`):** **`1.666×`** vs `v1.7-M1` unfused on `Qwen2.5-1.5B` `28L` (`10.530` vs `17.545 ms`, `0.1795 GiB`), **`1.257×`** on `Qwen2.5-3B` `36L` (`15.187` vs `19.087 ms`, `0.2172 GiB`), **`1.215×`** on `LFM2.5-6L` (`3.075` vs `3.737 ms`), cosine **`1.0`**.
  - **`Qwen2.5-1.5B-4bit`:** **`19.05×`** wall makespan speedup (`1.929 ± 0.060s` vs `36.757 ± 3.801s` serialized stock FP16), **`103.51 ± 5.27 vs 60.94 tok/s` (`1.70×`)**, **`16.96×`** KV savings (`28.063` vs `476.0 MB`), **`0.9552 GiB`** peak, **`5/5`** exact token match vs single-client (`0.999996` cos).
  - **`Qwen2.5-3B-4bit`:** **`33.04×`** wall makespan (`3.821 ± 0.987s` vs `126.237s`), **`44.39 ± 15.44 vs 22.38 tok/s` (`1.98×`)**, **`16.96×`** KV (`36.079` vs `612.0 MB`), **`1.7817 GiB`** peak, **`5/5`** exact match (`0.999994` cos).
  - **`LFM2.5-1.2B-4bit`:** **`36.26×`** wall makespan (`1.131 ± 0.239s` vs `41.011s`), **`159.90 ± 16.54 vs 83.01 tok/s` (`1.93×`)**, **`16.19×`** KV (`12.619` vs `204.312 MB`), **`0.8244 GiB`** peak, `2/5` exact match boundary.

### Async `ContinuousBatchEngine`, `shared-bench` CLI & `8K`/`16K` Release Suite (`v1.7-M3`, [`benchmarks/v17_m3_release_results.json`](benchmarks/v17_m3_release_results.json))
- **Thread-Safe Async Engine & Option-A CLI (`src/fermat/mlx_plugin.py`, `src/fermat/cli.py`, `scripts/export_public_github.py`):** Added `ContinuousBatchEngine` (`start()`, `submit(...) -> Future[ScheduledClientResult]`, `stats()`, `close()`, context manager, automatic `DocumentKVStore` key lookup & same-key coalescing, queue backpressure, `on_token` callback outside lock, cancellation retirement) and **`fermat shared-bench`** CLI command (`--model`, `--batch-size`, `--prefix-len`, `--suffix-len`, `--max-tokens`, `--threads`, `--kv-preset`, `--json`, defaulting to zero-download offline synthetic GQA).
- **Verified `8 GB M2` Multi-Thread `4K` & Long-Context `8K`/`16K` Suite (`n=3`, `< 1.91 GiB` Peak GPU):**
  - **4-Thread Async `ContinuousBatchEngine` (`Qwen2.5-1.5B` `4K`, `80` tok):** Cold coalesced build wave `7.993 ± 2.118s` (`1.0342 GiB`), warm `DocumentKVStore` wave **`1.616 ± 1.352s`** (**`49.52 ± 16.36 tok/s` e2e**, `0.9428 GiB`), **`4/4`** exact parity vs single-client, `on_token_stream_exact_match=true`.
  - **`Qwen2.5-1.5B` `8K` (`B=4+1`):** **`35.63×`** wall makespan (`3.239 ± 0.273s` vs `115.417 ± 20.807s`), **`73.90 ± 6.78 vs 47.05 tok/s` (`1.57×`)**, **`18.39×`** KV (`50.242` vs `924.0 MB`), **`0.9686 GiB`** peak, **`5/5`** exact match (`0.999996` cos).
  - **`Qwen2.5-3B` `8K` (`B=4+1`):** **`30.45×`** wall makespan (`8.584 ± 0.212s` vs `261.364 ± 6.238s`), **`26.35 ± 1.27 vs 23.68 tok/s` (`1.11×`)**, **`18.39×`** KV (`64.593` vs `1,188.0 MB`), **`1.8029 GiB`** steady peak (`1.9018 GiB` build, strictly `< 2.50 GiB` vs `2.2948 GiB` stock), **`5/5`** exact match (`0.999994` cos).
  - **`LFM2.5-1.2B` `8K` & `16K` (`n_fermat_kv=6` hybrid):** `8K` achieves **`37.20×`** wall makespan (`2.891 ± 0.168s` vs `107.556s`), **`69.06 ± 6.93 vs 62.41 tok/s` (`1.11×`)**, **`17.80×`** KV (`22.265` vs `396.312 MB`), `0.8141 GiB` peak (`3/5` exact match boundary). `16K` achieves **`48.26×`** wall makespan (`4.485 ± 0.758s` vs `216.453s`), **`18.65×`** KV (`41.839` vs `780.312 MB`), `0.8332 GiB` peak, **`5/5`** exact match, and honest agg decode **`0.96×`** (`55.64 ± 14.16` vs `58.03 ± 5.54 tok/s` stock).

---

## `v1.6.1` — 2026-12-08

> **SemVer Rationale (`PATCH` per `AGENTS.md §2.7` Rule 1 & Rule 4):** Optimizes existing `KIVI`/`NoPE` kernel scheduling (`can_hybrid_layer_step`, `Split-K=12` decode path), unblocks existing `q_norm`/`o_proj`/`rope` fused-decode guards across Sparse MoE & hybrid models, and ships verified local delta sweeps on Apple Silicon (`< 2.50 GiB` peak GPU). Adds **zero** new public APIs and **zero** new foundational bibliography papers (stays at 20).

### MoE & Hybrid Fused-Decode Unblocking (`v1.6-M2`, [`benchmarks/v160_m2_results.json`](benchmarks/v160_m2_results.json))
- **Unblocked Zero-Warning Fused KIVI Decode Across Real MLX Architectures (`attach_warnings: []`):**
  - **`OLMoE` (`mlx_lm.models.olmoe`, `L=4096`, `balanced`):** `linear_wrapped=16`, `skipped_moe=4`, `skipped_router=4`, `n_fused=4`; per-head/full-hidden `q_norm` parity `cos = 0.999917` vs unfused KIVI (`0.998149` vs stock FP16), KV `17.0 -> 2.566 MB (6.62x)`, fused decode median `274.01 tok/s` (`max 554.65` vs `466.02 tok/s` unfused), `0.1966 GiB` peak GPU.
  - **`LFM2Moe` (`L=4096`, `LFM2.5-8B-A1B` arch):** `wrapped=15`, `skipped_moe=3`, `skipped_router=3`, `n_fused=2`, `out_proj` unblocked; `cos = 0.999989` vs unfused (`0.999922` vs stock), KV `8.508 -> 1.291 MB (6.59x)`, fused decode median `113.44 tok/s` (`max 291.46` vs `138.66 tok/s` unfused), `0.1374 GiB` peak GPU.
  - **`GraniteMoeHybrid` NoPE (`L=4096`, `rope=None`, `attention_multiplier=0.075`):** `wrapped=20`, `skipped_moe=4`, `skipped_router=4`, `n_fused=2`; `cos = 1.0` vs unfused (`0.999999` vs stock), KV `8.575 -> 1.358 MB (6.31x)`, fused decode median `464.52 tok/s` (`max 529.42` vs `483.85 tok/s` unfused), `0.2299 GiB` peak GPU.
  - **Compact Dense vs `20B–30B` MoE KV Sizing (`16K`):** `Qwen3-30B-A3B` KV `1536.0 -> 303.36 MB (3.16 bpw) / 177.6 MB (1.85 bpw)` with per-head `q_norm` unblocked; `gpt-oss-20b` KV `384.0 -> 75.84 MB` with sinks guarded.

### End-to-End 8 GB M2 Hybrid & LFM2.5 Delta Recovery (`v1.6-M3`, [`benchmarks/v161_delta_results.json`](benchmarks/v161_delta_results.json))
- **`LiquidAI/LFM2.5-1.2B-Instruct-4bit` (`n = 5` trials, `balanced_3_16b`, `attach_warnings: []`, Split-K=12 pinned):**
  - **`16384` Context:** Steady decode **`65.62 ± 5.69 tok/s`** vs stock `57.77 ± 6.78 tok/s` (**`1.14x` faster**, recovered from `8.26 tok/s` in `v1.6.0`), warm `all32` `44.84 ± 13.39` vs stock `45.23 ± 9.21 tok/s`, TTFT **`43.161 ± 2.349s`** vs stock `47.115 ± 2.266s`, KV **`39.602 MB`** (**`4.93x`** vs `195.078 MB`), **`5/5` Passkey** parity (`1.3905 GiB`), steady peak **`1.4409 GiB`**, `DocumentKVStore` reopen **`46.44 ± 20.89 ms`** (**`929.4x`**).
  - **`4096` Context:** Steady decode **`83.44 ± 5.94 tok/s`** vs stock `86.14 ± 5.26 tok/s`, `step0` `18.5 ms` (`warm 16.5 ms`) vs `14.8 ms`, KV **`10.240 MB`** (**`4.99x`** vs `51.078 MB`), peak **`1.1216 GiB`**, reopen **`4.50 ± 1.30 ms`** (**`1234.3x`**).
- **`ibm-granite/granite-4.0-h-micro-4bit` (`40L: 4 NoPE + 36 Mamba-2`, `n = 3`, `balanced_3_16b`, `attach_warnings: []`):**
  - **8 GB Memory Discipline (`can_hybrid_layer_step`):** Reduced peak GPU from `3.77–3.99 GiB` (`v1.6.0`) to **`<= 2.2466 GiB`** (`eff_chunk<=128`, `eff_layer_step=4`).
  - **`8192` Context:** Steady decode **`22.64 ± 3.05 tok/s`** vs stock `15.96 ± 2.18 tok/s` (**`1.42x` faster**; warm `all32` `22.93 ± 0.49` vs `15.80 ± 2.23`, **`1.45x`**), TTFT **`85.555 ± 24.098s`** vs stock `98.735 ± 16.168s` (**`1.15x`**), `step0` `56.9 ms` (`warm 55.4 ms` vs `82.3 ms`), KV `86.190 MB` (`72.896 MB` Mamba-2) vs `138.896 MB` (`1.61x` total, **`4.97x`** full-attn), peak **`2.2466 GiB`**, reopen **`22.91 ms`** (**`3734.7x`**).
  - **`4096` Context:** Steady decode **`32.81 ± 0.62 tok/s`** vs stock `33.80 ± 0.36 tok/s`, KV `79.668 MB` (`72.896 MB` Mamba-2) vs `106.896 MB` (`1.34x` total, **`5.02x`** full-attn), peak **`2.2403 GiB`**, reopen **`21.84 ms`** (**`1092.0x`**).
  - **Honest Passkey Caveat (`8192`):** Both stock FP16 and Fermat score **`0/5` vs `0/5` stock** (`granite-4.0-h-micro-4bit` natively emits `<|end_of_text|>` after 6 tokens and misses synthetic 5-digit needles even at stock FP16 `1024`-token baseline).

---

## `v1.6.0` — 2026-12-08

**Drop-In `mlx-lm` Hybrid & Sparse MoE Adapter (`fermat.mlx_plugin`), NoPE Fused Decode (`LFM2.5`/`Granite`), Nested `CacheList` `doc_cache` Snapshots & Compact `UBTree` Evaluation**

*(SemVer `MINOR` qualification per `AGENTS.md §2.7` Rule 2/4: promotes `fermat.mlx_plugin` to full production coverage across **Sparse MoE and Hybrid-Recurrent `mlx-lm` model architectures** (`qwen3_5`, `lfm2`, `lfm2_moe`, `gemma3_text`, `granitemoehybrid`, `olmoe`, `bailing_moe*`, `gpt_oss`, `qwen3_moe`) including `VLM` `language_model.make_cache()` delegation, adds `NoPE` fused decode & linear-aware `mlx_plugin` wrapping (`FermatRegisterQuantLinear` skipping MoE `SwitchLinear` + router projections + clean `mxfp4` guard), adds nested `CacheList` snapshot persistence in `fermat.doc_cache`, and publishes full verified `8 GB M2` + `Colab Tesla T4` benchmarks (`benchmarks/v160_moe_plugin_results.json`, `benchmarks/colab/v160_*.json`) while preserving all **20 foundational works**.)*

- **Drop-In Sparse MoE & Hybrid Architecture Support (`src/fermat/mlx_plugin.py`, `src/fermat/kv_quant.py`, `src/fermat/structured.py`, `src/fermat/doc_cache.py`, `tests/test_mlx_plugin_v16.py`):**
  - Expanded [`inspect_mlx_model`](src/fermat/mlx_plugin.py) and [`attach_fermat_kv`](src/fermat/mlx_plugin.py) across heterogeneous MoE and linear-recurrent stacks (`qwen3_5`, `lfm2`, `lfm2_moe`, `gemma3_text`, `granitemoehybrid`, `olmoe`, `bailing_moe`, `bailing_moe_v2`, `gpt_oss`, `qwen3_moe`), delegating Vision-Language wrappers via `language_model.make_cache()`, attaching quantized KV caches **strictly** to full-attention layers while preserving stock `ArraysCache` / `RotatingKVCache` recurrent buffers, and persisting/reloading nested `CacheList` snapshots inside [`DocumentKVStore`](src/fermat/doc_cache.py).
  - Updated [`wrap_linear_with_fermat`](src/fermat/mlx_plugin.py) to skip MoE `SwitchLinear` / quantized experts and routers (`router` / `gate`) while safely wrapping standard dense linear layers (`nn.Linear`, `nn.QuantizedLinear`) with clean `mxfp4` exclusion. Added NoPE fused-decode support (`LFM2.5` `out_proj` + `q/k_layernorm` with `0` `attach_warnings`), fixed `quantize()` bias preservation in [`FermatRegisterQuantLinear`](src/fermat/structured.py), and hardened `QuantizedKVCache` affine `D=256` head-dim & explicit `scale` handling (`Qwen3.5`).
- **Verified `8 GB M2` Hybrid & `Colab Tesla T4` Sparse MoE Benchmarks (`benchmarks/v160_moe_plugin_results.json`, `benchmarks/colab/v160_*.json`, all local runs `< 2.50 GiB` peak GPU):**
  - **`Qwen3.5-0.8B-4bit` (`qwen3_5` 24L: 6 full-attn `D=256` + 18 GatedDeltaNet, `balanced_3_16b`):** At `8192` tokens, cuts prefill TTFT **`1.76×`** (`29.288s → 16.659s`), shrinks KV cache **`3.02×`** (`117.633 → 39.004 MB`), lifts decode **`20.30 vs 17.59 tok/s`**, holds **`3/3` Passkey parity** strictly at **`1.2212 GiB` peak GPU**, and reopens via `doc_cache` in **`176.06 ms` (`94.6×`)** (`4K`: `1.53×` TTFT `10.035s`, `2.27×` KV `29.339 MB`, `50.46 ms` reopen).
  - **`LFM2.5-1.2B-Instruct-4bit` (`lfm2` 16L: 6 full-attn + 10 recurrent, `attach_warnings=[]`):** Shrinks KV **`4.94×`** at `4K` (`48.078 → 9.735 MB`, `65.49 vs 63.26 t/s`, **`4.11 ms` `doc_cache` reopen = `1,326.4×`**) and **`4.90×`** at `16K` (`186.078 → 37.967 MB`), holding **`5/5` (`100%`) Passkey** (`0.1..0.9`) at **`1.4007 GiB` peak GPU** and **`36.46 ms` reopen (`989.6×`)** (honest boundary: `16K` decode `8.26 vs 34.56 tok/s`).
  - **`gemma-3-1b-it-4bit` (`gemma3_text` 26L: 4 full-attn `D=256` + 22 `RotatingKVCache`):** Speeds TTFT **`1.54×` (`4K`: `4.541s vs 6.997s`, `46.04 vs 14.27 t/s`)** & **`1.35×` (`8K`: `12.273s vs 16.629s`, `46.02 vs 40.14 t/s`)**, cuts KV **`2.37×`** (`42.0 → 17.742 MB`) inside **`1.2377 GiB`**, matches stock `1/5` Passkey (`d=0.9`), and reopens in **`36.73 ms` (`334.2×`)**.
  - **Cross-Backend `Colab Tesla T4 mlx[cuda]` Sparse MoEs & Hybrid-MoEs (`4K`, `balanced_3_16b`):**
    - **`OLMoE-1B-7B-0125-Instruct-4bit` (`olmoe` 16L, 64 experts):** Wraps `64` dense projections (safely skipping `16` MoE + `16` router blocks), shrinks KV **`4.79×`** (`512.0 → 106.91 MB`), preserves **`2/3 vs 2/3` Passkey parity** (`4.7815 GiB`, `149.46 ms` reopen; honest boundary: fused decode skipped `q_norm_not_per_head`, `2.8 vs 47.96 t/s`).
    - **`LFM2.5-8B-A1B-MLX-4bit` (`lfm2_moe` 24L: 6 full-attn + 18 recurrent + 22 MoE):** Shrinks KV **`4.85×`** (`51.14 → 10.55 MB`), cuts peak RAM `5.0436 → 4.7363 GiB`, reopens in `61.24 ms` (`0/3` base Passkey parity; fused decode skipped `missing_o_proj`, `22.89 vs 55.29 t/s`).
    - **`granite-4.0-h-tiny-4bit` (`granitemoehybrid` 40L: 4 full-attn + 36 recurrent + 40 MoE):** Saves **`784 MiB` peak GPU** (`5.0749 → 4.291 GiB`) on `balanced_3_16b` (`KV 86.69 → 61.48 MB`, `2/3 vs 3/3` Passkey, `92.41 ms` reopen, `14.22 vs 16.96 t/s`; `4.1357 GiB` on `ultra_1_85b` `-939 MiB` with `1/3` Passkey; `missing_rope` keeps stock attention).
  - **Compact `UBTree` Speculation Honest Boundary (`src/fermat/speculative.py`, `0.5B → 1.5B` 11-node `(2,2,1)`):** Achieves **`64/64` (`100%`) exact greedy parity** with **`3.15` verified tok/step** on `kv_fp16` (`35.78 tok/s`, `1.2638 GiB` peak), confirming a net **`0.492×` wall-clock null result** vs `vanilla M=1` decode (`72.69 tok/s`, `dual K=4` `45.72 tok/s`), while `kv_kivi_4bit` drops to `19/64` parity (`29.34 vs 66.00 tok/s`) from discrete KIVI margin tie-flips.

---

## `v1.5.1` — 2026-12-07

**Retrieval-Band `KVTuner`, `var_range` Key Salience, Chunked Prefill Norm/Eval Trim, Hybrid Prefill Guard & `5/5` (`100%`) `Qwen3-4B` `16K` Local Recall**

*(SemVer `PATCH` qualification per `AGENTS.md §2.7` Rule 1/4: optimizes existing `KVTuner` salience selection (`var_range`) and preset band balance, `chunked_prefill_with_cache` normalization/evaluation scheduling + hybrid model guards, cached static Metal metadata arrays, and `speculative.py` hybrid failure-order validation with **zero new public APIs and zero new mathematical/research primitives**; retains all **20 foundational works** unchanged and uses dedicated uncontended local delta + Colab T4 sweeps.)*

- **Key Salience & Chunked Prefill Optimization (`src/fermat/kv_quant.py`, `src/fermat/speculative.py`, `tests/test_kivi_v15_r1.py`, `tests/test_speculative_v08.py`):**
  - Switched `make_kvtuner_prompt_cache` (`balanced_3_16b`, `ultra_1_85b`, `ultra_1_81b`, `high_3_48b`) to `k_salient_metric="var_range"` (variance + trimmed range) so needle-like outlier Key channels are preserved at ultra-low `bpw`, and elevated `ultra_1_85b` high-sensitivity retrieval layers (`22%` at `v_bits=2`, `k_outlier_ratio=0.0625`).
  - Trimmed redundant intermediate `inner.norm(...)` and duplicate KV graph evaluations inside `chunked_prefill_with_cache` (evaluating final norm once on the last hidden state slice `h[:, -1:, :]`), added hybrid/recurrent backbone guards (`fa_idx`, `swa_idx`, `is_linear`, `linear_attn`, `ssm`, `mamba`), cached small constant Metal descriptor `mx.array` buffers (`_KIVI_ARANGE_I16`, `_KIVI_V_INFO_CACHE`, `_KIVI_P_INFO_CACHE`, `_KIVI_DUMMY_I16`), and validated `FermatModel.cfg.mixer_type == "flash"` up front in `speculative_decode_tokens` / `_make_prompt_caches`.
- **Verified Uncontended `8 GB M2` Delta & `Colab Tesla T4 mlx[cuda]` Results (`benchmarks/v151_delta_results.json`, `benchmarks/colab/v151_*.json`, all local runs `< 2.50 GiB` peak GPU):**
  - **`Qwen3-4B-4bit` (`8K` & `16K`, `8 GB M2`):** `8K` `ultra_1_85b` achieves **`5/5` (`100%`) Passkey** in **`56.52 s` median prefill (`144.85 tok/s`, `2.238×` faster TTFT than `v1.5.0` `mlx-lm FP16` `126.51 s`, `1.483×` vs `mlx-lm --kv-bits 4` `83.82 s`)**, **`22.15 ± 2.05 tok/s` decode (`+43.7%` vs `15.41` `kv4`)**, `147.47 MB` KV (`2.0482 bpw`), **`2.3363 GiB`** peak GPU; `8K` `ultra_1_81b` holds `3/3` in **`53.44 s` median (`153.21 tok/s`, `2.368×` vs `FP16`, `20.63 tok/s`, `138.48 MB` = `1.9233 bpw`, `2.3364 GiB`)**. At **`16K`**, `ultra_1_85b` restores **`5/5` (`100%`) multi-depth Passkey** (`d=0.1..0.9`, fixing `v1.5.0` H2H `d=0.9` miss) in `285.91 MB` KV (`1.9865 bpw`) at **`2.4552 GiB` max peak** (note: multi-depth sequential runs recorded `673.46 s` median prefill / `14.73 tok/s` decode under warm thermal/memory pressure vs `196.99 s` cold H2H).
  - **`Qwen2.5-1.5B` & `Qwen2.5-3B` (`8 GB M2`):** `1.5B` `rht_lm` achieves **`3/3` at `4K`** (`40.65 ± 5.93 tok/s`, `19.1 MB`, `1.4685 GiB`) and **`5/5` at `16K`** (`33.89 ± 2.39 tok/s`, `73.25 MB`, `2.6183 bpw`, `1.4204 GiB`), with `doc_cache_s128` `16K` reopening in **`45.59 ms`** (`2,002.1×` vs `91.27 s` cold). `3B` `32K` `doc_cache_s128` reopens **`642.67 s → 201.29 ms` (`3,192.8×`, `233.18 MB`, `2.1712 GiB`)**, while `3B` `32K` `rht_vb3_kor375` holds `4/5` (`232.74 MB`, `3.2332 bpw`, `2.1730 GiB`, `d=0.9` off-by-prefix `'08299'`).
  - **Cross-Backend `mlx[cuda]` (`Colab Tesla T4 15.36 GB`, `mlx 0.32.5`):** On `Qwen3-4B 16K` across 15 prompts (`5 depths × 3 seeds`), `ultra_1_81b` scores `10/15` (`268.84 MB`), `ultra_1_85b` improves to **`13/15`** (`286.89 MB`), and retrieval-banded `ret6_k125_v2` reaches **`15/15` (`100%`)** (`283.97 MB`); `Qwen2.5-3B 32K` holds **`5/5`** across `kvtuner_balanced_3_16b` (`231.91 MB`), `rht_vb3_kor375` (`232.74 MB`), and `affine_vb3_gs128_kor625` (`256.32 MB`); `Qwen3-4B` `n=1024` WT2 KLD (teacher `12.7242` PPL) measures `0.45595` (`ultra_1_81b`), `0.35078` (`ultra_1_85b`, `15.9357` PPL), `0.35167` (`ret6_k125_v2`, `15.5985` PPL), and **`0.03595`** (`balanced_3_16b`, **`13.3427` PPL**, `64.79 MB`).

---

## `v1.5.0` — 2026-12-07

**Apache-2.0 Open Runtime, TurboQuant `RHT-LM` Values (`[19]`), `KVTuner` Layer-Adaptive KV (`[20]`), Split-H `GQA-8`, Drop-In `mlx-lm` Plugin & Persistent Document KV Snapshots (`doc_cache`)**

*(SemVer `MINOR` qualification per `AGENTS.md §2.7` Rule 2/4: introduces two newly validated peer-reviewed mathematical primitives — **[19] TurboQuant (ICLR 2026, arXiv:2504.19874)** `v_quant_mode="rht_lm"` + **[20] KVTuner (ICML 2025, arXiv:2502.04420)** sensitivity-aware mixed-precision KV cache, advancing bibliography `18 → 20` papers (`17` peer-reviewed + `3` arXiv preprints) — alongside Split-H `GQA-8` & fused K-unpack Metal kernels, pure-MLX non-Metal CUDA fallbacks, new public APIs [`fermat.mlx_plugin`](src/fermat/mlx_plugin.py), [`fermat.doc_cache`](src/fermat/doc_cache.py), [`fermat.labs`](src/fermat/labs.py), `make_kvtuner_prompt_cache`, `score_kvtuner_layer_sensitivities`, and the **Apache License 2.0** Open Inference Runtime transition.)*

- **TurboQuant `RHT-LM` Rotated Values, `KVTuner` Layer-Adaptive KV, Split-H `GQA-8` & Cross-Backend CUDA Support (`src/fermat/kv_quant.py`, `src/fermat/structured.py`, `src/fermat/io_algebra.py`, `tests/test_kivi_v15_r1.py`, `tests/test_non_metal_fallback.py`, `benchmarks/v15_r1_research_results.json`):**
  - Added `v_quant_mode="rht_lm"` (`v_bits in {1, 2, 3, 4}`): applies register-shuffle `R = (1/sqrt(D)) H_D diag(s)` preconditioning + per-token RMS normalization (`sigma`, zero `v_biases`) + `Beta((D-1)/2)` Lloyd-Max scalar quantization on Values, exploiting orthogonality (`R^T sum w_t y_t`) inside Metal Stage-2 / Flash / SIMD-Flash kernels to run inverse-RHT once per query head after softmax reduction.
  - Added training-free single-pass `score_kvtuner_layer_sensitivities` and layer-heterogeneous `make_kvtuner_prompt_cache` presets (`balanced_3_16b`, `ultra_1_85b`, `ultra_1_81b`, `high_3_48b`) keeping attention Keys `>= 2-bit` per-channel asymmetric while allowing aggressive `1–2 bit` `RHT-LM` Values on tolerant middle layers.
  - Added **Split-H `GQA-8` (`gqa_pack=4`)** partitioning `8` query heads into `2 × 4` threadgroups per `(kv_head, split)` (doubling M2 SM occupancy at `B=1`), fused `_get_kivi_unpack_k_mixed_kernel` (`0.0` max diff vs Python unpack), and pure-MLX `_has_metal()` non-Metal fallbacks so every `RHT-LM`, `KVTuner`, `KIVI`, `flash_tiled_attention`, and `fast_walsh_hadamard` path runs cleanly on CUDA/CPU backends (`364 passed in 5.24s`).
  - **Split-K & Long-Context Research (`benchmarks/v15_r1_research_results.json`, all `< 2.50 GiB` peak GPU):** Uncontended `D=128 bf16 32K` vs Apple FP16 SDPA hits **`1.232×` single / `2.224×` batched** (`rht_vb2`, `2.87 bpw`) and **`1.521×` single / `3.056×` batched** (`rht_vb1`, `1.84 bpw`) on `GQA-4`, plus **`1.102× / 1.124×` single** and **`1.633× / 1.666×` batch-8** (`rht_vb2`, `16K/32K`) on `GQA-8`; **`Qwen3-4B-4bit` `16K` `ultra_1_81b`** passes **`5/5` (`100%`) Passkey** in **`261.7 MB` KV (`1.8168 bpw`, `13.42 ± 1.85 tok/s`, `2.4628 GiB`)** & `8K` `ultra_1_85b` passes **`5/5`** (`137.2 MB`, `10.63 t/s`, `2.3297 GiB`); `Qwen2.5-3B` continuous `65K` WT2 reaches **`8.9547` PPL** (`uniform_rht3_348b`, `59.10 t/s` `+21.9%`, `2.2728 GiB`) & **`9.1364` PPL** (`kvtuner_balanced_316b`, `2.2266 GiB`), disjoint `65K` WT2 drops to **`9.6949` PPL** (`76.79 t/s`), and `32K` Passkey holds **`5/5`** (`1.9335 GiB`).
- **Head-to-Head vs `mlx-lm` & `DocumentKVStore` `< 1s` Snapshot Reopen on Apple M2 (`src/fermat/mlx_plugin.py`, `src/fermat/doc_cache.py`, `src/fermat/labs.py`, `benchmarks/v150_head2head_mac.json`, `benchmarks/v150_rigorous_results.json`, `benchmarks/colab/v150_quality_colab.json`):**
  - **Open Runtime Modules:** Added `fermat.mlx_plugin` (`inspect_mlx_model`, `attach_fermat_kv`, `wrap_linear_with_fermat`, selectively attaching `FermatKIVICache` only to full-attention layers across dense, Sparse MoE, and hybrid stacks), `fermat.doc_cache` (`DocumentKVStore`, SHA-256 content-addressed zero-pickle `.safetensors` KV snapshots with symlink/`..` guards and atomic writes), and `fermat.labs` (`Experimental Algebra Labs` lazy facade isolating non-LLM `bilinear`, `rns_ozaki`, `ternary`, and `ssd_mamba` modules).
  - **`Qwen3-4B-4bit` @ `8K` & `16K` (vs `mlx-lm FP16` & `mlx-lm --kv-bits 4`):** At `8K`, `xFermat ultra_1_81b` delivers **`68.71 s` TTFT (`119.15 tok/s`, `1.84×` vs `mlx-lm FP16` `126.51 s`, `1.22×` vs `mlx-lm --kv-bits 4` `83.82 s`)**, **`22.16 tok/s` decode (`+43.8%` vs `15.41 t/s kv4`, `+11.9%` vs `19.80 t/s FP16`)**, **`137.78 MB` KV (`1.91 bpw`, `8.36×` vs `1,152 MB` FP16, `2.35×` vs `324 MB` `kv4`)**, and **`2.3239 GiB` peak GPU** (vs `3.7743` / `3.3065 GiB`, **`3/3` Passkey**). At `16K`, `ultra_1_81b` cuts TTFT **`1.83×`** vs `mlx-lm --kv-bits 4` (`196.99 s` vs `361.36 s`), decodes **`18.33` vs `15.38 t/s` (`+19.2%`)** in **`267.15 MB` KV (`2.43×` vs `648 MB`)** inside **`2.4634 GiB`** (`-1.12 GiB` vs `3.5859 GiB`, **`2/3` Passkey** in H2H vs **`5/5`** in `v1.5-R1`).
  - **`Qwen2.5-3B` & `Qwen2.5-1.5B` (vs `mlx-lm --kv-bits 4` failure boundary):** `mlx-lm --kv-bits 4` degenerates to **`0/2` Passkey** on `3B @ 16K` (`18.20 t/s`, `162 MB`) and **`0/3` Passkey** on `1.5B @ 4K & 16K` (`41.82` / `31.48 t/s`). **`xFermat RHT-LM` (`2.61 bpw`)** scores **`3/3` (`100%`) Passkey** on all three while shrinking KV & boosting decode: `3B @ 16K` hits **`23.70 tok/s`** (`+30.2%` vs `kv4`, `94.00 MB` = `6.13×` vs `576 MB` FP16, **`2.0753 GiB`**; `KVTuner` **`3/3`** @ `21.52 t/s`, `114.84 MB`), and `1.5B @ 16K` hits **`38.81 tok/s`** (`+23.3%` vs `kv4`, `+14.6%` vs `33.87 t/s FP16`, **`73.11 MB` = `6.13×`** vs `448 MB`, **`1.4190 GiB`**).
  - **`DocumentKVStore` Reopen Latency (`doc_cache_s128`):** Reopening a saved `16K` `Qwen2.5-1.5B` cache drops cold prefill **`70.18 s → 21.33 ms` median (`3,290.2×`, `73.79 MB`)**; `32K` `Qwen2.5-3B` drops **`377.42 s → 56.76 ms` median (`6,649.3×`, `187.69 MB`)**.
  - **Cross-Backend `mlx[cuda]` Token-Level KLD (`Colab Tesla T4`, `n=1024` WT2 after `3072` warmup vs FP16 teacher, `benchmarks/colab/v150_quality_colab.json`):** `15/15` smoke checks `OK`. `Qwen2.5-1.5B`: mean KL drops from `0.238598` (`KIVI v1.4`, `13.5582 PPL`, `23.55 MB`) → **`0.092581` (`RHT-LM v1.5`, `-61%`, `11.7491 PPL`, `19.51 MB`, `2.79 bpw`)** → **`0.037669` (`KVTuner`, `-84%`, `11.0523 vs 10.6853 FP16 PPL`, `23.55 MB`)**. `Qwen2.5-3B-4bit`: KL drops `0.152646` (`12.2645 PPL`) → **`0.077460` (`RHT-LM v1.5`, `-49%`, `11.0507 PPL`)** → **`0.032176` (`KVTuner`, `-79%`, `10.3477 vs 10.0411 FP16 PPL`)**.
  - **Carry-Over Matrix (`benchmarks/v150_rigorous_results.json`, max peak `2.4708 GiB`) & Honest Boundaries:** `11/11` sections measured `< 2.50 GiB` (disjoint `16×4096` `3B 65K` WT2 `9.8526` PPL `vb3` vs `10.3049` `v1.4 vb2` [`-0.4523`, `2.4388 GiB`]; `3B 32K vb3` `4/5` [`depth=0.7` miss, `2.4524 GiB`]; persistent Split-K reload **`941.71×`** [`1,297.67 → 1.378 ms`]). Honest boundaries: naive post-RoPE Key RHT degrades score RMSE `18×` (`5.05` vs `0.28`) so Keys stay per-channel KIVI; `1-bit` middle-layer Keys break retrieval; `llama-cli` (`llama.cpp`) is not installed locally; `mlx-lm --kv-bits 4` fails on MLX CUDA `0.32.5` with `quantized_matmul` shape error; Colab T4 dropped during `Passkey n=25` on `Qwen3-4B-4bit` (`bfloat16`); proprietary `v1.5-R2` Hessian `attn4_mlp3` surgery (`2.499 GiB` max peak) & `xFermat Studio S127..S129` (`DE`/`EN` Private Document Appliance, signed `.pkg`) ship separately in `xFermat Studio Pro` / Appliance.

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
