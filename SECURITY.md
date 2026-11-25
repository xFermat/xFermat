# Security & Supply-Chain Integrity Policy (`xFermat`)

**xFermat** is built for local and air-gapped Apple Silicon environments where developers and regulated enterprise IT teams must verify every line of code before execution.

## 1. Supply-Chain & Binary Verification Guarantees

1. **Pure Source Python + Metal (`py3-none-any`):**
   Official wheels (`xfermat-*-py3-none-any.whl`) contain readable Python source files, readable Metal shader kernels, and bundled `.npz` decomposition tables—with **zero compiled C/C++ binaries (`.so`, `.dylib`)** and **zero `setup.py` install-time scripts**. You can audit the full archive before running via `unzip -l xfermat-0.6.0-py3-none-any.whl`.
2. **Zero `pickle` Weight Execution (`.safetensors` Only):**
   Compressed LLM weights and metadata are serialized exclusively via **Safetensors** (`model.safetensors`, `xfermat_quant_config.json`). xFermat never loads arbitrary Python pickle (`.pkl` / `.pt` / `.bin`) checkpoints.
3. **Zero Outbound Runtime Telemetry:**
   The `fermat` runtime, CLI (`xfermat run`), and Metal kernels make zero analytics, update-check, or licensing network calls during execution (Wi-Fi completely off capable). The only optional network fetch is `mlx_lm.load(...)` when a user explicitly passes a remote Hugging Face Hub repo ID during initial compression.
4. **PyPI Trusted Publishing & Cryptographic Provenance (`PEP 740`):**
   Public PyPI releases are published exclusively from `github.com/xFermat/xFermat` via GitHub OIDC Trusted Publishing (`id-token: write`, no static PyPI API tokens) with Sigstore build attestations enabled (`attestations: true`).
5. **Deterministic Checksum Verification (`SHA256SUMS.txt`):**
   Compare local downloads directly against published SHA-256 digests:
   ```bash
   shasum -a 256 -c SHA256SUMS.txt
   ```

## 2. Reporting a Security Vulnerability

- **Security Contact:** [`security@xfermat.com`](mailto:security@xfermat.com)
- **General / Rapid Escalation:** [`ask@xfermat.com`](mailto:ask@xfermat.com)
- **Maintainer Entity:** `aopas software development` (Owner: Aris Nikolaou, Große Brinkgasse 9, 50672 Cologne, Germany · USt-IdNr. `DE314648161`)

Please avoid filing public GitHub Issues for sensitive vulnerabilities; we acknowledge security disclosures within 24 hours on business days.
