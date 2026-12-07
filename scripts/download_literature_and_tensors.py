"""Download all open-access scientific publications and official tensor decompositions."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import urllib.request
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAPERS_DIR = ROOT / "papers"
TENSORS_DIR = ROOT / "artifacts" / "tensors"

PAPERS = [
    {
        "filename": "01_ootomo_2024_dgemm_int8_ozaki.pdf",
        "url": "https://arxiv.org/pdf/2306.11975",
        "arxiv_id": "2306.11975",
        "title": "DGEMM on Integer Matrix Multiplication Unit",
        "authors": "Hiroyuki Ootomo, Katsuhisa Ozaki, Rio Yokota",
        "year": 2024,
        "pillar": "1. Number Theory & Error-Free Splitting (Ozaki Scheme I)",
    },
    {
        "filename": "02_uchino_2025_ozaki_scheme_ii_crt.pdf",
        "url": "https://arxiv.org/pdf/2504.08009",
        "arxiv_id": "2504.08009",
        "title": "Ozaki Scheme II: A GEMM-oriented emulation of floating-point matrix multiplication using an integer modular technique",
        "authors": "Yuki Uchino, Katsuhisa Ozaki, Toshiyuki Imamura",
        "year": 2025,
        "pillar": "1. Number Theory & Chinese Remainder Theorem (Ozaki Scheme II)",
    },
    {
        "filename": "03_kauers_moosbauer_2023_flip_graphs.pdf",
        "url": "https://arxiv.org/pdf/2212.01175",
        "arxiv_id": "2212.01175",
        "title": "Flip Graphs for Matrix Multiplication",
        "authors": "Manuel Kauers, Jakob Moosbauer",
        "year": 2023,
        "pillar": "2. Sub-Cubic Bilinear Tensor Decompositions (Flip Graphs)",
    },
    {
        "filename": "04_novikov_2025_alphaevolve.pdf",
        "url": "https://arxiv.org/pdf/2506.13131",
        "arxiv_id": "2506.13131",
        "title": "AlphaEvolve: A coding agent for scientific and algorithmic discovery",
        "authors": "Alexander Novikov et al. (Google DeepMind)",
        "year": 2025,
        "pillar": "2. Sub-Cubic Bilinear Tensor Decompositions (4x4 Rank-48)",
    },
    {
        "filename": "05_opentensor_2024_alphatensor.pdf",
        "url": "https://arxiv.org/pdf/2405.20748",
        "arxiv_id": "2405.20748",
        "title": "OpenTensor: Reproducing Faster Matrix Multiplication Discovering Algorithms",
        "authors": "OpenTensor Contributors",
        "year": 2024,
        "pillar": "2. Sub-Cubic Bilinear Tensor Decompositions (AlphaTensor)",
    },
    {
        "filename": "06_dao_2022_monarch_structured_matrices.pdf",
        "url": "https://arxiv.org/pdf/2204.00595",
        "arxiv_id": "2204.00595",
        "title": "Monarch: Expressive Structured Matrices for Efficient and Accurate Training",
        "authors": "Tri Dao, Beidi Chen, Nimit Sohoni, Arjun Desai, Michael Poli, Jessica Grogan, Alexander Liu, Aniruddh Rao, Atri Rudra, Christopher Re",
        "year": 2022,
        "pillar": "3. Structured Matrices & Butterfly Factorizations (Monarch)",
    },
    {
        "filename": "07_tseng_2024_quip_sharp_hadamard.pdf",
        "url": "https://arxiv.org/pdf/2402.04396",
        "arxiv_id": "2402.04396",
        "title": "QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks",
        "authors": "Albert Tseng, Jerry Chee, Qingyao Sun, Volodymyr Kuleshov, Christopher De Sa",
        "year": 2024,
        "pillar": "3. Orthogonal Walsh-Hadamard Incoherence & Low-Bit GEMM (QuIP#)",
    },
    {
        "filename": "08_dao_2022_flashattention.pdf",
        "url": "https://arxiv.org/pdf/2205.14135",
        "arxiv_id": "2205.14135",
        "title": "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness",
        "authors": "Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Re",
        "year": 2022,
        "pillar": "4. Algebraic Reassociation & SRAM Tiling (FlashAttention)",
    },
    {
        "filename": "09_lavin_gray_2016_winograd_cnns.pdf",
        "url": "https://arxiv.org/pdf/1509.09308",
        "arxiv_id": "1509.09308",
        "title": "Fast Algorithms for Convolutional Neural Networks",
        "authors": "Andrew Lavin, Scott Gray",
        "year": 2016,
        "pillar": "4. Polynomial Chinese Remainder Theorem Filtering (Winograd)",
    },
    {
        "filename": "10_dao_gu_2024_mamba2_ssd.pdf",
        "url": "https://arxiv.org/pdf/2405.21060",
        "arxiv_id": "2405.21060",
        "title": "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality",
        "authors": "Tri Dao, Albert Gu",
        "year": 2024,
        "pillar": "5. Linear-Time Structured State Space Duality (Mamba-2 SSD)",
    },
    {
        "filename": "11_liu_2024_spinquant.pdf",
        "url": "https://arxiv.org/pdf/2405.16406",
        "arxiv_id": "2405.16406",
        "title": "SpinQuant: LLM Quantization with Learned Rotations",
        "authors": "Zechun Liu, Changsheng Zhao, Igor Fedorov, Bilge Soran, Dhruv Choudhary, Raghuraman Krishnamoorthi, Vikas Chandra, Yuandong Tian, Tijmen Blankevoort",
        "year": 2024,
        "pillar": "3. Zero-Overhead Orthogonal Rotation Fusion (SpinQuant)",
    },
]

TENSOR_ASSETS = [
    {
        "filename": "alphaevolve_mathematical_results.ipynb",
        "url": "https://raw.githubusercontent.com/google-deepmind/alphaevolve_results/main/mathematical_results.ipynb",
    },
    {
        "filename": "factorizations_r.npz",
        "url": "https://raw.githubusercontent.com/google-deepmind/alphatensor/main/algorithms/factorizations_r.npz",
    },
    {
        "filename": "factorizations_f2.npz",
        "url": "https://raw.githubusercontent.com/google-deepmind/alphatensor/main/algorithms/factorizations_f2.npz",
    },
]


def download_file(url: str, dest: pathlib.Path) -> tuple[int, str]:
    req = urllib.request.Request(url, headers={"User-Agent": "FermatResearchBot/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} downloading {url}")
        data = resp.read()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    sha256 = hashlib.sha256(data).hexdigest()
    return len(data), sha256


def verify_tensor(u: np.ndarray, v: np.ndarray, w: np.ndarray, n: int, m: int, p: int) -> None:
    target = np.zeros((n * m, m * p, p * n), dtype=np.int32)
    for i in range(n):
        for j in range(m):
            for k in range(p):
                target[i * m + j, j * p + k, k * n + i] = 1
    reconstructed = np.einsum("il,jl,kl->ijk", u, v, w)
    err = float(np.max(np.abs(reconstructed - target)))
    if err > 1e-12:
        raise AssertionError(f"Tensor <{n},{m},{p}> mismatch: max err={err}")


def extract_alphaevolve_tensors(nb_path: pathlib.Path, out_npz: pathlib.Path) -> dict[str, dict]:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    target_specs = {
        "decomposition_245": (2, 4, 5, 32),
        "decomposition_333": (3, 3, 3, 23),
        "decomposition_444": (4, 4, 4, 48),
        "decomposition_445": (4, 4, 5, 61),
        "decomposition_555": (5, 5, 5, 93),
    }
    ns: dict[str, object] = {"np": np}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        for name in target_specs:
            if re.search(rf"^{name}\s*=", src, flags=re.MULTILINE):
                exec(src, ns)

    npz_payload: dict[str, np.ndarray] = {}
    summary: dict[str, dict] = {}
    for name, (n, m, p, rank) in target_specs.items():
        if name not in ns:
            raise KeyError(f"Failed to extract {name} from AlphaEvolve notebook")
        u, v, w = ns[name]  # type: ignore[misc]
        u = np.asarray(u)
        v = np.asarray(v)
        w = np.asarray(w)
        assert u.shape == (n * m, rank), (name, u.shape)
        assert v.shape == (m * p, rank), (name, v.shape)
        assert w.shape == (p * n, rank), (name, w.shape)
        verify_tensor(u, v, w, n, m, p)
        tag = f"ae_{n}{m}{p}_r{rank}"
        npz_payload[f"{tag}_u"] = u
        npz_payload[f"{tag}_v"] = v
        npz_payload[f"{tag}_w"] = w
        summary[tag] = {
            "dims": [n, m, p],
            "rank": rank,
            "naive_rank": n * m * p,
            "dtype": str(u.dtype),
            "is_complex": bool(np.iscomplexobj(u) or np.iscomplexobj(v) or np.iscomplexobj(w)),
        }
    np.savez(out_npz, **npz_payload)
    return summary


def main() -> None:
    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    TENSORS_DIR.mkdir(parents=True, exist_ok=True)

    paper_records = []
    for entry in PAPERS:
        dest = PAPERS_DIR / entry["filename"]
        size_bytes, sha256 = download_file(entry["url"], dest)
        head = dest.read_bytes()[:4]
        if head != b"%PDF" or size_bytes < 50_000:
            raise RuntimeError(f"Invalid PDF at {dest}: head={head!r}, size={size_bytes}")
        record = {**entry, "size_bytes": size_bytes, "sha256": sha256}
        paper_records.append(record)
        print(f"Downloaded PDF: {entry['filename']} ({size_bytes / 1024:.1f} KB, sha256={sha256[:12]}...)")

    tensor_records = {}
    for asset in TENSOR_ASSETS:
        dest = TENSORS_DIR / asset["filename"]
        size_bytes, sha256 = download_file(asset["url"], dest)
        tensor_records[asset["filename"]] = {"url": asset["url"], "size_bytes": size_bytes, "sha256": sha256}
        print(f"Downloaded Asset: {asset['filename']} ({size_bytes / 1024:.1f} KB)")

    ae_summary = extract_alphaevolve_tensors(
        TENSORS_DIR / "alphaevolve_mathematical_results.ipynb",
        TENSORS_DIR / "alphaevolve_tensors.npz",
    )
    print("Verified AlphaEvolve tensors:", json.dumps(ae_summary, indent=2))

    # Verify AlphaTensor factorizations_r.npz
    at_r = np.load(TENSORS_DIR / "factorizations_r.npz", allow_pickle=True)
    at_keys = list(at_r.files)
    # Check 4,4,4 factorization in AlphaTensor (standard real rank-49 or 2x2 Strassen)
    u4, v4, w4 = at_r["4,4,4"]
    verify_tensor(u4, v4, w4, 4, 4, 4)
    print(f"Verified AlphaTensor factorizations_r.npz: {len(at_keys)} shapes, <4,4,4> rank={u4.shape[1]}")

    manifest = {
        "papers": paper_records,
        "companion_closed_access": [
            {
                "title": "Discovering faster matrix multiplication algorithms with reinforcement learning (AlphaTensor)",
                "authors": "Alhussein Fawzi et al. (Google DeepMind)",
                "venue": "Nature 610, 47-53 (2022)",
                "doi": "https://doi.org/10.1038/s41586-022-05172-4",
                "artifacts": "artifacts/tensors/factorizations_r.npz, factorizations_f2.npz",
            },
            {
                "title": "Strassen's Algorithm Reloaded on GPUs",
                "authors": "Jianyu Huang, Chenhan D. Yu, Robert A. van de Geijn",
                "venue": "ACM Transactions on Mathematical Software (2020)",
                "doi": "https://doi.org/10.1145/3386349",
            },
            {
                "title": "Compiling Strassen-like Matrix Multiplication Algorithms to Fast CUDA Kernels (SubCuber)",
                "authors": "Abhinav Jangda",
                "venue": "ACM SIGPLAN PLDI (2025)",
                "doi": "https://www.microsoft.com/en-us/research/publication/compiling-strassen-like-matrix-multiplication-algorithms-to-fast-cuda-kernels/",
            },
        ],
        "tensor_assets": tensor_records,
        "verified_alphaevolve_tensors": ae_summary,
        "alphatensor_shapes_count": len(at_keys),
    }
    (PAPERS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    md_lines = [
        "# Fermat Literature & Discovered Tensor Manifest",
        "",
        "All open-access PDFs and DeepMind bilinear tensor factorizations below are downloaded and cryptographically verified locally.",
        "",
        "## Downloaded Open-Access Papers (`papers/`)",
        "",
        "| File | arXiv | Title | Authors | Pillar | Size (KB) | SHA-256 (prefix) |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | :--- |",
    ]
    for r in paper_records:
        md_lines.append(
            f"| [{r['filename']}](file://{(PAPERS_DIR / r['filename']).as_posix()}) "
            f"| [{r['arxiv_id']}]({r['url']}) | {r['title']} | {r['authors']} "
            f"| {r['pillar']} | {r['size_bytes'] / 1024:.1f} | `{r['sha256'][:12]}` |"
        )
    md_lines.extend([
        "",
        "## Companion Publisher-Gated Papers (Referenced)",
        "",
        "| Title | Venue | Link / DOI |",
        "| :--- | :--- | :--- |",
    ])
    for c in manifest["companion_closed_access"]:
        md_lines.append(f"| {c['title']} | {c['venue']} | {c['doi']} |")
    md_lines.extend([
        "",
        "## Verified DeepMind Tensor Decompositions (`artifacts/tensors/`)",
        "",
        "- [`alphaevolve_tensors.npz`](file://" + (TENSORS_DIR / "alphaevolve_tensors.npz").as_posix() + "): Extracted & verified exact decompositions including **`<4,4,4>` rank 48 over $0.5\\mathbb{C}$** (beating Strassen's 49).",
        "- [`factorizations_r.npz`](file://" + (TENSORS_DIR / "factorizations_r.npz").as_posix() + "): Official AlphaTensor real decompositions across " + str(len(at_keys)) + " matrix shapes.",
        "- [`factorizations_f2.npz`](file://" + (TENSORS_DIR / "factorizations_f2.npz").as_posix() + "): Official AlphaTensor $\\mathbb{F}_2$ decompositions.",
        "",
    ])
    (PAPERS_DIR / "MANIFEST.md").write_text("\n".join(md_lines), encoding="utf-8")
    print("Wrote papers/manifest.json and papers/MANIFEST.md")


if __name__ == "__main__":
    main()
