"""Experimental Algebra Labs: isolation facade for Fermat's non-LLM research utilities.

Open Inference Runtime module (Apache-2.0). Fermat's product surface is local LLM inference
(compressed KV caches, Hadamard-quantized linears, ``mlx-lm`` plugin, document KV reuse). The exact
FP64 Ozaki/CRT GEMM, sub-cubic bilinear matmul, 1.58-bit ternary LUT and Mamba-2 SSD scan kernels are
genuine research artefacts, but they are *not* on the LLM serving path. This module groups them behind
one explicit, lazily-imported namespace and a structured catalog so they stay available (and
backwards-compatible: ``from fermat.bilinear import ...`` keeps working) without diluting the core API.

Usage::

    from fermat import labs

    for info in labs.list_labs():
        print(info.name, "-", info.title)

    rns = labs.load_lab("rns_ozaki")               # explicit module import
    gemm = labs.CRTModularGEMM()                   # or lazy attribute access (PEP 562)

Nothing in this file imports ``mlx`` (or any lab module) at import time; a lab module is only imported
on first attribute access / :func:`load_lab`.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from types import MappingProxyType, ModuleType
from typing import Any, Mapping

__all__ = [
    "EXPERIMENTAL_MODULES",
    "LabModuleInfo",
    "describe_labs",
    "is_lab_symbol",
    "lab_exports",
    "list_labs",
    "load_lab",
]


@dataclass(frozen=True)
class LabModuleInfo:
    """Catalog record for one experimental research module."""

    name: str
    module: str
    title: str
    summary: str
    exports: tuple[str, ...]
    references: tuple[str, ...]
    status: str = "experimental"
    requires_metal: bool = True
    on_llm_serving_path: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "module": self.module,
            "title": self.title,
            "summary": self.summary,
            "exports": list(self.exports),
            "references": list(self.references),
            "status": self.status,
            "requires_metal": self.requires_metal,
            "on_llm_serving_path": self.on_llm_serving_path,
        }


_CATALOG: dict[str, LabModuleInfo] = {
    "bilinear": LabModuleInfo(
        name="bilinear",
        module="fermat.bilinear",
        title="Sub-cubic bilinear matrix multiplication",
        summary=(
            "Winograd-Strassen, Gauss 3M complex matmul, AlphaEvolve rank-48 <4,4,4> complex and "
            "AlphaTensor / flip-graph bilinear decompositions loaded from verified tensor artefacts."
        ),
        exports=(
            "alphaevolve_4x4_complex_matmul",
            "bilinear_tensor_matmul",
            "gauss_complex_matmul",
            "load_alphaevolve_tensors",
            "load_alphatensor_factorizations",
            "winograd_strassen_matmul",
        ),
        references=(
            "Novikov et al. (2025), AlphaEvolve, arXiv:2506.13131",
            "Fawzi et al. (2022), AlphaTensor, arXiv:2212.01175",
            "Kauers & Moosbauer (2023), Flip graphs for matrix multiplication",
        ),
    ),
    "rns_ozaki": LabModuleInfo(
        name="rns_ozaki",
        module="fermat.rns_ozaki",
        title="Exact FP64 GEMM emulation via Ozaki schemes & CRT",
        summary=(
            "Ozaki Scheme I/II residue-number-system matrix multiplication mapping FP64 products onto "
            "exact 24-bit float32 / int32 Metal arithmetic with Chinese-Remainder reconstruction."
        ),
        exports=("CRTModularGEMM", "OZAKI2_MODULI_24", "OZAKI_SLICE_MODULI_11", "verify_coprime"),
        references=(
            "Uchino, Ozaki & Imamura (2025), Ozaki Scheme II, arXiv:2504.08009",
            "Ootomo, Ozaki & Yokota (2024), DGEMM on Integer Matrix Multiplication Unit, arXiv:2306.11975",
        ),
    ),
    "ternary": LabModuleInfo(
        name="ternary",
        module="fermat.ternary",
        title="1.58-bit ternary LUT linear with Hadamard incoherence",
        summary=(
            "Threadgroup-SRAM 243-entry addition-only lookup kernel, optional randomized Walsh-Hadamard "
            "rotation and multi-slice Ozaki residual ternary decomposition."
        ),
        exports=("OzakiHadamardTernaryLinear",),
        references=(),
    ),
    "ssd_mamba": LabModuleInfo(
        name="ssd_mamba",
        module="fermat.ssd_mamba",
        title="Mamba-2 structured state-space duality (SSD) scan",
        summary="Linear-time chunked 1-semiseparable SSD sequence mixing (chunk size 64) and an SSD layer.",
        exports=("SSDLayer", "ssd_chunked_scan"),
        references=("Dao & Gu (2024), Transformers are SSMs (ICML 2024), arXiv:2405.21060",),
    ),
}

#: Read-only catalog: lab name -> :class:`LabModuleInfo`.
EXPERIMENTAL_MODULES: Mapping[str, LabModuleInfo] = MappingProxyType(_CATALOG)

#: symbol -> lab name (built once; duplicate symbols across labs are a catalog bug).
_EXPORT_INDEX: dict[str, str] = {}
for _lab in _CATALOG.values():
    for _sym in _lab.exports:
        if _sym in _EXPORT_INDEX:  # pragma: no cover - guarded by tests
            raise RuntimeError(f"duplicate lab export {_sym!r} in {_lab.name} and {_EXPORT_INDEX[_sym]}")
        _EXPORT_INDEX[_sym] = _lab.name
del _lab, _sym


def list_labs() -> list[LabModuleInfo]:
    """All catalogued experimental modules, sorted by name."""
    return [EXPERIMENTAL_MODULES[k] for k in sorted(EXPERIMENTAL_MODULES)]


def describe_labs() -> list[dict[str, Any]]:
    """JSON-serializable catalog (for CLIs / docs)."""
    return [info.as_dict() for info in list_labs()]


def is_lab_symbol(name: str) -> bool:
    """``True`` if ``name`` is exported by one of the catalogued labs."""
    return name in _EXPORT_INDEX


def load_lab(name: str) -> ModuleType:
    """Import and return the module for catalogued lab ``name`` (only catalogued modules can be loaded)."""
    info = EXPERIMENTAL_MODULES.get(name)
    if info is None:
        raise KeyError(f"unknown lab {name!r}; available: {sorted(EXPERIMENTAL_MODULES)}")
    return importlib.import_module(info.module)


def lab_exports(name: str) -> dict[str, Any]:
    """Return ``{symbol: object}`` for every catalogued export of lab ``name`` (imports the module)."""
    info = EXPERIMENTAL_MODULES.get(name)
    if info is None:
        raise KeyError(f"unknown lab {name!r}; available: {sorted(EXPERIMENTAL_MODULES)}")
    mod = importlib.import_module(info.module)
    return {sym: getattr(mod, sym) for sym in info.exports}


def __getattr__(name: str) -> Any:  # PEP 562 lazy attribute access
    lab = _EXPORT_INDEX.get(name)
    if lab is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(load_lab(lab), name)
    globals()[name] = value  # cache for subsequent lookups
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORT_INDEX))
