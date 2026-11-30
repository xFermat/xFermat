"""xFermat Open Runtime (`v1.1.0`): Apple Silicon Metal Kernels, KIVI KV Cache & Safetensors Inference.

Note: Proprietary offline compression (`surgery`, `codebook`), `distill`, and `speculative`
modules are omitted from the public open-runtime package; see https://xfermat.com/pricing.
"""

from __future__ import annotations

from fermat.bilinear import (
    alphaevolve_4x4_complex_matmul,
    bilinear_tensor_matmul,
    gauss_complex_matmul,
    load_alphaevolve_tensors,
    load_alphatensor_factorizations,
    winograd_strassen_matmul,
)
from fermat.engine import FermatEngine
from fermat.io_algebra import WinogradConv2d, flash_tiled_attention
from fermat.kv_quant import FermatKIVICache, QuantizedKVCache, chunked_prefill_with_cache, make_kivi_prompt_cache
from fermat.model import FermatBlock, FermatConfig, FermatModel, PreallocatedKVCache
from fermat.persistence import load_compressed_model, save_compressed_model
from fermat.rns_ozaki import CRTModularGEMM, OZAKI2_MODULI_24, OZAKI_SLICE_MODULI_11
from fermat.ssd_mamba import SSDLayer, ssd_chunked_scan
from fermat.structured import (
    FermatFinalNorm,
    FermatRegisterQuantLinear,
    HadamardQuantLinear,
    MonarchLinear,
    apply_inverse_hadamard,
    apply_randomized_hadamard,
    fast_walsh_hadamard,
    fused_swiglu_rht,
    get_kronecker_hadamard_base,
    gptq_quantize_linear,
    kronecker_hadamard_factor,
    register_quantized_matmul,
)
from fermat.ternary import OzakiHadamardTernaryLinear

__version__ = "1.1.0"

__all__ = [
    "CRTModularGEMM",
    "FermatBlock",
    "FermatConfig",
    "FermatEngine",
    "FermatFinalNorm",
    "FermatKIVICache",
    "FermatModel",
    "FermatRegisterQuantLinear",
    "HadamardQuantLinear",
    "MonarchLinear",
    "OZAKI2_MODULI_24",
    "OZAKI_SLICE_MODULI_11",
    "OzakiHadamardTernaryLinear",
    "PreallocatedKVCache",
    "QuantizedKVCache",
    "SSDLayer",
    "WinogradConv2d",
    "alphaevolve_4x4_complex_matmul",
    "apply_inverse_hadamard",
    "apply_randomized_hadamard",
    "bilinear_tensor_matmul",
    "chunked_prefill_with_cache",
    "fast_walsh_hadamard",
    "flash_tiled_attention",
    "fused_swiglu_rht",
    "gauss_complex_matmul",
    "get_kronecker_hadamard_base",
    "gptq_quantize_linear",
    "kronecker_hadamard_factor",
    "load_alphaevolve_tensors",
    "load_alphatensor_factorizations",
    "load_compressed_model",
    "make_kivi_prompt_cache",
    "register_quantized_matmul",
    "save_compressed_model",
    "ssd_chunked_scan",
    "winograd_strassen_matmul",
]
