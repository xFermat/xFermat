"""xFermat Open Runtime (`v1.9.0`): Apple Silicon Metal Kernels, KIVI KV Cache & Safetensors Inference.

Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE): free for personal,
academic, and internal corporate evaluation and use.

Note: Proprietary `xFermat Studio`, offline compression (`surgery`, `codebook`), `distill`, and
`speculative` modules, and Private Document Appliance deployments are commercial software of
aopas software development and are omitted from this package; see https://xfermat.com/pricing.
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
from fermat.doc_cache import (
    DEFAULT_MAX_BYTES,
    DocCacheEntry,
    DocCacheError,
    DocCacheSecurityError,
    DocCacheStats,
    DocumentKVStore,
    default_cache_dir,
    make_document_key,
    read_safetensors_bytes,
    restore_prompt_cache,
    snapshot_prompt_cache,
    validate_key,
    write_safetensors_bytes,
)
from fermat.engine import FermatEngine
from fermat.io_algebra import WinogradConv2d, flash_tiled_attention
from fermat.kv_quant import (
    ChainedPrefixKVCache,
    FermatKIVICache,
    QuantizedKVCache,
    SharedPrefixKVCache,
    chunked_prefill_with_cache,
    make_kivi_prompt_cache,
    make_kvtuner_prompt_cache,
    merge_flash_lse,
    score_kvtuner_layer_sensitivities,
)
from fermat.labs import (
    EXPERIMENTAL_MODULES,
    LabModuleInfo,
    describe_labs,
    is_lab_symbol,
    lab_exports,
    list_labs,
    load_lab,
)
from fermat.mlx_plugin import (
    ContinuousBatchEngine,
    FermatPluginReport,
    LayerPlan,
    LinearWrapStats,
    MultiDocChainedScheduler,
    ScheduledClientResult,
    SharedPrefixSlotScheduler,
    attach_fermat_kv,
    classify_cache_entry,
    find_decoder_layers,
    inspect_mlx_model,
    kv_cache_nbytes,
    make_chained_prefix_cache,
    make_shared_prefix_cache,
    prefill_prefix_segment,
    wrap_linear_with_fermat,
)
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

__version__ = "1.9.0"

__all__ = [
    "CRTModularGEMM",
    "ChainedPrefixKVCache",
    "ContinuousBatchEngine",
    "DEFAULT_MAX_BYTES",
    "DocCacheEntry",
    "DocCacheError",
    "DocCacheSecurityError",
    "DocCacheStats",
    "DocumentKVStore",
    "EXPERIMENTAL_MODULES",
    "FermatBlock",
    "FermatConfig",
    "FermatEngine",
    "FermatFinalNorm",
    "FermatKIVICache",
    "FermatModel",
    "FermatPluginReport",
    "FermatRegisterQuantLinear",
    "HadamardQuantLinear",
    "LabModuleInfo",
    "LayerPlan",
    "LinearWrapStats",
    "MonarchLinear",
    "MultiDocChainedScheduler",
    "OZAKI2_MODULI_24",
    "OZAKI_SLICE_MODULI_11",
    "OzakiHadamardTernaryLinear",
    "PreallocatedKVCache",
    "QuantizedKVCache",
    "SSDLayer",
    "ScheduledClientResult",
    "SharedPrefixKVCache",
    "SharedPrefixSlotScheduler",
    "WinogradConv2d",
    "alphaevolve_4x4_complex_matmul",
    "apply_inverse_hadamard",
    "apply_randomized_hadamard",
    "attach_fermat_kv",
    "bilinear_tensor_matmul",
    "chunked_prefill_with_cache",
    "classify_cache_entry",
    "default_cache_dir",
    "describe_labs",
    "fast_walsh_hadamard",
    "find_decoder_layers",
    "flash_tiled_attention",
    "fused_swiglu_rht",
    "gauss_complex_matmul",
    "get_kronecker_hadamard_base",
    "gptq_quantize_linear",
    "inspect_mlx_model",
    "is_lab_symbol",
    "kronecker_hadamard_factor",
    "kv_cache_nbytes",
    "lab_exports",
    "list_labs",
    "load_alphaevolve_tensors",
    "load_alphatensor_factorizations",
    "load_compressed_model",
    "load_lab",
    "make_chained_prefix_cache",
    "make_document_key",
    "make_kivi_prompt_cache",
    "make_kvtuner_prompt_cache",
    "make_shared_prefix_cache",
    "merge_flash_lse",
    "prefill_prefix_segment",
    "read_safetensors_bytes",
    "register_quantized_matmul",
    "restore_prompt_cache",
    "save_compressed_model",
    "score_kvtuner_layer_sensitivities",
    "snapshot_prompt_cache",
    "ssd_chunked_scan",
    "validate_key",
    "winograd_strassen_matmul",
    "wrap_linear_with_fermat",
    "write_safetensors_bytes",
]
