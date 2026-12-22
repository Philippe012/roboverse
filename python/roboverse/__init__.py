"""PyTorch bindings for the Roboverse CUDA kernels."""

import torch  # noqa: F401  loads libtorch before the extension that links against it

from roboverse._C import (
    attention_causal,
    gemm,
    gemm_fp16,
    gemm_variants,
    gemv_int4,
    rmsnorm,
    rmsnorm_residual,
    softmax,
)
from roboverse.quant import dequantize_int4, quantize_int4

__all__ = [
    "attention_causal",
    "dequantize_int4",
    "gemm",
    "gemm_fp16",
    "gemm_variants",
    "gemv_int4",
    "quantize_int4",
    "rmsnorm",
    "rmsnorm_residual",
    "softmax",
]
