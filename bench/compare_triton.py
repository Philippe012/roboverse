"""Benchmark the CUDA kernels and their Triton versions side by side and write results JSON."""

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from triton.testing import do_bench

import roboverse
from roboverse import environment, triton_ops

GEMM_SIZES = [1024, 2048, 4096]
ROW_COLS = [1024, 4096, 32768]
ROW_ELEMENTS = 1 << 24
GEMV_SIZES = [4096, 8192]
GROUP_SIZE = 128


@dataclass
class Case:
    kernel: str
    variant: str
    size: int
    run: Callable[[], torch.Tensor]
    expected: torch.Tensor
    tolerance: float
    work: float
    unit: str


def check(case: Case) -> tuple[float, str]:
    error = (case.run().double() - case.expected.double()).abs().max().item()
    return error, "PASS" if error <= case.tolerance else "FAIL"


def gemm_cases(n: int) -> list[Case]:
    """FP32 variants are checked against float64. FP16 variants are checked against cuBLAS, as
    in the C++ runner, and cuBLAS against float64 with twice the bound: Ampere Tensor Cores
    truncate rather than round when they add FP32 partial sums."""
    eps = torch.finfo(torch.float32).eps
    cases = []
    for dtype, kernel, cuda_variant, cuda_op in [
        (torch.float32, "gemm_fp32", "cuda_async", lambda a, b: roboverse.gemm(a, b, "async")),
        (torch.float16, "gemm_fp16", "cuda_tensor_core", roboverse.gemm_fp16),
    ]:
        a = (torch.rand(n, n, device="cuda") * 2 - 1).to(dtype)
        b = (torch.rand(n, n, device="cuda") * 2 - 1).to(dtype)
        exact = a.double() @ b.double()

        def cublas(a: torch.Tensor = a, b: torch.Tensor = b) -> torch.Tensor:
            return torch.mm(a, b, out_dtype=torch.float32)

        tensor_core = dtype == torch.float16
        reference = cublas() if tensor_core else exact
        ops = {
            cuda_variant: (lambda op=cuda_op, a=a, b=b: op(a, b), reference, 2 * n * eps),
            "triton": (lambda a=a, b=b: triton_ops.matmul(a, b), reference, 2 * n * eps),
            "cublas": (cublas, exact, (4 if tensor_core else 2) * n * eps),
        }
        for variant, (run, expected, tolerance) in ops.items():
            cases.append(Case(kernel, variant, n, run, expected, tolerance, 2 * n**3, "GFLOP/s"))
    return cases


def row_cases(cols: int) -> list[Case]:
    rows = ROW_ELEMENTS // cols
    x = torch.randn(rows, cols, device="cuda")
    weight = torch.randn(cols, device="cuda")
    softmax_bytes = rmsnorm_bytes = 2 * x.numel() * 4
    softmax_expected = torch.softmax(x.double(), dim=-1)
    rmsnorm_expected = F.rms_norm(x.double(), (cols,), weight.double(), eps=1e-6)
    return [
        Case(
            "softmax",
            "cuda_online",
            cols,
            lambda: roboverse.softmax(x, True),
            softmax_expected,
            1e-6,
            softmax_bytes,
            "GB/s",
        ),
        Case(
            "softmax",
            "triton",
            cols,
            lambda: triton_ops.softmax(x),
            softmax_expected,
            1e-6,
            softmax_bytes,
            "GB/s",
        ),
        Case(
            "softmax",
            "torch",
            cols,
            lambda: torch.softmax(x, dim=-1),
            softmax_expected,
            1e-6,
            softmax_bytes,
            "GB/s",
        ),
        Case(
            "rmsnorm",
            "cuda",
            cols,
            lambda: roboverse.rmsnorm(x, weight),
            rmsnorm_expected,
            1e-4,
            rmsnorm_bytes,
            "GB/s",
        ),
        Case(
            "rmsnorm",
            "triton",
            cols,
            lambda: triton_ops.rmsnorm(x, weight),
            rmsnorm_expected,
            1e-4,
            rmsnorm_bytes,
            "GB/s",
        ),
        Case(
            "rmsnorm",
            "torch",
            cols,
            lambda: F.rms_norm(x, (cols,), weight, eps=1e-6),
            rmsnorm_expected,
            1e-4,
            rmsnorm_bytes,
            "GB/s",
        ),
    ]


def gemv_cases(n: int) -> list[Case]:
    packed, scales = roboverse.quantize_int4(torch.randn(n, n, device="cuda"), GROUP_SIZE)
    x = torch.randn(n, device="cuda")
    expected = roboverse.dequantize_int4(packed, scales).double() @ x.double()
    traffic = packed.numel() * 4 + scales.numel() * 2 + x.numel() * 4 + n * 4
    tolerance = 1e-5 * n
    return [
        Case(
            "gemv_int4",
            "cuda",
            n,
            lambda: roboverse.gemv_int4(packed, scales, x, GROUP_SIZE),
            expected,
            tolerance,
            traffic,
            "GB/s",
        ),
        Case(
            "gemv_int4",
            "triton",
            n,
            lambda: triton_ops.gemv_int4(packed, scales, x, GROUP_SIZE),
            expected,
            tolerance,
            traffic,
            "GB/s",
        ),
    ]


def measure(case: Case, env: dict) -> dict:
    error, status = check(case)
    ms = do_bench(case.run, warmup=100, rep=500, return_mode="median")
    rate = case.work / ms / 1e6
    peak = {
        "gemm_fp32": env["peak_fp32_gflops"],
        "gemm_fp16": env["peak_fp16_tensor_gflops"],
    }.get(case.kernel, env["peak_bandwidth_gbs"])
    return {
        "kernel": case.kernel,
        "variant": case.variant,
        "size": case.size,
        "ms": ms,
        "throughput": rate,
        "unit": case.unit,
        "percent_of_peak": 100 * rate / peak,
        "percent_of_cublas": None,
        "max_error": error,
        "tolerance": case.tolerance,
        "check": status,
    }


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    env = environment.query()
    groups = [gemm_cases(n) for n in GEMM_SIZES]
    groups += [row_cases(cols) for cols in ROW_COLS]
    groups += [gemv_cases(n) for n in GEMV_SIZES]

    results = []
    for case in (case for cases in groups for case in cases):
        r = measure(case, env)
        results.append(r)
        print(
            f"{r['kernel']:10} {r['variant']:17} {r['size']:6} {r['ms']:9.3f} ms "
            f"{r['throughput']:9.1f} {r['unit']:8} {r['check']}"
        )
    cublas = {(r["kernel"], r["size"]): r["ms"] for r in results if r["variant"] == "cublas"}
    for r in results:
        if (r["kernel"], r["size"]) in cublas:
            r["percent_of_cublas"] = 100 * cublas[r["kernel"], r["size"]] / r["ms"]
    args.out.write_text(json.dumps({"environment": env, "results": results}, indent=2) + "\n")
    if any(r["check"] != "PASS" for r in results):
        raise SystemExit("some kernels failed their correctness check")


if __name__ == "__main__":
    main()
