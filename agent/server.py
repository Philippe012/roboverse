"""MCP server exposing Roboverse benchmarks, GPU telemetry and measured results as tools."""

import json
import subprocess
import tempfile
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from serving.gpu import Gpu

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "build" / "roboverse_bench"
KERNELS = ("vector_add", "gemm", "gemm_fp16", "softmax", "rmsnorm", "gemv_int4", "attention")
FIELDS = ("kernel", "variant", "size", "ms", "throughput", "unit", "percent_of_peak", "check")

mcp = MCPServer("roboverse")


def _summary(result: dict) -> dict:
    return {key: result[key] for key in FIELDS}


@mcp.tool()
def run_benchmark(kernel: str, sizes: list[int]) -> list[dict]:
    """Run one Roboverse kernel benchmark on the GPU and return the measured results.

    kernel is one of vector_add, gemm, gemm_fp16, softmax, rmsnorm, gemv_int4, attention.
    sizes are problem sizes such as [1024, 2048]; each must be between 1 and 8192.
    """
    if kernel not in KERNELS:
        raise ValueError(f"unknown kernel {kernel!r}; choose one of {', '.join(KERNELS)}")
    if not sizes or any(not 1 <= n <= 8192 for n in sizes):
        raise ValueError("sizes must be a non-empty list of integers from 1 to 8192")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "results.json"
        command = [BENCH, "--kernel", kernel, "--sizes", ",".join(map(str, sizes)), "--out", out]
        run = subprocess.run(command, capture_output=True, text=True, timeout=600, check=False)
        if not out.exists():
            raise RuntimeError(f"benchmark failed: {run.stderr.strip()}")
        return [_summary(r) for r in json.loads(out.read_text())["results"]]


@mcp.tool()
def gpu_telemetry() -> dict:
    """Read current GPU utilization, VRAM, temperature, power and clocks through NVML."""
    return Gpu().sample().as_dict()


@mcp.tool()
def query_results(kernel: str | None = None, variant: str | None = None) -> list[dict]:
    """Return the latest measured results saved in results/, optionally filtered.

    kernel names include gemm_fp32, gemm_fp16, softmax, rmsnorm, gemv_int4 and attention.
    Variants include naive, async, tensor_core, cutlass and cublas for GEMM; group_32, group_64
    and group_128 for gemv_int4; online and two_pass for softmax; fused for rmsnorm.
    """
    latest: dict[tuple, dict] = {}
    for path in sorted((ROOT / "results").glob("*.json")):
        for result in json.loads(path.read_text()).get("results", []):
            if "triton" not in path.name:
                latest[result["kernel"], result["variant"], result["size"]] = result
    return [
        _summary(r)
        for r in latest.values()
        if (kernel is None or r["kernel"] == kernel)
        and (variant is None or r["variant"] == variant)
    ]


if __name__ == "__main__":
    mcp.run()
