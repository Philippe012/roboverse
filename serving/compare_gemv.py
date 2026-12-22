"""Compare the INT4 GEMV kernel with llama.cpp's Q4_0 matrix-vector product on the same shape.

Q4_0 stores 32 weights in 18 bytes (16 bytes of nibbles and an FP16 scale), the same layout as
gemv_int4 with group size 32, so both read the same number of bytes per row.
"""

import argparse
import json
import re
import subprocess
from datetime import date
from pathlib import Path

import torch
from triton.testing import do_bench

import roboverse
from roboverse import environment

ROWS, COLS = 4096, 14336
GROUP = 32


def bytes_moved() -> int:
    weights = ROWS * COLS // GROUP * 18
    return weights + 4 * (COLS + ROWS)


def run_backend_ops(binary: Path, mode: str, params: str) -> str:
    command = [binary, mode, "-o", "MUL_MAT", "-b", "CUDA0", "-p", params]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout


def llama_cpp_us(binary: Path) -> float:
    match = re.search(
        r"([\d.]+) us/run",
        run_backend_ops(binary, "perf", f"type_a=q4_0,type_b=f32,m={ROWS},n=1,k={COLS}"),
    )
    if not match:
        raise RuntimeError("test-backend-ops printed no MUL_MAT timing")
    return float(match[1])


def llama_cpp_passes(binary: Path) -> bool:
    """llama.cpp's own Q4_0 tests, which compare its CUDA results with its CPU backend.

    The timed shape is a performance case only, so the check covers every Q4_0 shape it tests.
    """
    output = run_backend_ops(binary, "test", "type_a=q4_0,type_b=f32")
    return "backends passed" in output and "FAIL" not in output


def roboverse_us() -> tuple[float, float]:
    """Median time in microseconds, and the max error against the dequantized product."""
    packed, scales = roboverse.quantize_int4(torch.randn(ROWS, COLS, device="cuda"), GROUP)
    x = torch.randn(COLS, device="cuda")
    expected = roboverse.dequantize_int4(packed, scales).double() @ x.double()
    error = (roboverse.gemv_int4(packed, scales, x, GROUP).double() - expected).abs().max().item()
    ms = do_bench(lambda: roboverse.gemv_int4(packed, scales, x, GROUP), return_mode="median")
    return 1000 * ms, error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test-backend-ops",
        type=Path,
        default=Path.home() / "src/llama.cpp-1.2.0/build/bin/test-backend-ops",
    )
    parser.add_argument(
        "--out", type=Path, default=Path(f"results/{date.today()}-gemv-vs-llama.json")
    )
    args = parser.parse_args()

    env = environment.query()
    ours_us, error = roboverse_us()
    theirs_us = llama_cpp_us(args.test_backend_ops)
    theirs_pass = llama_cpp_passes(args.test_backend_ops)
    tolerance = 1e-5 * COLS
    ok = error <= tolerance
    results = []
    for variant, us in [("roboverse_group_32", ours_us), ("llama_cpp_q4_0", theirs_us)]:
        gbs = bytes_moved() / us / 1e3
        percent = 100 * gbs / env["peak_bandwidth_gbs"]
        results.append(
            {
                "kernel": "gemv_int4",
                "variant": variant,
                "size": COLS,
                "rows": ROWS,
                "ms": us / 1000,
                "throughput": gbs,
                "unit": "GB/s",
                "percent_of_peak": percent,
                "percent_of_cublas": None,
                "max_error": error if variant.startswith("roboverse") else None,
                "tolerance": tolerance if variant.startswith("roboverse") else None,
                "check": "PASS" if (theirs_pass if variant.startswith("llama") else ok) else "FAIL",
            }
        )
        print(f"{variant:20} {us:8.1f} us  {gbs:6.1f} GB/s  {percent:.1f}% of peak")
    args.out.write_text(json.dumps({"environment": env, "results": results}, indent=2) + "\n")
    if not (ok and theirs_pass):
        raise SystemExit("a correctness check failed")


if __name__ == "__main__":
    main()
