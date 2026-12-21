"""Reduce Nsight Compute raw CSV exports to one row of metrics per GEMM variant."""

import argparse
import csv
import json
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

VARIANTS = [
    (r"\bnaive_kernel\b", "naive"),
    (r"\btiled_kernel\b", "tiled"),
    (r"\bregtile_1d_kernel\b", "regtile_1d"),
    (r"\bregtile_2d_kernel\b", "regtile_2d"),
    (r"\bvectorized_kernel\b", "vectorized"),
    (r"RowMajorLayout", "async"),
    (r"WarpTiledLayout", "warp_tiled"),
    (r"\btensor_core_kernel\b", "tensor_core"),
    (r"\bcutlass::Kernel<", "cutlass"),
]
METRICS = {
    "gpu__time_duration.sum": "duration_us",
    "launch__registers_per_thread": "registers_per_thread",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "achieved_occupancy_pct",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum": "shared_load_bank_conflicts",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum": "shared_store_bank_conflicts",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum": "shared_load_wavefronts",
    "smsp__inst_executed_op_shared_ld.sum": "shared_load_instructions",
    "lts__t_sector_hit_rate.pct": "l2_hit_rate_pct",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": "dram_throughput_pct",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": "sm_throughput_pct",
}
SUITES = {"gemm": "gemm_fp32", "gemm_fp16": "gemm_fp16"}


def variant_of(kernel_name: str) -> str:
    for pattern, variant in VARIANTS:
        if re.search(pattern, kernel_name):
            return variant
    return "cublas"


def number(text: str) -> float:
    return float(text.replace(",", ""))


def read_profiles(path: Path) -> list[dict]:
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    units = rows[0]
    by_variant: dict[str, dict] = {}
    for row in rows[1:]:
        metrics = {}
        for metric, name in METRICS.items():
            value = number(row[metric])
            metrics[name] = value / 1000 if units[metric] == "ns" else value
        # The last launch of a variant is the timed one; earlier ones are warmup.
        by_variant[variant_of(row["Kernel Name"])] = {"kernel_name": row["Kernel Name"], **metrics}
    return [{"kernel": SUITES[path.stem], "variant": v, **m} for v, m in by_variant.items()]


def environment() -> dict:
    fields = "name,driver_version"
    gpu, driver = (
        subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.strip()
        .split(", ")
    )
    ncu = subprocess.run(["ncu", "--version"], capture_output=True, text=True, check=True)
    return {
        "timestamp": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu": gpu,
        "driver": driver,
        "ncu": "Nsight Compute " + re.search(r"Version (\S+)", ncu.stdout)[1],
        "git_commit": subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="+")
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    profiles = [profile for path in args.csv for profile in read_profiles(path)]
    data = {"environment": environment(), "size": args.size, "profiles": profiles}
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    print(f"wrote {len(profiles)} profiles to {args.out}")


if __name__ == "__main__":
    main()
