#!/usr/bin/env bash
# Records a timeline of one benchmark run and writes a kernel summary to profiling/summaries/.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
kernel="${1:-gemm}"
sizes="${2:-4096}"
report="$root/build/nsys-$kernel"
mkdir -p "$root/profiling/summaries"

nsys profile --force-overwrite true --trace cuda --output "$report" \
  "$root/build/roboverse_bench" --kernel "$kernel" --sizes "$sizes"
nsys stats --report cuda_gpu_kern_sum --format csv --output "$root/profiling/summaries/$kernel" \
  "$report.nsys-rep"
