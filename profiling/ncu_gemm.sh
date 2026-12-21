#!/usr/bin/env bash
# Profiles every GEMM variant once at N and writes results/<date>-ncu-gemm.json.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
n="${1:-4096}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

metrics=(
  gpu__time_duration.sum
  launch__registers_per_thread
  sm__warps_active.avg.pct_of_peak_sustained_active
  l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum
  l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum
  l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum
  smsp__inst_executed_op_shared_ld.sum
  lts__t_sector_hit_rate.pct
  dram__throughput.avg.pct_of_peak_sustained_elapsed
  sm__throughput.avg.pct_of_peak_sustained_elapsed
)

for kernel in gemm gemm_fp16; do
  ncu --csv --page raw --print-kernel-base demangled --metrics "$(IFS=,; echo "${metrics[*]}")" \
    "$root/build/roboverse_bench" --kernel "$kernel" --sizes "$n" \
    --batches 1 --launches 1 --warmup-ms 0 | sed -n '/^"ID"/,$p' > "$work/$kernel.csv"
done

python3 "$root/profiling/summarize_ncu.py" "$work/gemm.csv" "$work/gemm_fp16.csv" --size "$n" \
  --out "$root/results/$(date +%F)-ncu-gemm.json"
