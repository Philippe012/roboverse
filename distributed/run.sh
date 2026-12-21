#!/usr/bin/env bash
# Runs the AllReduce benchmark and the DDP example on every GPU of this machine.
set -euo pipefail

cd "$(dirname "$0")/.."
gpus="${GPUS:-$(nvidia-smi -L | wc -l)}"
torchrun --standalone --nproc-per-node="$gpus" distributed/allreduce.py
torchrun --standalone --nproc-per-node="$gpus" distributed/ddp_train.py
