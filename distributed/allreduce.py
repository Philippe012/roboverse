"""NCCL AllReduce bandwidth, reported like nccl-tests. Launch with torchrun."""

import argparse
import json
import os
from datetime import date
from pathlib import Path

import torch
import torch.distributed as dist

SIZES_MIB = [1, 4, 16, 64, 256, 1024]


def bus_bandwidth_factor(world: int) -> float:
    return 2 * (world - 1) / world


def measure(size_mib: int, iterations: int) -> float:
    """Median seconds per all_reduce of size_mib MiB of FP32."""
    tensor = torch.ones(size_mib * 2**20 // 4, device="cuda")
    for _ in range(5):
        dist.all_reduce(tensor)
    torch.cuda.synchronize()
    times = []
    for _ in range(iterations):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        dist.all_reduce(tensor)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / 1000)
    tensor.fill_(1.0)
    dist.all_reduce(tensor)
    if not bool((tensor == dist.get_world_size()).all()):
        raise RuntimeError("all_reduce did not sum the ranks correctly")
    return sorted(times)[len(times) // 2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))

    rows = []
    for size in SIZES_MIB:
        seconds = measure(size, args.iterations)
        algbw = size * 2**20 / seconds / 1e9
        rows.append(
            {
                "size_mib": size,
                "ms": 1000 * seconds,
                "algbw_gbs": algbw,
                "busbw_gbs": algbw * bus_bandwidth_factor(world),
            }
        )
        if rank == 0:
            print(
                f"{size:6} MiB  {1000 * seconds:8.3f} ms  algbw {algbw:7.2f} GB/s  "
                f"busbw {rows[-1]['busbw_gbs']:7.2f} GB/s"
            )

    if rank == 0:
        out = args.out or Path("results") / f"{date.today()}-allreduce-{world}gpu.json"
        data = {
            "gpu": torch.cuda.get_device_name(),
            "world_size": world,
            "nccl": ".".join(map(str, torch.cuda.nccl.version())),
            "results": rows,
        }
        out.write_text(json.dumps(data, indent=2) + "\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
