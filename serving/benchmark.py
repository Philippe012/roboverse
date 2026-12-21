"""Measure the served model: llama-bench speeds, then latency and throughput through the gateway.

The GPU holds one copy of the model, so llama-bench runs first and the servers start after it.
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import httpx

from roboverse import environment
from serving import loadtest
from serving.gpu import Gpu

ROOT = Path(__file__).resolve().parent.parent


def llama_bench(binary: Path, model: Path, cuda_graphs: bool) -> dict[str, float]:
    env = {**os.environ, "GGML_CUDA_DISABLE_GRAPHS": "0" if cuda_graphs else "1"}
    command = [
        binary,
        "-m",
        model,
        "-ngl",
        "99",
        "-fa",
        "1",
        "-p",
        "512",
        "-n",
        "128",
        "-r",
        "5",
        "-o",
        "json",
    ]
    runs = json.loads(
        subprocess.run(command, env=env, capture_output=True, text=True, check=True).stdout
    )
    return {("prompt" if r["n_prompt"] else "decode"): r["avg_ts"] for r in runs}


def wait_ready(url: str, timeout_s: float = 180) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            if httpx.get(url, timeout=2).is_success:
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise RuntimeError(f"{url} did not become ready")


@contextmanager
def servers(llama_dir: Path, model: Path) -> Iterator[str]:
    llama = subprocess.Popen(
        [ROOT / "serving/run_llama_server.sh"],
        env={**os.environ, "LLAMA_DIR": str(llama_dir), "MODEL": str(model)},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    gateway = None
    try:
        wait_ready("http://127.0.0.1:8080/health")
        gateway = subprocess.Popen(
            [sys.executable, "-m", "serving.gateway"],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        wait_ready("http://127.0.0.1:8000/health")
        yield "http://127.0.0.1:8000"
    finally:
        for process in (gateway, llama):
            if process:
                process.terminate()
                process.wait(timeout=30)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-dir", type=Path, default=Path.home() / "src/llama.cpp-1.2.0")
    parser.add_argument(
        "--model", type=Path, default=Path.home() / "models/NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf"
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results" / f"{date.today()}-serving.json"
    )
    args = parser.parse_args()

    env = environment.query()
    bench = args.llama_dir / "build/bin/llama-bench"
    with_graphs = llama_bench(bench, args.model, cuda_graphs=True)
    without_graphs = llama_bench(bench, args.model, cuda_graphs=False)
    print(
        f"llama-bench: prompt {with_graphs['prompt']:.0f} tokens/s, decode "
        f"{with_graphs['decode']:.1f} tokens/s ({without_graphs['decode']:.1f} without CUDA "
        "Graphs)"
    )

    gpu = Gpu()
    with servers(args.llama_dir, args.model) as url:
        runs = asyncio.run(loadtest.run(url, None, lambda: gpu.sample().memory_used_mib))

    model_bytes = args.model.stat().st_size
    data = {
        "environment": env,
        "model": args.model.name,
        "model_bytes": model_bytes,
        "prompt_tokens_per_s": with_graphs["prompt"],
        "decode_tokens_per_s": with_graphs["decode"],
        "decode_tokens_per_s_without_cuda_graphs": without_graphs["decode"],
        "decode_ceiling_tokens_per_s": env["peak_bandwidth_gbs"] * 1e9 / model_bytes,
        "vram_used_mib": max(r["peak_vram_mib"] for r in runs),
        "ttft_ms": runs[0]["ttft_p50_ms"],
        "max_tokens": loadtest.MAX_TOKENS,
        "load": runs,
    }
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
