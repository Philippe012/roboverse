"""Load-test any OpenAI-compatible chat endpoint: throughput and latency against concurrency."""

import argparse
import asyncio
import json
import statistics
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path

import httpx

PROMPT = (
    "Explain in three sentences why matrix multiplication is the core of transformer inference."
)
MAX_TOKENS = 128
CONCURRENCY = [1, 2, 4, 8]


async def one_request(client: httpx.AsyncClient, model: str | None) -> dict:
    body: dict = {
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": MAX_TOKENS,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if model:
        body["model"] = model
    start = time.perf_counter()
    ttft = None
    tokens = 0
    async with client.stream("POST", "/v1/chat/completions", json=body) as response:
        if not response.is_success:
            return {"ok": False, "status": response.status_code}
        async for line in response.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            choices = chunk.get("choices") or [{}]
            delta = choices[0].get("delta", {})
            if ttft is None and (delta.get("content") or delta.get("reasoning_content")):
                ttft = time.perf_counter() - start
            if usage := chunk.get("usage"):
                tokens = usage["completion_tokens"]
    return {"ok": True, "latency": time.perf_counter() - start, "ttft": ttft, "tokens": tokens}


def percentile(sorted_values: list[float], fraction: float) -> float:
    return sorted_values[max(0, round(fraction * len(sorted_values)) - 1)]


async def run_level(
    url: str, model: str | None, concurrency: int, requests: int, sample: Callable[[], float] | None
) -> dict:
    """Runs `requests` requests with `concurrency` in flight; `sample` reads VRAM in MiB."""
    peak_vram = 0.0
    done = asyncio.Event()

    async def watch_vram() -> None:
        nonlocal peak_vram
        while sample and not done.is_set():
            peak_vram = max(peak_vram, await asyncio.to_thread(sample))
            await asyncio.sleep(0.1)

    remaining = requests
    results: list[dict] = []
    async with httpx.AsyncClient(base_url=url, timeout=300) as client:

        async def worker() -> None:
            nonlocal remaining
            while remaining > 0:
                remaining -= 1
                results.append(await one_request(client, model))

        watcher = asyncio.create_task(watch_vram())
        start = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        wall = time.perf_counter() - start
        done.set()
        await watcher

    ok = [r for r in results if r["ok"]]
    latencies = sorted(r["latency"] for r in ok)
    ttfts = sorted(r["ttft"] for r in ok if r["ttft"] is not None)
    run = {
        "concurrency": concurrency,
        "requests": requests,
        "completed": len(ok),
        "failed": len(results) - len(ok),
        "throughput_tokens_per_s": sum(r["tokens"] for r in ok) / wall,
        "latency_p50_ms": 1000 * statistics.median(latencies) if ok else None,
        "latency_p95_ms": 1000 * percentile(latencies, 0.95) if ok else None,
        "ttft_p50_ms": 1000 * statistics.median(ttfts) if ttfts else None,
    }
    if sample:
        run["peak_vram_mib"] = peak_vram
    return run


async def run(url: str, model: str | None, sample: Callable[[], float] | None = None) -> list[dict]:
    runs = []
    for concurrency in CONCURRENCY:
        level = await run_level(url, model, concurrency, max(8, 4 * concurrency), sample)
        runs.append(level)
        print(
            f"concurrency {concurrency}: {level['throughput_tokens_per_s']:.1f} tokens/s, "
            f"p50 {level['latency_p50_ms']:.0f} ms, p95 {level['latency_p95_ms']:.0f} ms, "
            f"{level['failed']} failed"
        )
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", help="model name, for servers that require one")
    parser.add_argument("--label", required=True, help="server name stored with the results")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    runs = asyncio.run(run(args.url, args.model))
    out = args.out or Path("results") / f"{date.today()}-load-{args.label}.json"
    data = {"server": args.label, "model": args.model, "max_tokens": MAX_TOKENS, "load": runs}
    out.write_text(json.dumps(data, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
