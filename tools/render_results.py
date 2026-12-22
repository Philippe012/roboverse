"""Print a benchmark JSON file as a Markdown table, or update it in place in a document."""

import argparse
import json
import re
from pathlib import Path


def render_profiles(data: dict) -> str:
    env = data["environment"]
    lines = [
        f"{env['gpu']}, driver {env['driver']}, {env['ncu']}, N={data['size']}, "
        f"{env['timestamp'][:10]}, commit `{env['git_commit']}`.",
        "",
        "| Kernel | Variant | Time (ms) | Registers | Occupancy % | Shared wavefronts per load "
        "| L2 hit % | DRAM % | SM % |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in data["profiles"]:
        loads = p["shared_load_instructions"]
        wavefronts = f"{p['shared_load_wavefronts'] / loads:.2f}" if loads else "-"
        lines.append(
            f"| {p['kernel']} | {p['variant']} | {p['duration_us'] / 1000:.2f} "
            f"| {p['registers_per_thread']:.0f} | {p['achieved_occupancy_pct']:.1f} | {wavefronts} "
            f"| {p['l2_hit_rate_pct']:.1f} | {p['dram_throughput_pct']:.1f} "
            f"| {p['sm_throughput_pct']:.1f} |"
        )
    return "\n".join(lines)


def render_serving(data: dict) -> str:
    env = data["environment"]
    lines = [
        f"{data['model']} on {env['gpu']}, driver {env['driver']}, {env['timestamp'][:10]}, "
        f"commit `{env['git_commit']}`.",
        "",
        "| Measure | Value |",
        "|---|---:|",
        f"| Prompt processing (512 tokens) | {data['prompt_tokens_per_s']:,.0f} tokens/s |",
        f"| Decode (128 tokens) | {data['decode_tokens_per_s']:.1f} tokens/s |",
        f"| Decode without CUDA Graphs | {data['decode_tokens_per_s_without_cuda_graphs']:.1f} "
        "tokens/s |",
        f"| Decode ceiling (model bytes at peak bandwidth) | "
        f"{data['decode_ceiling_tokens_per_s']:.1f} tokens/s |",
        f"| Time to first token, one request | {data['ttft_ms']:.0f} ms |",
        f"| Peak VRAM under load | {data['vram_used_mib']:,.0f} MiB |",
        "",
        "| Concurrency | Requests | Failed | Tokens/s | p50 latency (ms) | p95 latency (ms) "
        "| p50 TTFT (ms) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in data["load"]:
        lines.append(
            f"| {r['concurrency']} | {r['requests']} | {r['failed']} "
            f"| {r['throughput_tokens_per_s']:.1f} | {r['latency_p50_ms']:,.0f} "
            f"| {r['latency_p95_ms']:,.0f} | {r['ttft_p50_ms']:,.0f} |"
        )
    return "\n".join(lines)


def selected(
    result: dict, sizes: set[int] | None, kernels: set[str] | None, pick: list[str]
) -> bool:
    key = f"{result['kernel']}/{result['variant']}/{result['size']}"
    if pick:
        return key in pick
    return (not sizes or result["size"] in sizes) and (not kernels or result["kernel"] in kernels)


def render(
    path: Path, sizes: set[int] | None, kernels: set[str] | None, pick: list[str] | None = None
) -> str:
    data = json.loads(path.read_text())
    if "profiles" in data:
        return render_profiles(data)
    if "load" in data:
        return render_serving(data)
    env = data["environment"]
    lines = [
        f"{env['gpu']}, driver {env['driver']}, CUDA {env['cuda']}, "
        + (f"{env['power_limit_w']} W limit, " if env.get("power_limit_w") else "")
        + f"{env['timestamp'][:10]}, commit `{env['git_commit']}`.",
        "",
        "| Kernel | Variant | N | Time (ms) | Throughput | % of peak | % of cuBLAS | Check |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    rows = data["results"]
    if pick:
        rows = sorted(
            (r for r in rows if selected(r, None, None, pick)),
            key=lambda r: pick.index(f"{r['kernel']}/{r['variant']}/{r['size']}"),
        )
    for r in rows:
        if not selected(r, sizes, kernels, pick or []):
            continue
        cublas = r["percent_of_cublas"]
        lines.append(
            f"| {r['kernel']} | {r['variant']} | {r['size']} | {r['ms']:.3f} "
            f"| {r['throughput']:,.0f} {r['unit']} | {r['percent_of_peak']:.1f} "
            f"| {'-' if cublas is None else f'{cublas:.1f}'} | {r['check']} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--sizes", type=lambda text: {int(n) for n in text.split(",")})
    parser.add_argument("--kernels", type=lambda text: set(text.split(",")))
    parser.add_argument("--pick", type=lambda text: text.split(","), help="kernel/variant/size,...")
    parser.add_argument("--update", type=Path, help="document with results:begin/end markers")
    parser.add_argument("--block", default="results", help="marker name, as in <name>:begin")
    args = parser.parse_args()

    table = render(args.results, args.sizes, args.kernels, args.pick)
    if args.update is None:
        print(table)
        return
    text = args.update.read_text()
    pattern = rf"(<!-- {args.block}:begin -->\n).*?(<!-- {args.block}:end -->)"
    updated, count = re.subn(pattern, lambda m: m[1] + table + "\n" + m[2], text, flags=re.S)
    if count != 1:
        raise SystemExit(f"{args.update}: expected one {args.block} block, found {count}")
    args.update.write_text(updated)


if __name__ == "__main__":
    main()
