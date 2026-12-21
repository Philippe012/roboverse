"""Print a benchmark JSON file as a Markdown table, or update it in place in a document."""

import argparse
import json
import re
from pathlib import Path


def render(path: Path, sizes: set[int] | None, kernels: set[str] | None) -> str:
    data = json.loads(path.read_text())
    env = data["environment"]
    lines = [
        f"{env['gpu']}, driver {env['driver']}, CUDA {env['cuda']}, {env['power_limit_w']} W "
        f"limit, {env['timestamp'][:10]}, commit `{env['git_commit']}`.",
        "",
        "| Kernel | Variant | N | Time (ms) | Throughput | % of peak | % of cuBLAS | Check |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in data["results"]:
        if sizes and r["size"] not in sizes or kernels and r["kernel"] not in kernels:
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
    parser.add_argument("--update", type=Path, help="document with results:begin/end markers")
    args = parser.parse_args()

    table = render(args.results, args.sizes, args.kernels)
    if args.update is None:
        print(table)
        return
    text = args.update.read_text()
    pattern = r"(<!-- results:begin -->\n).*?(<!-- results:end -->)"
    updated, count = re.subn(pattern, lambda m: m[1] + table + "\n" + m[2], text, flags=re.S)
    if count != 1:
        raise SystemExit(f"{args.update}: expected one results block, found {count}")
    args.update.write_text(updated)


if __name__ == "__main__":
    main()
