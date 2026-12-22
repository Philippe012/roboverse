import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TABLES = [
    ("docs/gemm.md", ["2026-12-21-all.json", "--kernels", "gemm_fp32,gemm_fp16"]),
    ("docs/gemm.md", ["2026-12-21-ncu-gemm.json"]),
    (
        "docs/llm_kernels.md",
        ["2026-12-21-all.json", "--kernels", "softmax,rmsnorm,gemv_int4,attention"],
    ),
    ("docs/triton.md", ["2026-12-22-triton.json"]),
    ("docs/serving.md", ["2026-12-22-serving.json"]),
    ("docs/serving.md", ["2026-12-22-gemv-vs-llama.json"]),
]


@pytest.mark.parametrize(("document", "arguments"), TABLES)
def test_tables_match_results(document: str, arguments: list[str]) -> None:
    results, *filters = arguments
    command = [sys.executable, ROOT / "tools/render_results.py", ROOT / "results" / results]
    table = subprocess.run([*command, *filters], capture_output=True, text=True, check=True).stdout
    assert table in (ROOT / document).read_text()
