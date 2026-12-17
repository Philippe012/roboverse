import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SOURCES = {
    "README.md": ["2026-12-17-all.json", "--sizes", "4096,8192,16777216"],
    "docs/gemm.md": ["2026-12-17-gemm.json"],
    "docs/llm_kernels.md": [
        "2026-12-17-all.json",
        "--kernels",
        "softmax,rmsnorm,gemv_int4,attention",
    ],
}


@pytest.mark.parametrize("document", SOURCES)
def test_tables_match_results(document: str) -> None:
    results, *filters = SOURCES[document]
    command = [sys.executable, ROOT / "tools/render_results.py", ROOT / "results" / results]
    table = subprocess.run([*command, *filters], capture_output=True, text=True, check=True).stdout
    assert table in (ROOT / document).read_text()
