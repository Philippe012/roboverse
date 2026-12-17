import json
import subprocess
from pathlib import Path

import pytest

CASES = {
    "vector_add": "1,255,100000",
    "gemm": "1,7,63,65,129,1000,1022",
    "gemm_fp16": "1,7,16,65,129,1000,1001,1022",
    "softmax": "255,257,1000",
    "rmsnorm": "255,257,1000",
    "gemv_int4": "32,96,1056",
    "attention": "1,31,65,100,257",
}


@pytest.mark.parametrize("kernel", CASES)
def test_kernel_matches_reference(bench: Path, tmp_path: Path, kernel: str) -> None:
    out = tmp_path / "results.json"
    command = [bench, "--kernel", kernel, "--sizes", CASES[kernel], "--out", out]
    run = subprocess.run(
        [*command, "--batches", "1", "--launches", "1"], capture_output=True, text=True, check=False
    )
    assert run.returncode == 0, run.stdout + run.stderr

    results = json.loads(out.read_text())["results"]
    assert {r["size"] for r in results} == {int(n) for n in CASES[kernel].split(",")}
    assert all(r["check"] == "PASS" for r in results)


def test_unknown_kernel_is_rejected(bench: Path) -> None:
    assert subprocess.run([bench, "--kernel", "nope"], capture_output=True).returncode == 2
