import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def bench() -> Path:
    if (
        shutil.which("nvidia-smi") is None
        or subprocess.run(["nvidia-smi", "-L"], capture_output=True, check=False).returncode
    ):
        pytest.skip("no NVIDIA GPU")
    binary = ROOT / "build" / "roboverse_bench"
    if not binary.exists():
        pytest.skip("build/roboverse_bench has not been built")
    return binary
