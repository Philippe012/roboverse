"""Device peaks and run metadata in the same form as the C++ benchmark runner writes."""

import subprocess
from datetime import UTC, datetime

from cuda.bindings import runtime


def _attribute(attribute: runtime.cudaDeviceAttr, device: int) -> int:
    error, value = runtime.cudaDeviceGetAttribute(attribute, device)
    if error != runtime.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaDeviceGetAttribute({attribute.name}) failed: {error.name}")
    return value


def _run(*command: str) -> str:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else ""


def _optional_float(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def query(device: int = 0) -> dict:
    attr = runtime.cudaDeviceAttr
    major = _attribute(attr.cudaDevAttrComputeCapabilityMajor, device)
    minor = _attribute(attr.cudaDevAttrComputeCapabilityMinor, device)
    sms = _attribute(attr.cudaDevAttrMultiProcessorCount, device)
    core_hz = 1e3 * _attribute(attr.cudaDevAttrClockRate, device)
    memory_hz = 1e3 * _attribute(attr.cudaDevAttrMemoryClockRate, device)
    bus_bytes = _attribute(attr.cudaDevAttrGlobalMemoryBusWidth, device) / 8
    ampere_a100 = (major, minor) == (8, 0)
    cores_per_sm = 64 if major == 7 or ampere_a100 else 128
    tensor_flops_per_clock = 2048 if ampere_a100 else 1024

    smi = _run(
        "nvidia-smi",
        f"--id={device}",
        "--query-gpu=name,driver_version,power.limit,power.default_limit",
        "--format=csv,noheader,nounits",
    ).split(", ")
    _, version = runtime.cudaRuntimeGetVersion()
    power, default_power = (_optional_float(v) for v in smi[2:4])
    return {
        "timestamp": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": _run("git", "rev-parse", "--short", "HEAD"),
        "gpu": smi[0],
        "driver": smi[1],
        "cuda": f"{version // 1000}.{version % 1000 // 10}",
        "peak_fp32_gflops": 2 * sms * cores_per_sm * core_hz / 1e9,
        "peak_fp16_tensor_gflops": sms * tensor_flops_per_clock * core_hz / 1e9,
        "peak_bandwidth_gbs": 2 * memory_hz * bus_bytes / 1e9,
        "power_limit_w": power,
        "default_power_limit_w": default_power,
        "power_capped": power is not None and default_power is not None and power < default_power,
    }
