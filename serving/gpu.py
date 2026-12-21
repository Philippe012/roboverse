"""GPU telemetry read through NVML."""

from collections.abc import Callable
from dataclasses import asdict, dataclass

import pynvml


@dataclass
class GpuSample:
    gpu: str
    utilization_pct: float
    memory_used_mib: float
    memory_total_mib: float
    temperature_c: float
    power_w: float | None
    power_limit_w: float | None
    sm_clock_mhz: float
    memory_clock_mhz: float

    def as_dict(self) -> dict:
        return asdict(self)


def _optional(read: Callable[[], float]) -> float | None:
    try:
        return read()
    except pynvml.NVMLError:
        return None


class Gpu:
    """One NVML device. Fields the driver does not expose, such as power under WSL, are None."""

    def __init__(self, index: int = 0) -> None:
        pynvml.nvmlInit()
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        self.name = pynvml.nvmlDeviceGetName(self._handle)

    def sample(self) -> GpuSample:
        h = self._handle
        memory = pynvml.nvmlDeviceGetMemoryInfo(h)
        power = _optional(lambda: pynvml.nvmlDeviceGetPowerUsage(h) / 1000)
        limit = _optional(lambda: pynvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1000)
        return GpuSample(
            gpu=self.name,
            utilization_pct=pynvml.nvmlDeviceGetUtilizationRates(h).gpu,
            memory_used_mib=memory.used / 2**20,
            memory_total_mib=memory.total / 2**20,
            temperature_c=pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU),
            power_w=power,
            power_limit_w=limit,
            sm_clock_mhz=pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM),
            memory_clock_mhz=pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM),
        )

    def free_vram_mib(self) -> float:
        return pynvml.nvmlDeviceGetMemoryInfo(self._handle).free / 2**20
