"""Prometheus exporter for NVML GPU telemetry, read on every scrape."""

import os
import time
from collections.abc import Iterator

from prometheus_client import REGISTRY, start_http_server
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import Collector

from serving.gpu import Gpu

METRICS = {
    "utilization_pct": ("roboverse_gpu_utilization_percent", "GPU utilization"),
    "memory_used_mib": ("roboverse_gpu_memory_used_mib", "VRAM in use"),
    "memory_total_mib": ("roboverse_gpu_memory_total_mib", "Total VRAM"),
    "temperature_c": ("roboverse_gpu_temperature_celsius", "GPU temperature"),
    "power_w": ("roboverse_gpu_power_watts", "Board power draw"),
    "power_limit_w": ("roboverse_gpu_power_limit_watts", "Enforced power limit"),
    "sm_clock_mhz": ("roboverse_gpu_sm_clock_mhz", "SM clock"),
    "memory_clock_mhz": ("roboverse_gpu_memory_clock_mhz", "Memory clock"),
}


class GpuCollector(Collector):
    def __init__(self, gpu: Gpu) -> None:
        self._gpu = gpu

    def collect(self) -> Iterator[GaugeMetricFamily]:
        sample = self._gpu.sample().as_dict()
        for field, (name, description) in METRICS.items():
            if sample[field] is None:
                continue
            family = GaugeMetricFamily(name, description, labels=["gpu"])
            family.add_metric([sample["gpu"]], sample[field])
            yield family


def main() -> None:
    REGISTRY.register(GpuCollector(Gpu()))
    start_http_server(int(os.environ.get("ROBOVERSE_EXPORTER_PORT", "9400")))
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
