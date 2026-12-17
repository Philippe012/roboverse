#pragma once

#include <string>

#include "roboverse/error.h"

namespace roboverse {

struct DeviceInfo {
  std::string name;
  int cc_major;
  int cc_minor;
  int sm_count;
  int fp32_cores;
  double peak_bandwidth_gbs;
  double peak_fp32_gflops;
  double peak_fp16_tensor_gflops;
  cudaDeviceProp properties;
};

inline int fp32_cores_per_sm(int major, int minor) {
  return (major == 7 || (major == 8 && minor == 0)) ? 64 : 128;
}

inline int tensor_flops_per_sm_clock(int major, int minor) {
  return major == 8 && minor == 0 ? 2048 : 1024;
}

inline int device_attribute(cudaDeviceAttr attribute, int device) {
  int value = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&value, attribute, device));
  return value;
}

inline DeviceInfo query_device(int device) {
  DeviceInfo info{};
  cudaDeviceProp& p = info.properties;
  CUDA_CHECK(cudaGetDeviceProperties(&p, device));
  const double core_hz = 1e3 * device_attribute(cudaDevAttrClockRate, device);
  const double memory_hz = 1e3 * device_attribute(cudaDevAttrMemoryClockRate, device);
  const double bus_bytes = device_attribute(cudaDevAttrGlobalMemoryBusWidth, device) / 8.0;

  info.name = p.name;
  info.cc_major = p.major;
  info.cc_minor = p.minor;
  info.sm_count = p.multiProcessorCount;
  info.fp32_cores = info.sm_count * fp32_cores_per_sm(p.major, p.minor);
  info.peak_bandwidth_gbs = 2.0 * memory_hz * bus_bytes / 1e9;
  info.peak_fp32_gflops = 2.0 * info.fp32_cores * core_hz / 1e9;
  info.peak_fp16_tensor_gflops =
      double(info.sm_count) * tensor_flops_per_sm_clock(p.major, p.minor) * core_hz / 1e9;
  return info;
}

}  // namespace roboverse
