#include <cstdio>

#include "roboverse/device_info.h"

int main() {
  int driver = 0, runtime = 0, count = 0;
  CUDA_CHECK(cudaDriverGetVersion(&driver));
  CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
  CUDA_CHECK(cudaGetDeviceCount(&count));
  std::printf("Driver supports CUDA %d.%d, runtime is CUDA %d.%d, %d device(s)\n", driver / 1000,
              driver % 1000 / 10, runtime / 1000, runtime % 1000 / 10, count);

  for (int device = 0; device < count; ++device) {
    const roboverse::DeviceInfo info = roboverse::query_device(device);
    const cudaDeviceProp& p = info.properties;
    std::printf("\nDevice %d: %s (sm_%d%d)\n", device, info.name.c_str(), info.cc_major,
                info.cc_minor);
    std::printf("  SMs / FP32 cores        %d / %d\n", info.sm_count, info.fp32_cores);
    std::printf("  VRAM                    %.2f GB\n", p.totalGlobalMem / 1e9);
    std::printf("  L2 cache                %d KB\n", p.l2CacheSize / 1024);
    std::printf("  Shared memory per block %zu KB (opt-in %zu KB)\n", p.sharedMemPerBlock / 1024,
                p.sharedMemPerBlockOptin / 1024);
    std::printf("  Registers per block     %d\n", p.regsPerBlock);
    std::printf("  Threads per block / SM  %d / %d\n", p.maxThreadsPerBlock,
                p.maxThreadsPerMultiProcessor);
    std::printf("  Peak bandwidth          %.0f GB/s\n", info.peak_bandwidth_gbs);
    std::printf("  Peak FP32               %.0f GFLOP/s\n", info.peak_fp32_gflops);
    std::printf("  Peak FP16 tensor        %.0f GFLOP/s\n", info.peak_fp16_tensor_gflops);
  }
  return 0;
}
