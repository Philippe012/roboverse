// 00_check_device.cu
// Goal: ask the GPU about itself. Every number printed here matters later:
//   - SM count           -> how many blocks can run at the same time
//   - shared memory      -> how big your tiles can be (see 02_gemm.cu)
//   - memory bandwidth   -> the speed limit for memory-bound kernels (01)
//   - FP32 peak          -> the speed limit for compute-bound kernels (02)
#include "common.h"

// CUDA cores per SM depends on the architecture (compute capability).
// Your RTX 3050 Ti is 8.6 (Ampere) -> 128 FP32 cores per SM.
static int cores_per_sm(int major, int minor) {
    if (major == 7) return 64;                      // Volta / Turing
    if (major == 8 && minor == 0) return 64;        // A100
    if (major == 8) return 128;                     // 8.6 / 8.9 (RTX 30xx / 40xx)
    if (major == 12) return 128;                    // RTX 50xx
    return 0;                                       // unknown -> skip FP32 peak
}

int main() {
    int driver = 0, runtime = 0, count = 0;
    CUDA_CHECK(cudaDriverGetVersion(&driver));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
    CUDA_CHECK(cudaGetDeviceCount(&count));

    // Versions are encoded as 1000*major + 10*minor (e.g. 12060 = 12.6)
    std::printf("Driver supports CUDA %d.%d | Toolkit runtime CUDA %d.%d\n",
                driver / 1000, (driver % 1000) / 10, runtime / 1000, (runtime % 1000) / 10);
    std::printf("CUDA devices found: %d\n\n", count);

    for (int dev = 0; dev < count; ++dev) {
        cudaDeviceProp p;
        CUDA_CHECK(cudaGetDeviceProperties(&p, dev));

        // Clock values come from attributes (some old struct fields were removed in newer CUDA).
        int clock_khz = 0, mem_clock_khz = 0, bus_bits = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev));

        // Bandwidth = 2 (double data rate) * memory clock * bus width in bytes
        double peak_bw_gbs = 2.0 * mem_clock_khz * 1e3 * (bus_bits / 8.0) / 1e9;

        // FP32 peak = cores * 2 (one fused multiply-add = 2 FLOPs) * clock
        int cores = p.multiProcessorCount * cores_per_sm(p.major, p.minor);
        double peak_gflops = cores * 2.0 * clock_khz * 1e3 / 1e9;

        std::printf("Device %d: %s\n", dev, p.name);
        std::printf("  Compute capability      : %d.%d  (compile with -arch=sm_%d%d)\n",
                    p.major, p.minor, p.major, p.minor);
        std::printf("  SMs (multiprocessors)   : %d\n", p.multiProcessorCount);
        std::printf("  CUDA cores (FP32)       : %d\n", cores);
        std::printf("  Global memory (VRAM)    : %.2f GB\n", p.totalGlobalMem / 1e9);
        std::printf("  L2 cache                : %d KB\n", p.l2CacheSize / 1024);
        std::printf("  Shared memory per block : %zu KB (up to %zu KB if you opt in)\n",
                    p.sharedMemPerBlock / 1024, p.sharedMemPerBlockOptin / 1024);
        std::printf("  Shared memory per SM    : %zu KB\n", p.sharedMemPerMultiprocessor / 1024);
        std::printf("  Registers per block     : %d\n", p.regsPerBlock);
        std::printf("  Warp size               : %d threads\n", p.warpSize);
        std::printf("  Max threads per block   : %d\n", p.maxThreadsPerBlock);
        std::printf("  Max threads per SM      : %d\n", p.maxThreadsPerMultiProcessor);
        std::printf("  Memory bus width        : %d bits\n", bus_bits);
        std::printf("  Peak memory bandwidth   : ~%.0f GB/s (theoretical)\n", peak_bw_gbs);
        if (cores > 0)
            std::printf("  Peak FP32 compute       : ~%.0f GFLOP/s (theoretical, at max clock)\n",
                        peak_gflops);
        std::printf("\n");
    }
    std::printf("Write these down. You will compare your kernels against these peaks.\n");
    return 0;
}
