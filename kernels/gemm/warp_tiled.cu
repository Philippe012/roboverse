#include "gemm/async_kernel.h"
#include "gemm/gemm.h"

namespace roboverse::gemm {
namespace {

// Each warp computes a compact 32 x 64 tile as a 4 x 8 grid of threads.
struct WarpTiledLayout {
  static constexpr int kWarpGridCols = 8;
  static constexpr int kWarpRows = 32 / kWarpGridCols * kThreadRows;
  static constexpr int kWarpCols = kWarpGridCols * kThreadCols;
  static constexpr int kWarpsPerRow = kBlockCols / kWarpCols;

  __device__ static int row(int tid) {
    return tid / 32 / kWarpsPerRow * kWarpRows + tid % 32 / kWarpGridCols * kThreadRows;
  }
  __device__ static int col(int tid) {
    return tid / 32 % kWarpsPerRow * kWarpCols + tid % kWarpGridCols * kThreadCols;
  }
};

}  // namespace

void warp_tiled(const float* a, const float* b, float* c, int n) {
  launch_async<WarpTiledLayout>(a, b, c, n);
}

}  // namespace roboverse::gemm
