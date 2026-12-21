#include "gemm/async_kernel.h"
#include "gemm/gemm.h"

namespace roboverse::gemm {
namespace {

struct RowMajorLayout {
  static constexpr int kGridCols = kBlockCols / kThreadCols;
  __device__ static int row(int tid) { return tid / kGridCols * kThreadRows; }
  __device__ static int col(int tid) { return tid % kGridCols * kThreadCols; }
};

}  // namespace

void async(const float* a, const float* b, float* c, int n) {
  launch_async<RowMajorLayout>(a, b, c, n);
}

}  // namespace roboverse::gemm
