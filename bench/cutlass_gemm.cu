#include <cutlass/gemm/device/gemm.h>

#include <cstdio>
#include <cstdlib>

#include "cutlass_gemm.h"

namespace roboverse::bench {
namespace {

using RowMajor = cutlass::layout::RowMajor;

using SimtGemm =
    cutlass::gemm::device::Gemm<float, RowMajor, float, RowMajor, float, RowMajor, float,
                                cutlass::arch::OpClassSimt, cutlass::arch::Sm80>;

// The default Sm80 tile needs more shared memory than sm_86 has, so the shape is explicit.
using TensorOpGemm = cutlass::gemm::device::Gemm<
    cutlass::half_t, RowMajor, cutlass::half_t, RowMajor, float, RowMajor, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, cutlass::gemm::GemmShape<128, 128, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>, cutlass::gemm::GemmShape<16, 8, 16>,
    cutlass::epilogue::thread::LinearCombination<float, 4, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 3>;

template <typename Gemm, typename Element>
void run(const Element* a, const Element* b, float* c, int n) {
  const typename Gemm::Arguments arguments({n, n, n}, {a, n}, {b, n}, {c, n}, {c, n}, {1.0f, 0.0f});
  Gemm gemm;
  const cutlass::Status status = gemm(arguments);
  if (status != cutlass::Status::kSuccess) {
    std::fprintf(stderr, "CUTLASS GEMM failed for n=%d: %s\n", n,
                 cutlass::cutlassGetStatusString(status));
    std::exit(EXIT_FAILURE);
  }
}

}  // namespace

void cutlass_simt(const float* a, const float* b, float* c, int n) { run<SimtGemm>(a, b, c, n); }

void cutlass_tensor_op(const half* a, const half* b, float* c, int n) {
  run<TensorOpGemm>(reinterpret_cast<const cutlass::half_t*>(a),
                    reinterpret_cast<const cutlass::half_t*>(b), c, n);
}

}  // namespace roboverse::bench
