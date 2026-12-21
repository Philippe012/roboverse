#include <torch/extension.h>

#include <map>
#include <string>

#include "attention/attention.h"
#include "gemm/gemm.h"
#include "gemv_int4/gemv_int4.h"
#include "rmsnorm/rmsnorm.h"
#include "softmax/softmax.h"

namespace {

using GemmFp32 = void (*)(const float*, const float*, float*, int);

const std::map<std::string, GemmFp32> kGemmVariants = {
    {"naive", roboverse::gemm::naive},           {"tiled", roboverse::gemm::tiled},
    {"regtile_1d", roboverse::gemm::regtile_1d}, {"regtile_2d", roboverse::gemm::regtile_2d},
    {"vectorized", roboverse::gemm::vectorized}, {"async", roboverse::gemm::async},
    {"warp_tiled", roboverse::gemm::warp_tiled},
};

void check_input(const torch::Tensor& t, const char* name, at::ScalarType dtype, int64_t dim) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.scalar_type() == dtype, name, " must be ", dtype, ", got ", t.scalar_type());
  TORCH_CHECK(t.dim() == dim, name, " must have ", dim, " dimensions, got ", t.dim());
}

void check_square_pair(const torch::Tensor& a, const torch::Tensor& b) {
  TORCH_CHECK(a.size(0) == a.size(1) && a.sizes() == b.sizes(),
              "a and b must be square matrices of the same size");
}

torch::Tensor gemm(const torch::Tensor& a, const torch::Tensor& b, const std::string& variant) {
  const auto launch = kGemmVariants.find(variant);
  TORCH_CHECK(launch != kGemmVariants.end(), "unknown GEMM variant: ", variant);
  check_input(a, "a", torch::kFloat32, 2);
  check_input(b, "b", torch::kFloat32, 2);
  check_square_pair(a, b);
  auto c = torch::empty_like(a);
  launch->second(a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), a.size(0));
  return c;
}

torch::Tensor gemm_fp16(const torch::Tensor& a, const torch::Tensor& b) {
  check_input(a, "a", torch::kFloat16, 2);
  check_input(b, "b", torch::kFloat16, 2);
  check_square_pair(a, b);
  auto c = torch::empty(a.sizes(), a.options().dtype(torch::kFloat32));
  roboverse::gemm::tensor_core(reinterpret_cast<const half*>(a.data_ptr<at::Half>()),
                               reinterpret_cast<const half*>(b.data_ptr<at::Half>()),
                               c.data_ptr<float>(), a.size(0));
  return c;
}

torch::Tensor softmax(const torch::Tensor& x, bool online) {
  check_input(x, "x", torch::kFloat32, 2);
  auto y = torch::empty_like(x);
  const auto launch = online ? roboverse::softmax_online : roboverse::softmax_two_pass;
  launch(x.data_ptr<float>(), y.data_ptr<float>(), x.size(0), x.size(1));
  return y;
}

void check_norm_inputs(const torch::Tensor& x, const torch::Tensor& weight) {
  check_input(x, "x", torch::kFloat32, 2);
  check_input(weight, "weight", torch::kFloat32, 1);
  TORCH_CHECK(weight.size(0) == x.size(1), "weight must have one value per column of x");
}

torch::Tensor rmsnorm(const torch::Tensor& x, const torch::Tensor& weight, double eps) {
  check_norm_inputs(x, weight);
  auto y = torch::empty_like(x);
  roboverse::rmsnorm(x.data_ptr<float>(), weight.data_ptr<float>(), y.data_ptr<float>(), x.size(0),
                     x.size(1), eps);
  return y;
}

std::tuple<torch::Tensor, torch::Tensor> rmsnorm_residual(const torch::Tensor& x,
                                                          const torch::Tensor& update,
                                                          const torch::Tensor& weight, double eps) {
  check_norm_inputs(x, weight);
  check_input(update, "update", torch::kFloat32, 2);
  TORCH_CHECK(update.sizes() == x.sizes(), "update must have the shape of x");
  auto y = torch::empty_like(x), sum = torch::empty_like(x);
  roboverse::rmsnorm_residual(x.data_ptr<float>(), update.data_ptr<float>(),
                              weight.data_ptr<float>(), sum.data_ptr<float>(), y.data_ptr<float>(),
                              x.size(0), x.size(1), eps);
  return {y, sum};
}

torch::Tensor gemv_int4(const torch::Tensor& weights, const torch::Tensor& scales,
                        const torch::Tensor& x, int64_t group_size) {
  check_input(weights, "weights", torch::kInt32, 2);
  check_input(scales, "scales", torch::kFloat16, 2);
  check_input(x, "x", torch::kFloat32, 1);
  const int64_t rows = weights.size(0), cols = x.size(0);
  TORCH_CHECK(group_size == 32 || group_size == 64 || group_size == 128,
              "group_size must be 32, 64 or 128");
  TORCH_CHECK(cols % group_size == 0, "x length must be a multiple of group_size");
  TORCH_CHECK(weights.size(1) * 8 == cols, "weights must pack 8 values per int32");
  TORCH_CHECK(scales.size(0) == rows && scales.size(1) == cols / group_size,
              "scales must have shape (rows, cols / group_size)");
  auto y = torch::empty({rows}, x.options());
  roboverse::gemv_int4(reinterpret_cast<const uint32_t*>(weights.data_ptr<int32_t>()),
                       reinterpret_cast<const half*>(scales.data_ptr<at::Half>()),
                       x.data_ptr<float>(), y.data_ptr<float>(), rows, cols, group_size);
  return y;
}

torch::Tensor attention_causal(const torch::Tensor& q, const torch::Tensor& k,
                               const torch::Tensor& v) {
  for (const auto& [t, name] : {std::pair{&q, "q"}, {&k, "k"}, {&v, "v"}}) {
    check_input(*t, name, torch::kFloat32, 3);
    TORCH_CHECK(t->sizes() == q.sizes(), "q, k and v must have the same shape");
  }
  TORCH_CHECK(q.size(2) == roboverse::kAttentionHeadDim, "head dimension must be ",
              roboverse::kAttentionHeadDim);
  auto out = torch::empty_like(q);
  roboverse::attention_causal(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
                              out.data_ptr<float>(), q.size(0), q.size(1));
  return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm", &gemm, "FP32 square GEMM", py::arg("a"), py::arg("b"),
        py::arg("variant") = "async");
  m.def("gemm_fp16", &gemm_fp16, "FP16 square GEMM on Tensor Cores with FP32 output");
  m.def("softmax", &softmax, "Row softmax", py::arg("x"), py::arg("online") = true);
  m.def("rmsnorm", &rmsnorm, "Row RMSNorm", py::arg("x"), py::arg("weight"), py::arg("eps") = 1e-6);
  m.def("rmsnorm_residual", &rmsnorm_residual, "Fused residual add and RMSNorm", py::arg("x"),
        py::arg("update"), py::arg("weight"), py::arg("eps") = 1e-6);
  m.def("gemv_int4", &gemv_int4, "INT4 weight-only GEMV", py::arg("weights"), py::arg("scales"),
        py::arg("x"), py::arg("group_size"));
  m.def("attention_causal", &attention_causal, "Causal attention, head dimension 64");
  m.attr("gemm_variants") = [] {
    std::vector<std::string> names;
    for (const auto& [name, _] : kGemmVariants) names.push_back(name);
    return names;
  }();
}
