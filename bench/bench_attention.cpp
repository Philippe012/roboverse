#include <algorithm>
#include <cmath>

#include "attention/attention.h"
#include "benchmarks.h"
#include "compare.h"

namespace roboverse::bench {
namespace {

constexpr int kHeads = 8;
constexpr int kDim = kAttentionHeadDim;

std::vector<double> attention_reference(const std::vector<float>& q, const std::vector<float>& k,
                                        const std::vector<float>& v, int seq) {
  std::vector<double> out(q.size());
  std::vector<double> scores(seq);
  for (size_t row = 0; row < q.size() / kDim; ++row) {
    const size_t query = row % seq, head_row = row - query;
    for (size_t key = 0; key <= query; ++key) {
      double dot = 0.0;
      for (int d = 0; d < kDim; ++d)
        dot += double(q[row * kDim + d]) * k[(head_row + key) * kDim + d];
      scores[key] = dot / std::sqrt(double(kDim));
    }
    const double largest = *std::max_element(scores.begin(), scores.begin() + query + 1);
    double sum = 0.0;
    for (size_t key = 0; key <= query; ++key) {
      const double p = std::exp(scores[key] - largest);
      sum += p;
      for (int d = 0; d < kDim; ++d) out[row * kDim + d] += p * v[(head_row + key) * kDim + d];
    }
    for (int d = 0; d < kDim; ++d) out[row * kDim + d] /= sum;
  }
  return out;
}

}  // namespace

std::vector<Result> bench_attention(int seq, const TimingOptions& options, const Environment& env) {
  const size_t count = size_t(kHeads) * seq * kDim;
  const std::vector<float> q = random_uniform(count, 1, -3.0f, 3.0f);
  const std::vector<float> k = random_uniform(count, 2, -3.0f, 3.0f);
  const std::vector<float> v = random_uniform(count, 3);
  const DeviceBuffer<float> d_q(q), d_k(k), d_v(v);
  DeviceBuffer<float> d_out(count);
  d_out.poison();

  const Timing timing = time_launches(
      [&] { attention_causal(d_q.data(), d_k.data(), d_v.data(), d_out.data(), kHeads, seq); },
      options);

  const double error = max_abs_error(d_out.to_host(), attention_reference(q, k, v, seq));
  const double visible_pairs = 0.5 * seq * (seq + 1.0) * kHeads;
  const double gflops = visible_pairs * 4.0 * kDim / timing.median_ms / 1e6;
  return {{"attention", "causal", seq, timing, "GFLOP/s", gflops,
           100.0 * gflops / env.peak_fp32_gflops, std::nullopt, error, 1e-5}};
}

}  // namespace roboverse::bench
