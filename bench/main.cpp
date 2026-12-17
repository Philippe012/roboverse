#include <algorithm>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>

#include "benchmarks.h"

namespace {

using namespace roboverse::bench;

constexpr char kUsage[] =
    "usage: roboverse_bench [--kernel all|gemm|gemm_fp16|vector_add] [--sizes N,N,...]\n"
    "                       [--batches N] [--launches N] [--out FILE.json]\n";

struct Options {
  std::string kernel = "all";
  std::vector<int> sizes = {1000, 2048, 4096};
  roboverse::TimingOptions timing;
  std::string out;
};

std::vector<int> parse_sizes(const std::string& text) {
  std::vector<int> sizes;
  std::stringstream stream(text);
  for (std::string item; std::getline(stream, item, ',');) sizes.push_back(std::atoi(item.c_str()));
  return sizes;
}

bool parse_options(int argc, char** argv, Options& options) {
  for (int i = 1; i < argc; i += 2) {
    if (i + 1 >= argc) return false;
    const std::string flag = argv[i], value = argv[i + 1];
    if (flag == "--kernel") {
      options.kernel = value;
    } else if (flag == "--sizes") {
      options.sizes = parse_sizes(value);
    } else if (flag == "--batches") {
      options.timing.batches = std::atoi(value.c_str());
    } else if (flag == "--launches") {
      options.timing.launches_per_batch = std::atoi(value.c_str());
    } else if (flag == "--out") {
      options.out = value;
    } else {
      return false;
    }
  }
  const std::string kernels[] = {"all", "gemm", "gemm_fp16", "vector_add"};
  const bool known_kernel =
      std::find(std::begin(kernels), std::end(kernels), options.kernel) != std::end(kernels);
  const bool valid_sizes = !options.sizes.empty() &&
                           std::all_of(options.sizes.begin(), options.sizes.end(),
                                       [](int n) { return n > 0; });
  return known_kernel && valid_sizes && options.timing.batches > 0 &&
         options.timing.launches_per_batch > 0;
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  if (!parse_options(argc, argv, options)) {
    std::fputs(kUsage, stderr);
    return 2;
  }

  const Environment env = query_environment();
  if (env.power_capped()) {
    std::fprintf(stderr, "warning: GPU limited to %.0f W (default %.0f W); is the charger in?\n",
                 *env.power_limit_w, *env.default_power_limit_w);
  }

  std::vector<Result> results;
  const auto append = [&](std::vector<Result> more) {
    results.insert(results.end(), more.begin(), more.end());
  };
  const auto selected = [&](const char* kernel) {
    return options.kernel == "all" || options.kernel == kernel;
  };
  if (selected("vector_add")) append(bench_vector_add(1 << 24, options.timing, env));
  for (const int n : options.sizes) {
    if (selected("gemm")) append(bench_gemm(n, options.timing, env));
    if (selected("gemm_fp16")) append(bench_gemm_fp16(n, options.timing, env));
  }

  print_table(results);
  if (!options.out.empty() && !write_json(options.out, env, results)) {
    std::fprintf(stderr, "cannot write %s\n", options.out.c_str());
    return 1;
  }
  const bool all_passed =
      std::all_of(results.begin(), results.end(), [](const Result& r) { return r.passed(); });
  return all_passed ? 0 : 1;
}
