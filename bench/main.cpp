#include <algorithm>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>

#include "benchmarks.h"

namespace {

using namespace roboverse::bench;

using Benchmark = std::vector<Result> (*)(int, const roboverse::TimingOptions&, const Environment&);

struct Entry {
  const char* name;
  Benchmark run;
  std::vector<int> default_sizes;
};

const std::vector<Entry> kBenchmarks = {
    {"vector_add", bench_vector_add, {1 << 24}},
    {"gemm", bench_gemm, {1000, 2048, 4096}},
    {"gemm_fp16", bench_gemm_fp16, {1000, 2048, 4096}},
    {"softmax", bench_softmax, {1024, 4096, 32768}},
    {"rmsnorm", bench_rmsnorm, {1024, 4096}},
    {"gemv_int4", bench_gemv_int4, {4096, 8192}},
    {"attention", bench_attention, {512, 1024, 2048}},
};

void print_usage() {
  std::fputs("usage: roboverse_bench [--kernel all", stderr);
  for (const Entry& entry : kBenchmarks) std::fprintf(stderr, "|%s", entry.name);
  std::fputs(
      "]\n    [--sizes N,N,...] [--batches N] [--launches N] [--warmup-ms MS]\n"
      "    [--out FILE.json]\n",
      stderr);
}

struct Options {
  std::string kernel = "all";
  std::vector<int> sizes;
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
    } else if (flag == "--warmup-ms") {
      options.timing.warmup_ms = std::atof(value.c_str());
    } else if (flag == "--out") {
      options.out = value;
    } else {
      return false;
    }
  }
  const bool known_kernel =
      options.kernel == "all" ||
      std::any_of(kBenchmarks.begin(), kBenchmarks.end(),
                  [&](const Entry& entry) { return options.kernel == entry.name; });
  const bool valid_sizes =
      std::all_of(options.sizes.begin(), options.sizes.end(), [](int n) { return n > 0; });
  return known_kernel && valid_sizes && options.timing.batches > 0 &&
         options.timing.warmup_ms >= 0 && options.timing.launches_per_batch > 0;
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  if (!parse_options(argc, argv, options)) {
    print_usage();
    return 2;
  }

  const Environment env = query_environment();
  if (env.power_capped()) {
    std::fprintf(stderr, "warning: GPU limited to %.0f W (default %.0f W); is the charger in?\n",
                 *env.power_limit_w, *env.default_power_limit_w);
  }

  std::vector<Result> results;
  for (const Entry& entry : kBenchmarks) {
    if (options.kernel != "all" && options.kernel != entry.name) continue;
    for (const int n : options.sizes.empty() ? entry.default_sizes : options.sizes) {
      const std::vector<Result> more = entry.run(n, options.timing, env);
      results.insert(results.end(), more.begin(), more.end());
    }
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
