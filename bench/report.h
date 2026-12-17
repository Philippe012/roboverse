#pragma once

#include <optional>
#include <string>
#include <vector>

#include "roboverse/timer.h"

namespace roboverse::bench {

struct Result {
  std::string kernel;
  std::string variant;
  int size;
  Timing timing;
  std::string unit;
  double throughput;
  double percent_of_peak;
  std::optional<double> percent_of_cublas;
  double max_error;
  double tolerance;

  bool passed() const { return max_error <= tolerance; }
};

struct Environment {
  std::string timestamp;
  std::string git_commit;
  std::string gpu;
  std::string driver;
  std::string cuda;
  double peak_fp32_gflops;
  double peak_fp16_tensor_gflops;
  double peak_bandwidth_gbs;
  std::optional<double> power_limit_w;
  std::optional<double> default_power_limit_w;

  bool power_capped() const {
    return power_limit_w && default_power_limit_w && *power_limit_w < *default_power_limit_w;
  }
};

Environment query_environment();
void print_table(const std::vector<Result>& results);
bool write_json(const std::string& path, const Environment& environment,
                const std::vector<Result>& results);

}  // namespace roboverse::bench
