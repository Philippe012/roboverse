#include "report.h"

#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>

#include "roboverse/device_info.h"

namespace roboverse::bench {
namespace {

std::string run_command(const char* command) {
  const std::unique_ptr<FILE, int (*)(FILE*)> pipe(popen(command, "r"), pclose);
  if (!pipe) return "";
  char line[256] = {};
  if (!std::fgets(line, sizeof(line), pipe.get())) return "";
  std::string output(line);
  while (!output.empty() && (output.back() == '\n' || output.back() == '\r')) output.pop_back();
  return output;
}

std::optional<double> query_watts(const std::string& field) {
  const std::string command =
      "nvidia-smi --query-gpu=" + field + " --format=csv,noheader,nounits 2>/dev/null";
  const std::string text = run_command(command.c_str());
  char* end = nullptr;
  const double value = std::strtod(text.c_str(), &end);
  return end == text.c_str() ? std::nullopt : std::optional<double>(value);
}

std::string utc_timestamp() {
  const std::time_t now = std::time(nullptr);
  char text[32];
  std::strftime(text, sizeof(text), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
  return text;
}

std::string json_string(const std::string& text) {
  std::string quoted = "\"";
  for (const char ch : text) {
    if (ch == '"' || ch == '\\') quoted += '\\';
    quoted += ch;
  }
  return quoted + '"';
}

std::string json_number(std::optional<double> value) {
  if (!value || !std::isfinite(*value)) return "null";
  std::ostringstream text;
  text << std::setprecision(6) << *value;
  return text.str();
}

}  // namespace

Environment query_environment() {
  int runtime = 0;
  CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
  const DeviceInfo device = query_device(0);
  return {utc_timestamp(),
          run_command("git describe --always --dirty --exclude '*' 2>/dev/null"),
          device.name,
          run_command("nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null"),
          std::to_string(runtime / 1000) + "." + std::to_string(runtime % 1000 / 10),
          device.peak_fp32_gflops,
          device.peak_fp16_tensor_gflops,
          device.peak_bandwidth_gbs,
          query_watts("enforced.power.limit"),
          query_watts("power.default_limit")};
}

void print_table(const std::vector<Result>& results) {
  std::printf("%-12s %-12s %9s %10s %10s %-8s %7s %9s %10s  %s\n", "kernel", "variant", "size",
              "ms", "rate", "unit", "% peak", "% cuBLAS", "max error", "check");
  for (const Result& r : results) {
    char cublas[16] = "-";
    if (r.percent_of_cublas) std::snprintf(cublas, sizeof(cublas), "%.1f", *r.percent_of_cublas);
    std::printf("%-12s %-12s %9d %10.3f %10.1f %-8s %7.1f %9s %10.2e  %s\n", r.kernel.c_str(),
                r.variant.c_str(), r.size, r.timing.median_ms, r.throughput, r.unit.c_str(),
                r.percent_of_peak, cublas, r.max_error, r.passed() ? "PASS" : "FAIL");
  }
}

bool write_json(const std::string& path, const Environment& env,
                const std::vector<Result>& results) {
  const std::filesystem::path parent = std::filesystem::path(path).parent_path();
  std::error_code error;
  if (!parent.empty()) std::filesystem::create_directories(parent, error);
  std::ofstream out(path);
  out << "{\n  \"environment\": {\n"
      << "    \"timestamp\": " << json_string(env.timestamp) << ",\n"
      << "    \"git_commit\": " << json_string(env.git_commit) << ",\n"
      << "    \"gpu\": " << json_string(env.gpu) << ",\n"
      << "    \"driver\": " << json_string(env.driver) << ",\n"
      << "    \"cuda\": " << json_string(env.cuda) << ",\n"
      << "    \"peak_fp32_gflops\": " << json_number(env.peak_fp32_gflops) << ",\n"
      << "    \"peak_fp16_tensor_gflops\": " << json_number(env.peak_fp16_tensor_gflops) << ",\n"
      << "    \"peak_bandwidth_gbs\": " << json_number(env.peak_bandwidth_gbs) << ",\n"
      << "    \"power_limit_w\": " << json_number(env.power_limit_w) << ",\n"
      << "    \"default_power_limit_w\": " << json_number(env.default_power_limit_w) << ",\n"
      << "    \"power_capped\": " << (env.power_capped() ? "true" : "false") << "\n"
      << "  },\n  \"results\": [";
  const char* separator = "\n";
  for (const Result& r : results) {
    out << separator << "    {\"kernel\": " << json_string(r.kernel)
        << ", \"variant\": " << json_string(r.variant) << ", \"size\": " << r.size
        << ", \"ms\": " << json_number(r.timing.median_ms)
        << ", \"min_ms\": " << json_number(r.timing.min_ms)
        << ", \"max_ms\": " << json_number(r.timing.max_ms)
        << ", \"throughput\": " << json_number(r.throughput)
        << ", \"unit\": " << json_string(r.unit)
        << ", \"percent_of_peak\": " << json_number(r.percent_of_peak)
        << ", \"percent_of_cublas\": " << json_number(r.percent_of_cublas)
        << ", \"max_error\": " << json_number(r.max_error)
        << ", \"tolerance\": " << json_number(r.tolerance) << ", \"check\": \""
        << (r.passed() ? "PASS" : "FAIL") << "\"}";
    separator = ",\n";
  }
  out << "\n  ]\n}\n";
  return static_cast<bool>(out.flush());
}

}  // namespace roboverse::bench
