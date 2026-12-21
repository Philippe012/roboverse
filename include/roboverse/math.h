#pragma once

namespace roboverse {

constexpr int ceil_div(int value, int divisor) { return (value + divisor - 1) / divisor; }

}  // namespace roboverse
