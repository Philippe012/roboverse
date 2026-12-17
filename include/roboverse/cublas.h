#pragma once

#include <cublas_v2.h>

#include "roboverse/error.h"

#define CUBLAS_CHECK(call)                                                            \
  do {                                                                                \
    const cublasStatus_t status_ = (call);                                            \
    if (status_ != CUBLAS_STATUS_SUCCESS) {                                           \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__,                         \
                   cublasGetStatusString(status_));                                   \
      std::exit(EXIT_FAILURE);                                                        \
    }                                                                                 \
  } while (0)

namespace roboverse {

class CublasHandle {
 public:
  CublasHandle() { CUBLAS_CHECK(cublasCreate(&handle_)); }
  ~CublasHandle() { cublasDestroy(handle_); }
  CublasHandle(const CublasHandle&) = delete;
  CublasHandle& operator=(const CublasHandle&) = delete;

  cublasHandle_t get() const { return handle_; }

 private:
  cublasHandle_t handle_ = nullptr;
};

}  // namespace roboverse
