#pragma once

#include "../../common/runtime.h"

// Prepared, fixed queue and bias. Exclude parameter rebinding even though
// the production Plan must support it. This is the bare CNNL comparator.
namespace vendor {
using namespace infini::ops::cambricon::cnnl;
inline void ok(cnnlStatus_t code) {
  if (code != CNNL_STATUS_SUCCESS)
    throw std::runtime_error(cnnlGetErrorString(code));
}
inline Descriptor matrix(std::int64_t r, std::int64_t c, bool transposed = false) {
  const std::int64_t shape[]{r, c}, stride[]{transposed ? 1 : c, transposed ? r : 1};
  return create_descriptor<true>(infini::ops::DataType::kBFloat16, 2, shape, stride);
}

struct Direct {
  Handle h = create_handle<true>();
  Descriptor x, w, b, y;
  cnnlMatMulDescriptor_t desc = nullptr;
  cnnlMatMulAlgo_t algo = nullptr;
  cnnlMatMulHeuristicResult_t result = nullptr;
  std::size_t bytes = 0;
  DeviceBuffer work;

  Direct(const Direct &) = delete;
  Direct(int m, int k, int n, cnrtQueue_t queue, const void *bias)
      : x(matrix(m, k)), w(matrix(k, n, true)), b(matrix(1, n)), y(matrix(m, n)) {
    ok(cnnlSetQueue(h.get(), queue));
    ok(cnnlCreateMatMulDescriptor(&desc));
    ok(cnnlCreateMatMulAlgo(&algo));
    ok(cnnlCreateMatMulHeuristicResult(&result));
    const int stride = 1;
    const auto compute = CNNL_DTYPE_FLOAT;
    ok(cnnlSetMatMulDescAttr(desc, CNNL_MATMUL_USE_STRIDE, &stride, sizeof(stride)));
    ok(cnnlSetMatMulDescAttr(desc, CNNL_MATMUL_DESC_COMPUTE_TYPE, &compute, sizeof(compute)));
    int count = 0;
    ok(cnnlGetBatchMatMulExAlgoHeuristic(h.get(), desc, x.get(), w.get(), y.get(), nullptr,
                                         1, &result, &count));
    ok(cnnlGetBatchMatMulExHeuristicResult(result, algo, &bytes));
    work = allocate<true>(bytes);
    ok(cnnlSetBatchMatMulExBiasActive(desc, y.get(), b.get(), bias, nullptr));
  }
  ~Direct() {
    cnnlDestroyMatMulHeuristicResult(result);
    cnnlDestroyMatMulAlgo(algo);
    cnnlDestroyMatMulDescriptor(desc);
  }
  void run(const void *a, const void *weights, void *out) {
    const float one = 1.f, zero = 0.f;
    ok(cnnlBatchMatMulEx(h.get(), desc, algo, &one, x.get(), a, w.get(), weights, &zero,
                         y.get(), out, work.get(), bytes));
  }
};
} // namespace vendor
