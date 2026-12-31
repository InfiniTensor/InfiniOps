// Test-only forwarding wrappers. Check actual CNNL addresses and queue,
// including the bias pointer held by the descriptor rather than the call.
#include <cnnl.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>

namespace {
cnrtQueue_t queue;
const void *left, *right, *offset, *output;
cnnlMatMulDescriptor_t bound;
unsigned hits, split;
} // namespace

void expect_bias(cnrtQueue_t q, const void *a, const void *b, const void *bias, const void *out) {
  if (queue || bound) std::abort();
  queue = q;
  left = a;
  right = b;
  offset = bias;
  output = out;
}

void verify_bias(unsigned count) {
  if (queue || bound || hits != count || !split) std::abort();
  std::printf("verified bias bindings=%u fused=%u split_gemms=%u\n", hits, hits, split);
}

extern "C" cnnlStatus_t cnnlSetBatchMatMulExBiasActive(
    cnnlMatMulDescriptor_t desc, cnnlTensorDescriptor_t yd, cnnlTensorDescriptor_t bd,
    const void *bias, cnnlActivationDescriptor_t act) {
  static auto real = reinterpret_cast<decltype(&cnnlSetBatchMatMulExBiasActive)>(
      dlsym(RTLD_NEXT, "cnnlSetBatchMatMulExBiasActive"));
  if (!real || bound || !bias || !bd || act) std::abort();
  // A capability probe binds a temporary descriptor without submitting.
  if (!queue) return real(desc, yd, bd, bias, act);
  if (offset != bias) std::abort();
  bound = desc;
  return real(desc, yd, bd, bias, act);
}

extern "C" cnnlStatus_t cnnlBatchMatMulEx(
    cnnlHandle_t handle, cnnlMatMulDescriptor_t desc, cnnlMatMulAlgo_t algo, const void *alpha,
    cnnlTensorDescriptor_t ad, const void *a, cnnlTensorDescriptor_t bd, const void *b,
    const void *beta, cnnlTensorDescriptor_t yd, void *y, void *scratch, size_t bytes) {
  static auto real = reinterpret_cast<decltype(&cnnlBatchMatMulEx)>(
      dlsym(RTLD_NEXT, "cnnlBatchMatMulEx"));
  if (!real) std::abort();
  if (queue) {
    cnrtQueue_t actual = nullptr;
    if (cnnlGetQueue(handle, &actual) != CNNL_STATUS_SUCCESS || actual != queue ||
        bound != desc || a != left || b != right || y != output ||
        *static_cast<const float *>(alpha) != 1.f || *static_cast<const float *>(beta) != 0.f)
      std::abort();
    bound = nullptr;
    queue = nullptr;
    ++hits;
  } else {
    ++split;
  }
  return real(handle, desc, algo, alpha, ad, a, bd, b, beta, yd, y, scratch, bytes);
}
