// Test executable only. Forward the real call and inspect the queue actually
// installed on the CNNL handle. Keep timing runs free of this interposition.
#include <cnnl_extra.h>
#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>

namespace {
cnrtQueue_t expected_queue;
const void *expected_input, *expected_output;
unsigned hits;
} // namespace

void expect_glu(cnrtQueue_t q, const void *x, const void *y) {
  if (expected_queue)
    std::abort();
  expected_queue = q;
  expected_input = x;
  expected_output = y;
}

void verify_glu(unsigned count) {
  if (expected_queue || hits != count)
    std::abort();
  std::printf("cnnlBiasActivationGluForward_v2 hits=%u queue/address/bias checks passed\n", hits);
}

extern "C" cnnlStatus_t cnnlBiasActivationGluForward_v2(
    cnnlHandle_t handle, cnnlBiasActivationGluDescriptor_t desc,
    cnnlTensorDescriptor_t xd, const void *x, cnnlTensorDescriptor_t bd,
    const void *bias, cnnlTensorDescriptor_t yd, void *y) {
  static auto real = reinterpret_cast<decltype(&cnnlBiasActivationGluForward_v2)>(
      dlsym(RTLD_NEXT, "cnnlBiasActivationGluForward_v2"));
  cnrtQueue_t q = nullptr;
  if (!real || cnnlGetQueue(handle, &q) != CNNL_STATUS_SUCCESS || !q ||
      q != expected_queue || x != expected_input || y != expected_output || bd || bias)
    std::abort();
  if (!hits) {
    Dl_info info{};
    if (!dladdr(reinterpret_cast<void *>(real), &info))
      std::abort();
    std::printf("forwarding to %s\n", info.dli_fname);
  }
  expected_queue = nullptr;
  ++hits;
  return real(handle, desc, xd, x, bd, bias, yd, y);
}
