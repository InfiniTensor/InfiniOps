// Test executable only. Keep timed runs free of symbol interposition.
#include <cnnl.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>

namespace {
cnrtQueue_t queue;
const void *input, *weight;
void *out, *stats, *middle;
unsigned norms, products;

void check_queue(cnnlHandle_t handle) {
  cnrtQueue_t actual = nullptr;
  if (!queue || cnnlGetQueue(handle, &actual) != CNNL_STATUS_SUCCESS || actual != queue)
    std::abort();
}
} // namespace

void expect_forward(cnrtQueue_t q, const void *x, const void *w, void *y, void *r, void *mid) {
  if (queue) std::abort();
  queue = q;
  input = x;
  weight = w;
  out = y;
  stats = r;
  middle = mid;
}

extern "C" cnnlStatus_t cnnlRmsNormForward_v2(
    cnnlHandle_t h, int axis, float eps, cnnlNormDescriptor_t d,
    cnnlTensorDescriptor_t xd, const void *x, cnnlTensorDescriptor_t wd, const void *w,
    const void *bias, void *scratch, size_t bytes, cnnlTensorDescriptor_t yd, void *y,
    cnnlTensorDescriptor_t rd, void *r) {
  static auto real = reinterpret_cast<decltype(&cnnlRmsNormForward_v2)>(
      dlsym(RTLD_NEXT, "cnnlRmsNormForward_v2"));
  check_queue(h);
  if (!real || axis != 1 || x != input || w != (middle ? nullptr : weight) ||
      bias || y != (middle ? middle : out) || r != stats) std::abort();
  if (!norms) {
    Dl_info info{};
    if (!dladdr(reinterpret_cast<void *>(real), &info)) std::abort();
    std::printf("CNNL path %s\n", info.dli_fname);
  }
  ++norms;
  if (!middle) queue = nullptr;
  return real(h, axis, eps, d, xd, x, wd, w, bias, scratch, bytes, yd, y, rd, r);
}

extern "C" cnnlStatus_t cnnlOpTensor(
    cnnlHandle_t h, cnnlOpTensorDescriptor_t d, const void *alpha, cnnlTensorDescriptor_t ad,
    const void *a, const void *beta, cnnlTensorDescriptor_t bd, const void *b, void *scratch,
    size_t bytes, const void *gamma, cnnlTensorDescriptor_t cd, void *c) {
  static auto real = reinterpret_cast<decltype(&cnnlOpTensor)>(dlsym(RTLD_NEXT, "cnnlOpTensor"));
  check_queue(h);
  if (!real || !middle || a != middle || b != weight || c != out) std::abort();
  ++products;
  queue = nullptr;
  return real(h, d, alpha, ad, a, beta, bd, b, scratch, bytes, gamma, cd, c);
}

void verify_calls(unsigned expected, unsigned staged) {
  if (queue || norms != expected || products != staged) std::abort();
  std::printf("cnnlRmsNormForward_v2=%u cnnlOpTensor=%u queue and addresses verified\n",
              norms, products);
}
