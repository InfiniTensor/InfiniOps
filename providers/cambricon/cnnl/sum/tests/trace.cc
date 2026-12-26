// Forward the actual CNNL calls. Link only in the separate tracing run.
#include <cnnl.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>

namespace {
cnrtQueue_t stream;
const void *src, *dst;
unsigned copies, reductions;

void verify(cnnlHandle_t handle, const void *x) {
  cnrtQueue_t q = nullptr;
  if (!stream || cnnlGetQueue(handle, &q) != CNNL_STATUS_SUCCESS || q != stream || x != src)
    std::abort();
}
} // namespace

void expect_sum(cnrtQueue_t q, const void *x, const void *y) {
  stream = q;
  src = x;
  dst = y;
  copies = reductions = 0;
}

void check_sum(bool direct) {
  if (copies != unsigned(!direct) || reductions != 1) std::abort();
  std::printf("queue=%p copy=%u reduce=%u addresses=ok\n", static_cast<void *>(stream),
              copies, reductions);
  stream = nullptr;
}

extern "C" cnnlStatus_t cnnlCopy_v2(cnnlHandle_t h, cnnlTensorDescriptor_t xd, const void *x,
                                    cnnlTensorDescriptor_t yd, void *y, void *w, size_t bytes) {
  static auto call = reinterpret_cast<decltype(&cnnlCopy_v2)>(dlsym(RTLD_NEXT, "cnnlCopy_v2"));
  verify(h, x);
  if (!call || !y || y == dst || y == x) std::abort();
  ++copies;
  src = y;
  return call(h, xd, x, yd, y, w, bytes);
}

extern "C" cnnlStatus_t cnnlReduce_v2(cnnlHandle_t h, cnnlReduceDescriptor_t rd,
    cnnlTensorDescriptor_t xd, const void *x, const void *alpha, const void *beta,
    void *w, size_t bytes, cnnlTensorDescriptor_t yd, void *y, cnnlTensorDescriptor_t id, void *i) {
  static auto call = reinterpret_cast<decltype(&cnnlReduce_v2)>(dlsym(RTLD_NEXT, "cnnlReduce_v2"));
  verify(h, x);
  if (!call || y != dst || alpha || beta || id || i) std::abort();
  ++reductions;
  return call(h, rd, xd, x, alpha, beta, w, bytes, yd, y, id, i);
}
