// Test executable only. Forward every call once, without touching device storage.
#include <cnnl.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>

namespace {
unsigned forwards, backwards;
const void *saved_mean, *saved_inv;
cnrtQueue_t last_queue;
template <class Fn> Fn original(const char *name) {
  auto symbol = dlsym(RTLD_NEXT, name);
  Dl_info info{};
  if (!symbol || !dladdr(symbol, &info)) std::abort();
  std::printf("resolved %s %s\n", name, info.dli_fname);
  return reinterpret_cast<Fn>(symbol);
}
}

extern "C" cnnlStatus_t cnnlLayerNormForward_v2(
    cnnlHandle_t h, cnnlNormDescriptor_t norm, cnnlTensorDescriptor_t xdesc, const void *x,
    int axis, cnnlTensorDescriptor_t param, const void *w, const void *b, float eps,
    void *scratch, size_t bytes, cnnlTensorDescriptor_t ydesc, void *y,
    cnnlTensorDescriptor_t stats, void *m, void *s) {
  static auto submit = original<decltype(&cnnlLayerNormForward_v2)>("cnnlLayerNormForward_v2");
  if (cnnlGetQueue(h, &last_queue) != CNNL_STATUS_SUCCESS || !last_queue || !m || !s || axis != 1)
    std::abort();
  auto status = submit(h, norm, xdesc, x, axis, param, w, b, eps, scratch, bytes, ydesc, y,
                       stats, m, s);
  if (status == CNNL_STATUS_SUCCESS) ++forwards;
  saved_mean = m;
  saved_inv = s;
  return status;
}

extern "C" cnnlStatus_t cnnlLayerNormBackward_v3(
    cnnlHandle_t h, cnnlNormDescriptor_t norm, cnnlTensorDescriptor_t xdesc, const void *x,
    int axis, cnnlTensorDescriptor_t dydesc, const void *dy, cnnlTensorDescriptor_t param,
    const void *w, cnnlTensorDescriptor_t stats, const void *m, const void *s,
    void *scratch, size_t bytes, cnnlTensorDescriptor_t dxdesc, void *dx, void *dw, void *db) {
  static auto submit = original<decltype(&cnnlLayerNormBackward_v3)>("cnnlLayerNormBackward_v3");
  cnrtQueue_t q = nullptr;
  if (cnnlGetQueue(h, &q) != CNNL_STATUS_SUCCESS || q != last_queue ||
      m != saved_mean || s != saved_inv || forwards != backwards + 1) std::abort();
  auto status = submit(h, norm, xdesc, x, axis, dydesc, dy, param, w, stats, m, s, scratch,
                       bytes, dxdesc, dx, dw, db);
  if (status == CNNL_STATUS_SUCCESS) ++backwards;
  return status;
}

void verify_trace(unsigned expected, void *stream) {
  if (forwards != expected || backwards != expected || stream != last_queue) std::abort();
  std::printf("vendor forward=%u backward=%u queue=%p shared_stats=1\n",
              forwards, backwards, stream);
}
