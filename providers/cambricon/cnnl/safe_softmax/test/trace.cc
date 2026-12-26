// Trace only in the diagnostic executable. Forward every call to CNNL.
#include <cnnl.h>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>

extern "C" cnnlStatus_t cnnlSoftmaxForward(cnnlHandle_t handle, cnnlSoftmaxAlgorithm_t algo,
    cnnlSoftmaxMode_t mode, const void *alpha, cnnlTensorDescriptor_t x_desc, const void *x,
    const void *beta, cnnlTensorDescriptor_t y_desc, void *y) {
  static auto real = reinterpret_cast<decltype(&cnnlSoftmaxForward)>(
      dlsym(RTLD_NEXT, "cnnlSoftmaxForward"));
  Dl_info info{};
  cnrtQueue_t queue = nullptr;
  if (!real || !dladdr(reinterpret_cast<void *>(real), &info) ||
      cnnlGetQueue(handle, &queue) != CNNL_STATUS_SUCCESS || !queue ||
      algo != CNNL_SOFTMAX_ACCURATE || mode != CNNL_SOFTMAX_MODE_MEDIUM_DIMENSION)
    std::abort();
  const auto status = real(handle, algo, mode, alpha, x_desc, x, beta, y_desc, y);
  std::printf("CNNL accurate queue=%p status=%d dso=%s\n", static_cast<void *>(queue),
              int(status), info.dli_fname);
  return status;
}
