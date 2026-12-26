// Optional, test process only. Read back the actual descriptor and queue,
// then forward once to the linked vendor library. Never used in timings.
#include <cnnl.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>

namespace {
template <typename T>
T attribute(cnnlActivationDescriptor_t desc, cnnlActivationDescAttribute_t key) {
  T value{};
  std::size_t bytes = 0;
  if (cnnlGetActivationDescAttr(desc, key, &value, sizeof(value), &bytes) != CNNL_STATUS_SUCCESS ||
      bytes != sizeof(value))
    std::abort();
  return value;
}
} // namespace

extern "C" cnnlStatus_t cnnlActivationForward(cnnlHandle_t handle, cnnlActivationDescriptor_t desc,
    const void *alpha, cnnlTensorDescriptor_t src, const void *x, const void *beta,
    cnnlTensorDescriptor_t dst, void *y) {
  static auto submit = reinterpret_cast<decltype(&cnnlActivationForward)>(
      dlsym(RTLD_NEXT, "cnnlActivationForward"));
  cnrtQueue_t q = nullptr;
  Dl_info info{};
  if (!submit || !dladdr(reinterpret_cast<void *>(submit), &info) ||
      cnnlGetQueue(handle, &q) != CNNL_STATUS_SUCCESS || !q ||
      attribute<cnnlActivationMode_t>(desc, CNNL_ACTIVATION_MODE) != CNNL_ACTIVATION_GELU ||
      attribute<cnnlActivationPreference_t>(desc, CNNL_ACTIVATION_PREFERENCE) !=
          CNNL_ACTIVATION_HIGH_PRECISION)
    std::abort();
  const bool approx = attribute<bool>(desc, CNNL_ACTIVATION_APPROXIMATE);
  const auto status = submit(handle, desc, alpha, src, x, beta, dst, y);
  std::printf("cnnlActivationForward GELU high tanh=%d queue=%p status=%d dso=%s\n",
              int(approx), static_cast<void *>(q), int(status), info.dli_fname);
  std::fflush(stdout);
  return status;
}

extern "C" cnnlStatus_t cnnlCastDataType(cnnlHandle_t handle, cnnlTensorDescriptor_t src,
    const void *x, cnnlCastDataType_t type, cnnlTensorDescriptor_t dst, void *y) {
  static auto submit = reinterpret_cast<decltype(&cnnlCastDataType)>(
      dlsym(RTLD_NEXT, "cnnlCastDataType"));
  cnrtQueue_t q = nullptr;
  Dl_info info{};
  if (!submit || !dladdr(reinterpret_cast<void *>(submit), &info) ||
      cnnlGetQueue(handle, &q) != CNNL_STATUS_SUCCESS || !q)
    std::abort();
  const auto status = submit(handle, src, x, type, dst, y);
  std::printf("cnnlCastDataType type=%d queue=%p status=%d dso=%s\n",
              int(type), static_cast<void *>(q), int(status), info.dli_fname);
  std::fflush(stdout);
  return status;
}
