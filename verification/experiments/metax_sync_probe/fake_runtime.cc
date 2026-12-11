#include <mcr/mc_runtime_api.h>

#include <atomic>
#include <cerrno>

namespace {
std::atomic<unsigned> stream_calls{0};
std::atomic<unsigned> device_calls{0};
}

extern "C" mcError_t mcStreamSynchronize(mcStream_t stream) {
  ++stream_calls;
  if (errno != EDOM)
    return mcErrorUnknown;
  errno = EBUSY;
  return stream ? mcErrorInvalidValue : mcSuccess;
}

extern "C" mcError_t mcDeviceSynchronize() {
  ++device_calls;
  if (errno != EDOM)
    return mcErrorUnknown;
  errno = EAGAIN;
  return mcErrorInvalidValue;
}

extern "C" unsigned fake_stream_calls() { return stream_calls.load(); }
extern "C" unsigned fake_device_calls() { return device_calls.load(); }
