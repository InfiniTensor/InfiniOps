#ifndef INFINI_OPS_MOORE_RUNTIME_H_
#define INFINI_OPS_MOORE_RUNTIME_H_

#include <infini/rt/moore/runtime_.h>

#include "native/cuda/moore/runtime_utils.h"
#include "runtime.h"

namespace infini::ops::moore {

inline bool CanWarmup(Runtime<Device::Type::kMoore>::Stream stream) {
  musaStreamCaptureStatus status;
  return musaStreamIsCapturing(stream, &status) == musaSuccess &&
         status == musaStreamCaptureStatusNone;
}

}  // namespace infini::ops::moore

#endif
