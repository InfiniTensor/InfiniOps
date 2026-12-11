#pragma once

#include "native/cuda/device_buffer.h"
#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "../../../common/cuda_style/copy/submission.h"

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace infini::ops::hygon {

using CopyRuntime = Runtime<Device::Type::kHygon>;

class CopyMetadata {
public:
  std::byte *upload(const std::vector<std::byte> &bytes) {
    auto *data = buffer_.Allocate(bytes.size());
    if (CopyRuntime::Memcpy(data, bytes.data(), bytes.size(),
                            CopyRuntime::kMemcpyHostToDevice) != CopyRuntime::kSuccess)
      throw std::runtime_error("CudaCopy metadata copy failed");
    return data;
  }

private:
  CudaDeviceBuffer<CopyRuntime> buffer_;
};

using CopySubmission = cuda_style::CopySubmission<CopyRuntime, CopyMetadata>;

} // namespace infini::ops::hygon
