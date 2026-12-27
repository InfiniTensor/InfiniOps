#pragma once

#include "base/i4_gemv.h"
#include "native/cuda/iluvatar/quantized_gemv.h"

namespace infini::ops {

template <>
class Operator<I4Gemv, Device::Type::kIluvatar, 0>
    : public IluvatarGemv<I4Gemv, true> {
 public:
  using IluvatarGemv::IluvatarGemv;
};

}  // namespace infini::ops
