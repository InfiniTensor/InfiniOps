#pragma once

#include "base/i8_gemv.h"
#include "native/cuda/iluvatar/quantized_gemv.h"

namespace infini::ops {

template <>
class Operator<I8Gemv, Device::Type::kIluvatar, 0>
    : public IluvatarGemv<I8Gemv, false> {
 public:
  using IluvatarGemv::IluvatarGemv;
};

}  // namespace infini::ops
