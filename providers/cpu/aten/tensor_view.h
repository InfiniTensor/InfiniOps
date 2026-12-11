#pragma once
#include "../../common/aten/tensor_view.h"

namespace infini::ops::cpu::aten {
using infini::ops::aten::scalar_type;

inline at::Tensor view(const Tensor &tensor) {
  return infini::ops::aten::borrowed_view(tensor, c10::Device(c10::kCPU));
}

inline std::optional<at::Tensor> optional_view(const std::optional<Tensor> &tensor) {
  return tensor ? std::optional<at::Tensor>{view(*tensor)} : std::nullopt;
}

inline std::optional<at::ScalarType> optional_dtype(std::optional<DataType> dtype) {
  return dtype ? std::optional<at::ScalarType>{scalar_type(*dtype)} : std::nullopt;
}
} // namespace infini::ops::cpu::aten
