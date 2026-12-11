#pragma once
#include "../../common/aten/tensor_view.h"

#include <c10/core/StreamGuard.h>
#include <cnrt.h>
#include <framework/core/MLUStream.h>

namespace infini::ops::cambricon::torch_mlu {
inline c10::Stream stream(const Context &context) {
  const auto ordinal = static_cast<c10::DeviceIndex>(context.device.index());
  return ::torch_mlu::getStreamFromExternal(static_cast<cnrtQueue_t>(context.stream), ordinal);
}

inline at::Tensor view(const Tensor &tensor, c10::DeviceIndex ordinal) {
  return aten::borrowed_view(tensor, c10::Device(c10::kPrivateUse1, ordinal));
}

inline at::Tensor view(const Tensor &tensor) {
  return view(tensor, static_cast<c10::DeviceIndex>(tensor.device().index()));
}

inline std::optional<at::Tensor> optional_view(const std::optional<Tensor> &tensor,
                                               c10::DeviceIndex ordinal) {
  return tensor ? std::optional<at::Tensor>{view(*tensor, ordinal)} : std::nullopt;
}
} // namespace infini::ops::cambricon::torch_mlu
