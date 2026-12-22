#ifndef INFINI_OPS_TORCH_OPS_SLOW_CONV3D_CONV3D_H_
#define INFINI_OPS_TORCH_OPS_SLOW_CONV3D_CONV3D_H_

#include <ATen/ATen.h>

namespace infini::ops::detail {

inline void CopyConv3dResult(const at::Tensor& input, at::Tensor kernel,
                             const c10::optional<at::Tensor>& bias,
                             at::IntArrayRef kernel_size,
                             at::IntArrayRef stride, at::IntArrayRef padding,
                             at::Tensor& out) {
  TORCH_CHECK(kernel_size.size() == 3, "Expected a 3D kernel.");
  if (kernel.dim() == 2) {
    kernel = kernel.reshape(
        {kernel.size(0), -1, kernel_size[0], kernel_size[1], kernel_size[2]});
  }
  TORCH_CHECK(kernel.dim() == 5 && kernel.sizes().slice(2).equals(kernel_size),
              "Invalid conv3d weight shape.");
  const auto result = at::conv3d(input, kernel, bias, stride, padding);
  TORCH_CHECK(out.sizes().equals(result.sizes()),
              "Conv3d output shape mismatch.");
  out.copy_(result);
}

}  // namespace infini::ops::detail

#endif
