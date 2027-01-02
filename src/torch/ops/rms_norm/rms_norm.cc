#include "torch/ops/rms_norm/rms_norm.h"

#include "torch/instantiate.h"
#include "torch/stream_guard.h"
#include "torch/tensor_.h"

namespace infini::ops {

template <Device::Type kDev>
Operator<RmsNorm, kDev, 1>::Operator(const Tensor input, const Tensor weight,
                                     float eps, Tensor out)
    : RmsNorm{input, weight, eps, out},
      weight_shape_{weight.shape()},
      weight_strides_{weight.strides()},
      input_type_{input.dtype()},
      weight_type_{weight.dtype()},
      out_type_{out.dtype()},
      device_index_{out.device().index()} {}

template <Device::Type kDev>
Operator<RmsNorm, kDev, 1>::Operator(const Tensor input, const Tensor weight,
                                     Tensor out)
    : Operator{input, weight, 1e-6f, out} {}

template <Device::Type kDev>
void Operator<RmsNorm, kDev, 1>::operator()(const Tensor input,
                                            const Tensor weight, float eps,
                                            Tensor out) const {
  const TorchStreamGuard<kDev> guard{stream_, device_index_};
  auto at_input =
      ToAtenTensor<kDev>(const_cast<void*>(input.data()), input_shape_,
                         input_strides_, input_type_, device_index_);
  auto at_weight =
      ToAtenTensor<kDev>(const_cast<void*>(weight.data()), weight_shape_,
                         weight_strides_, weight_type_, device_index_);
  auto at_out = ToAtenTensor<kDev>(out.data(), out_shape_, out_strides_,
                                   out_type_, device_index_);

  // Match HF Gemma4UnifiedRMSNorm exactly:
  //   xf = x.float()
  //   mean_sq = xf.pow(2).mean(-1, keepdim=True) + eps
  //   out = (xf * mean_sq.pow(-0.5) * w.float()).to(x.dtype)
  // Every stage stays in float32 with the same PyTorch/Ascend ops as HF.
  auto xf = at_input.to(at::kFloat);
  auto mean_sq =
      at::mean(xf.pow(2), {-1}, true, c10::nullopt) + at::Scalar(eps);
  auto normed = xf * mean_sq.pow(-0.5);
  normed = normed * at_weight.to(at::kFloat);
  at_out.copy_(normed.to(at_input.scalar_type()));
}

INFINI_OPS_INSTANTIATE_TORCH_OPERATOR(RmsNorm, 1)

}  // namespace infini::ops
