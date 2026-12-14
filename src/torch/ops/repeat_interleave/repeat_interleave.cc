#include "torch/ops/repeat_interleave/repeat_interleave.h"

#include "torch/instantiate.h"
#include "torch/stream_guard.h"
#include "torch/tensor_.h"

namespace infini::ops {
namespace {

// PyTorch 2.1 uses a distinct optional type for ATen arguments.
c10::optional<int64_t> ToAtenOptionalInt(std::optional<int64_t> value) {
  if (value) return *value;
  return c10::nullopt;
}

}  // namespace

template <Device::Type kDev>
Operator<RepeatInterleave, kDev, 1>::Operator(const Tensor input,
                                              const int64_t repeats,
                                              const int64_t dim, Tensor out)
    : RepeatInterleave{input, repeats, dim, out} {}

template <Device::Type kDev>
Operator<RepeatInterleave, kDev, 1>::Operator(
    const Tensor input, const int64_t repeats, const std::optional<int64_t> dim,
    const std::optional<int64_t> output_size, Tensor out)
    : RepeatInterleave{input, repeats, dim, output_size, out} {}

template <Device::Type kDev>
Operator<RepeatInterleave, kDev, 1>::Operator(
    const Tensor input, const Tensor repeats, const std::optional<int64_t> dim,
    const std::optional<int64_t> output_size, Tensor out)
    : RepeatInterleave{input, repeats, dim, output_size, out} {}

template <Device::Type kDev>
void Operator<RepeatInterleave, kDev, 1>::operator()(const Tensor input,
                                                     const int64_t repeats,
                                                     const int64_t dim,
                                                     Tensor out) const {
  (*this)(input, repeats, dim, std::nullopt, out);
}

template <Device::Type kDev>
void Operator<RepeatInterleave, kDev, 1>::operator()(
    const Tensor input, const int64_t repeats, const std::optional<int64_t> dim,
    const std::optional<int64_t> output_size, Tensor out) const {
  const TorchStreamGuard<kDev> guard{stream_, device_index_};
  auto at_input =
      ToAtenTensor<kDev>(const_cast<void*>(input.data()), input_shape_,
                         input_strides_, input_type_, device_index_);
  auto at_out = ToAtenTensor<kDev>(out.data(), out_shape_, out_strides_,
                                   out_type_, device_index_);
  at_out.copy_(at::repeat_interleave(at_input, repeats, ToAtenOptionalInt(dim_),
                                     ToAtenOptionalInt(output_size)));
}

template <Device::Type kDev>
void Operator<RepeatInterleave, kDev, 1>::operator()(
    const Tensor input, const Tensor repeats, const std::optional<int64_t> dim,
    const std::optional<int64_t> output_size, Tensor out) const {
  const TorchStreamGuard<kDev> guard{stream_, device_index_};
  auto at_input =
      ToAtenTensor<kDev>(const_cast<void*>(input.data()), input_shape_,
                         input_strides_, input_type_, device_index_);
  auto at_repeats =
      ToAtenTensor<kDev>(const_cast<void*>(repeats.data()), repeats_shape_,
                         repeats_strides_, repeats_type_, device_index_);
  auto at_out = ToAtenTensor<kDev>(out.data(), out_shape_, out_strides_,
                                   out_type_, device_index_);
  auto result =
      at::repeat_interleave(at_input, at_repeats, ToAtenOptionalInt(dim_),
                            output_size.value_or(output_size_));
  assert(result.sizes() == at_out.sizes() &&
         "Repeat interleave output size must match the output buffer.");
  at_out.copy_(result);
}

INFINI_OPS_INSTANTIATE_TORCH_OPERATOR(RepeatInterleave, 1)

}  // namespace infini::ops
