#pragma once

#include <infini/ops/rules/stateful_views_v1.h>

#include <array>
#include <cmath>

namespace infini::ops::rules {
namespace batch_norm_detail {

inline bool channel_vector(const Tensor &tensor, const Tensor &input) {
  return tensor.device() == input.device() && tensor.dtype() == input.dtype() &&
         tensor.ndim() == 1 && tensor.size(0) == input.size(1);
}

template <std::size_t Reads, std::size_t Writes>
Support validate_views(const std::array<const Tensor *, Reads> &reads,
                       const std::array<const Tensor *, Writes> &writes,
                       bool require_storage) {
  for (const auto *read : reads) {
    if (!read) continue;
    auto status = stateful_detail::view(*read, false, require_storage);
    if (!status) return status;
  }
  for (std::size_t i = 0; i < writes.size(); ++i) {
    if (!writes[i]) continue;
    auto status = stateful_detail::view(*writes[i], true, require_storage);
    if (!status) return status;
    for (const auto *read : reads) {
      if (!read) continue;
      status = stateful_detail::relationship(*read, *writes[i], require_storage);
      if (!status) return status;
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (!writes[j]) continue;
      status = stateful_detail::relationship(*writes[j], *writes[i], require_storage);
      if (!status) return status;
    }
  }
  return Support::Yes();
}

} // namespace batch_norm_detail

template <unsigned Version, class Args, class Attrs>
Support batch_norm_training(const Context &ctx, const Args &args, const Attrs &attrs,
                            bool require_storage, bool) {
  static_assert(Version == 1, "unsupported BatchNormTraining rule version");
  const auto &input = args.input;
  if (input.ndim() != 4 || input.dtype() != DataType::kFloat32 || input.device() != ctx.device ||
      !input.numel() || input.numel() == input.size(1) ||
      !std::isfinite(attrs.epsilon) || attrs.epsilon <= 0 || !std::isfinite(attrs.momentum) ||
      attrs.momentum < 0 || attrs.momentum > 1)
    return Support::No("BatchNormTraining requires FP32 NCHW with multiple samples per channel, positive epsilon and momentum in [0,1]");

  if (args.out.shape() != input.shape() || args.out.dtype() != input.dtype() ||
      args.out.device() != input.device())
    return Support::No("BatchNormTraining output must match input shape, dtype and device");
  for (const auto *tensor : {&args.running_mean, &args.running_variance,
                             &args.saved_mean, &args.saved_invstd}) {
    if (!batch_norm_detail::channel_vector(*tensor, input))
      return Support::No("BatchNormTraining requires length-C running and saved statistics");
  }
  if ((args.weight && !batch_norm_detail::channel_vector(*args.weight, input)) ||
      (args.bias && !batch_norm_detail::channel_vector(*args.bias, input)))
    return Support::No("BatchNormTraining affine operands must be length-C vectors");

  const std::array<const Tensor *, 3> reads{&input, args.weight ? &*args.weight : nullptr,
                                           args.bias ? &*args.bias : nullptr};
  const std::array<const Tensor *, 5> writes{&args.running_mean, &args.running_variance, &args.out,
                                            &args.saved_mean, &args.saved_invstd};
  return batch_norm_detail::validate_views(reads, writes, require_storage);
}

template <unsigned Version, class Args, class Attrs>
Support batch_norm_backward(const Context &ctx, const Args &args, const Attrs &attrs,
                            bool require_storage, bool) {
  static_assert(Version == 1, "unsupported BatchNormBackward rule version");
  if (attrs.epsilon && (!std::isfinite(*attrs.epsilon) || *attrs.epsilon < 0))
    return Support::No("BatchNormBackward requires finite nonnegative epsilon when supplied");
  const auto &input = args.input;
  const auto matches_input = [&](const Tensor &t) {
    return t.shape() == input.shape() && t.dtype() == input.dtype() && t.device() == input.device();
  };
  if (input.ndim() != 4 || input.dtype() != DataType::kFloat32 || input.device() != ctx.device ||
      !input.numel() || input.numel() == input.size(1) || !matches_input(args.grad_out) ||
      (args.grad_input && !matches_input(*args.grad_input)))
    return Support::No("BatchNormBackward requires matching FP32 NCHW input and input gradients");
  for (const auto *tensor : {&args.saved_mean, &args.saved_invstd,
        args.weight ? &*args.weight : nullptr, args.grad_weight ? &*args.grad_weight : nullptr,
        args.grad_bias ? &*args.grad_bias : nullptr}) {
    if (tensor && !batch_norm_detail::channel_vector(*tensor, input))
      return Support::No("BatchNormBackward requires length-C statistics, weight and parameter gradients");
  }
  const std::array<const Tensor *, 5> reads{&args.grad_out, &input, &args.saved_mean, &args.saved_invstd,
                                           args.weight ? &*args.weight : nullptr};
  const std::array<const Tensor *, 3> writes{args.grad_input ? &*args.grad_input : nullptr,
        args.grad_weight ? &*args.grad_weight : nullptr, args.grad_bias ? &*args.grad_bias : nullptr};
  return batch_norm_detail::validate_views(reads, writes, require_storage);
}

} // namespace infini::ops::rules
