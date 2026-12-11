#pragma once

#include <infini/ops/runtime.h>

#include <ATen/ops/add.h>
#include <ATen/ops/cat.h>
#include <ATen/ops/matmul.h>
#include <ATen/ops/mul.h>

namespace infini::ops::aten {

template <class Backend> struct BinarySubmission {
  // The fixed slot 1 Add uses the current Torch stream and prepared views.
  static void add(const Tensor &input, const Tensor &other, double alpha, const Tensor &out) {
    auto lhs = Backend::view(input);
    auto result = Backend::view(out);
    const auto scale = lhs.is_floating_point() ? at::Scalar(alpha)
                                              : at::Scalar(static_cast<std::int64_t>(alpha));
    at::add_out(result, lhs, Backend::view(other), scale);
  }

  static void mul(const Context &context, const Tensor &input, const Tensor &other,
                  const Tensor &out) {
    const auto guard = Backend::guard(context);
    auto result = Backend::view(out);
    at::mul_out(result, Backend::view(input), Backend::view(other));
  }

  static void matmul(const Context &context, const Tensor &input, const Tensor &other,
                     const Tensor &out) {
    const auto guard = Backend::guard(context);
    auto result = Backend::view(out);
    at::matmul_out(result, Backend::view(input), Backend::view(other));
  }

  static void cat(const Context &context, const std::vector<Tensor> &inputs, std::int64_t dim,
                  const Tensor &out) {
    const auto guard = Backend::guard(context);
    std::vector<at::Tensor> sources;
    sources.reserve(inputs.size());
    for (const auto &input : inputs)
      sources.push_back(Backend::view(input, context.device.index()));
    auto result = Backend::view(out);
    at::cat_out(result, sources, dim);
  }
};

} // namespace infini::ops::aten
