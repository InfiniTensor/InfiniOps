#pragma once

#include <infini/ops/runtime.h>

#include <ATen/ops/gelu.h>
#include <ATen/ops/relu.h>
#include <ATen/ops/hardsigmoid.h>
#include <ATen/ops/sigmoid.h>
#include <ATen/ops/silu.h>

namespace infini::ops::aten {

template <class Backend> struct ActivationSubmission {
  static void relu(const Context &context, const Tensor &input, const Tensor &out) {
    submit(context, input, out, [](at::Tensor &result, const at::Tensor &source) {
      at::relu_out(result, source);
    });
  }

  static void hardsigmoid(const Context &context, const Tensor &input, const Tensor &out) {
    submit(context, input, out, [](at::Tensor &result, const at::Tensor &source) {
      at::hardsigmoid_out(result, source);
    });
  }

  static void sigmoid(const Context &context, const Tensor &input, const Tensor &out) {
    submit(context, input, out, [](at::Tensor &result, const at::Tensor &source) {
      at::sigmoid_out(result, source);
    });
  }

  static void silu(const Context &context, const Tensor &input, const Tensor &out) {
    submit(context, input, out, [](at::Tensor &result, const at::Tensor &source) {
      at::silu_out(result, source);
    });
  }

  static void gelu(const Context &context, const Tensor &input,
                   const std::string &approximate, const Tensor &out) {
    submit(context, input, out, [&](at::Tensor &result, const at::Tensor &source) {
      at::gelu_out(result, source, approximate);
    });
  }

private:
  template <class Invoke>
  static void submit(const Context &context, const Tensor &input, const Tensor &out,
                     Invoke invoke) {
    const auto guard = Backend::guard(context);
    auto result = Backend::view(out);
    invoke(result, Backend::view(input));
  }
};

} // namespace infini::ops::aten
