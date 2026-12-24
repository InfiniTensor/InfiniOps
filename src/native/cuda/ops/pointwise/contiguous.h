#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/ops/pointwise/contiguous.cuh"

namespace infini::ops::contiguous_pointwise {

template <typename Backend, bool kAllowStrided = false>
bool Supports(const Tensor input, const Tensor out) {
  const auto dtype = input.dtype();
  if (input.device().type() != Backend::kDeviceType ||
      input.device() != out.device() || dtype != out.dtype() ||
      (dtype != DataType::kFloat32 && dtype != DataType::kFloat16 &&
       dtype != DataType::kBFloat16) ||
      input.shape() != out.shape()) {
    return false;
  }
  if constexpr (kAllowStrided) {
    return pointwise_indexing::Supports(input, out);
  }
  return input.IsContiguous() && out.IsContiguous();
}

template <typename Backend, bool kAllowStrided = false, typename Function>
void Launch(const Tensor input, Tensor out, Function function, void* stream) {
  if constexpr (kAllowStrided) {
    // Cached operator metadata does not include the operand addresses.
    if (!Supports<Backend, kAllowStrided>(input, out)) {
      throw std::invalid_argument(
          "invalid CUDA pointwise layout or storage overlap");
    }
  } else {
    assert(Supports<Backend>(input, out));
  }
  const auto count = out.numel();
  if (!count) return;

  constexpr size_t threads = 256;
  const auto blocks =
      static_cast<unsigned>(std::min((count - 1) / threads + 1, size_t{65535}));
  DispatchFunc<
      List<DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16>>(
      {static_cast<int64_t>(out.dtype())},
      [&](auto tag) {
        using T = TypeMapType<Backend::kDeviceType, ListGet<0>(tag)>;
        const auto* source = static_cast<const T*>(input.data());
        auto* destination = static_cast<T*>(out.data());
        const auto cuda_stream = static_cast<typename Backend::Stream>(stream);
        if constexpr (kAllowStrided) {
          if (!input.IsContiguous() || !out.IsContiguous()) {
            ApplyStrided<Backend::kDeviceType, T>
                <<<blocks, threads, 0, cuda_stream>>>(
                    source, destination, count, function,
                    pointwise_indexing::MakeLayout(input, out));
            return;
          }
        }
        Apply<Backend::kDeviceType, T><<<blocks, threads, 0, cuda_stream>>>(
            source, destination, count, function);
      },
      "CUDA pointwise operation");
}

}  // namespace infini::ops::contiguous_pointwise
