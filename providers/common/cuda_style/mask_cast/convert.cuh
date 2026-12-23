#pragma once

#include <infini/ops/runtime.h>
#include <infini/ops/detail/dtype.h>
#include <algorithm>
#include <cstdint>

namespace infini::ops::cuda_style::mask_cast {
inline bool supports(DataType from, DataType to) {
  auto integer = [](DataType t) { return t == DataType::kInt64 || t == DataType::kInt32; };
  return (integer(from) && ::infini::ops::detail::is_boolean_dtype(to)) || (::infini::ops::detail::is_boolean_dtype(from) && integer(to));
}

// Read the byte representation so noncanonical true values normalize to one.
template<class In, class Out>
__global__ void convert(const In *src, Out *dst, std::size_t n) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += std::size_t(blockDim.x) * gridDim.x)
    dst[i] = static_cast<Out>(src[i] != 0);
}

// The calling provider validates the binding and checks the launch status.
template<class Stream>
void launch(Stream stream, const Tensor &input, const Tensor &out) {
  const auto n = input.numel();
  if (!n) return;
  const auto blocks = unsigned(std::min<std::size_t>(1 + (n - 1) / 256, 65535));
  const auto *src = input.data();
  auto *dst = const_cast<void *>(out.data());
  if (input.dtype() == DataType::kInt64)
    convert<<<blocks, 256, 0, stream>>>(static_cast<const std::int64_t *>(src), static_cast<bool *>(dst), n);
  else if (input.dtype() == DataType::kInt32)
    convert<<<blocks, 256, 0, stream>>>(static_cast<const std::int32_t *>(src), static_cast<bool *>(dst), n);
  else if (out.dtype() == DataType::kInt64)
    convert<<<blocks, 256, 0, stream>>>(static_cast<const unsigned char *>(src), static_cast<std::int64_t *>(dst), n);
  else
    convert<<<blocks, 256, 0, stream>>>(static_cast<const unsigned char *>(src), static_cast<std::int32_t *>(dst), n);
}
} // namespace infini::ops::cuda_style::mask_cast
