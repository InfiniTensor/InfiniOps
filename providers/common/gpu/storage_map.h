#pragma once
#include "logical.h"

namespace {
inline View expanded(const Tensor &src, const Tensor &out) {
  View v(out);
  v.ptr = const_cast<void *>(src.data());
  const auto pad = out.ndim() - src.ndim();
  for (Size i = 0; i < v.rank; ++i)
    v.strides[i] = i < pad || src.size(i - pad) == 1 ? 0 : src.stride(i - pad);
  return v;
}

template<class F> void dispatch_storage(DataType type, F f) {
  switch (type) {
    case DataType::kBool: return f(bool{});
    case DataType::kInt8: return f(std::int8_t{});
    case DataType::kInt16: return f(std::int16_t{});
    case DataType::kInt32: return f(std::int32_t{});
    case DataType::kInt64: return f(std::int64_t{});
    case DataType::kUInt8: return f(std::uint8_t{});
    case DataType::kUInt16: return f(std::uint16_t{});
    case DataType::kUInt32: return f(std::uint32_t{});
    case DataType::kUInt64: return f(std::uint64_t{});
    case DataType::kFloat64: return f(double{});
    default: throw std::invalid_argument("unexpected storage dispatch");
  }
}
inline bool integral_or_double(DataType t) {
  return t == DataType::kFloat64 || t == DataType::kInt8 || t == DataType::kInt16 ||
         t == DataType::kInt32 || t == DataType::kInt64 || t == DataType::kUInt8 ||
         t == DataType::kUInt16 || t == DataType::kUInt32 || t == DataType::kUInt64;
}
template<class F>
__global__ void map_values(Size n, F transform) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x)
    transform(i);
}
template<class F> void submit_map(const Context &ctx, Size n, F f) {
  if (!n) return;
  map_values<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(n, f);
  check_launch();
}
} // namespace
