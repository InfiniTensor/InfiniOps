#pragma once

#include <infini/ops/runtime.h>

#include "dispatcher.h"
#include "native/cuda/nvidia/caster.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include "../../../common/cuda_style/mask_cast/convert.cuh"
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace infini::ops::nvidia::cast_detail {

inline bool supported_dtype(DataType type) {
  return type == DataType::kFloat32 || type == DataType::kFloat16 ||
         type == DataType::kBFloat16;
}

inline bool supported_pair(DataType input, DataType out) {
  if (cuda_style::mask_cast::supports(input, out)) return true;
  if (supported_dtype(input) && supported_dtype(out)) return true;
  return (input == DataType::kInt64 && (out == DataType::kInt32 || out == DataType::kInt64 ||
                                        out == DataType::kFloat32)) ||
         (input == DataType::kInt32 && (out == DataType::kInt64 || out == DataType::kInt32 ||
                                        out == DataType::kFloat32));
}

inline std::size_t width(DataType type) {
  if (::infini::ops::detail::is_boolean_dtype(type)) return 1;
  return type == DataType::kInt64 ? 8 :
         (type == DataType::kFloat32 || type == DataType::kInt32 ? 4 : 2);
}

inline bool contiguous_bytes(const Tensor &view, std::size_t &bytes) {
  if (view.shape().size() != view.strides().size())
    return false;
  bool empty = false;
  for (std::size_t axis = 0; axis < view.ndim(); ++axis) {
    if (view.stride(axis) < 0)
      return false;
    empty = empty || view.size(axis) == 0;
  }
  if (empty) {
    bytes = 0;
    return true;
  }
  const auto limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) /
                     width(view.dtype());
  std::size_t count = 1;
  for (std::size_t axis = view.ndim(); axis > 0; --axis) {
    const auto size = view.size(axis - 1);
    if ((size > 1 && view.stride(axis - 1) != static_cast<std::ptrdiff_t>(count)) ||
        size > limit / count)
      return false;
    count *= size;
  }
  bytes = count * width(view.dtype());
  return true;
}

inline bool valid_address(const Tensor &view, std::size_t bytes) {
  if (!bytes)
    return true;
  const auto start = reinterpret_cast<std::uintptr_t>(view.data());
  return start && start % width(view.dtype()) == 0 &&
         start <= std::numeric_limits<std::uintptr_t>::max() - bytes;
}

inline bool same_view(const Tensor &input, const Tensor &out) {
  return input.dtype() == out.dtype() && input.data() == out.data() &&
         input.shape() == out.shape() && input.strides() == out.strides();
}

inline bool supports(const Tensor &input, const Tensor &out, bool extended = false) {
  if (!extended && (!supported_dtype(input.dtype()) || !supported_dtype(out.dtype()))) return false;
  if (input.device().type() != Device::Type::kNvidia || input.device() != out.device() ||
      input.shape() != out.shape() || !supported_pair(input.dtype(), out.dtype()))
    return false;
  std::size_t input_bytes = 0, out_bytes = 0;
  if (!contiguous_bytes(input, input_bytes) || !contiguous_bytes(out, out_bytes) ||
      !valid_address(input, input_bytes) || !valid_address(out, out_bytes))
    return false;
  int current = -1;
  if (cudaGetDevice(&current) != cudaSuccess || current != input.device().index())
    return false;
  const auto ip = reinterpret_cast<std::uintptr_t>(input.data());
  const auto op = reinterpret_cast<std::uintptr_t>(out.data());
  const bool overlaps = input_bytes && out_bytes && ip < op + out_bytes && op < ip + input_bytes;
  return !overlaps || same_view(input, out);
}

// Device calculation from the fixed NVIDIA Cast kernel. Keep the explicit
// 64-bit base and the original Caster rounding for all reduced-float pairs.
template <typename InT, typename OutT>
__global__ void convert(const InT *input, OutT *out, std::size_t first,
                        std::size_t count) {
  const auto local = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (local < count)
    out[first + local] = Caster<Device::Type::kNvidia>::template Cast<OutT>(input[first + local]);
}

template <typename InT, typename OutT>
__global__ void convert_integer(const InT *input, OutT *out, std::size_t first,
                                std::size_t count) {
  const auto local = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (local < count) out[first + local] = static_cast<OutT>(input[first + local]);
}

__global__ void narrow_int64(const std::int64_t *input, std::uint32_t *out,
                             std::size_t first, std::size_t count) {
  const auto local = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (local < count)
    out[first + local] = static_cast<std::uint32_t>(static_cast<std::uint64_t>(input[first + local]));
}

inline void submit_integer(cudaStream_t stream, const Tensor &input, const Tensor &out,
                           std::size_t elements) {
  constexpr std::size_t cap = 65535u * 256u;
  for (std::size_t first = 0; first < elements;) {
    const auto count = std::min(cap, elements - first);
    const auto blocks = static_cast<unsigned>((count + 255) / 256);
    auto *dst = const_cast<void *>(out.data());
    if (input.dtype() == DataType::kInt64 && out.dtype() == DataType::kInt32)
      narrow_int64<<<blocks, 256, 0, stream>>>(static_cast<const std::int64_t *>(input.data()), static_cast<std::uint32_t *>(dst), first, count);
    else if (input.dtype() == DataType::kInt64 && out.dtype() == DataType::kFloat32)
      convert_integer<<<blocks, 256, 0, stream>>>(static_cast<const std::int64_t *>(input.data()), static_cast<float *>(dst), first, count);
    else if (input.dtype() == DataType::kInt64)
      convert_integer<<<blocks, 256, 0, stream>>>(static_cast<const std::int64_t *>(input.data()), static_cast<std::int64_t *>(dst), first, count);
    else if (out.dtype() == DataType::kInt64)
      convert_integer<<<blocks, 256, 0, stream>>>(static_cast<const std::int32_t *>(input.data()), static_cast<std::int64_t *>(dst), first, count);
    else if (out.dtype() == DataType::kInt32)
      convert_integer<<<blocks, 256, 0, stream>>>(static_cast<const std::int32_t *>(input.data()), static_cast<std::int32_t *>(dst), first, count);
    else
      convert_integer<<<blocks, 256, 0, stream>>>(static_cast<const std::int32_t *>(input.data()), static_cast<float *>(dst), first, count);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
      throw std::runtime_error(std::string("NVIDIA Cast: launch failed: ") + cudaGetErrorString(status));
    first += count;
  }
}

inline void submit(cudaStream_t stream, const Tensor &input, const Tensor &out,
                   std::size_t elements) {
  if (!elements || same_view(input, out))
    return;
  if (cuda_style::mask_cast::supports(input.dtype(), out.dtype())) {
    cuda_style::mask_cast::launch(stream, input, out);
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    return;
  }
  if (!supported_dtype(input.dtype())) {
    submit_integer(stream, input, out, elements);
    return;
  }
  constexpr auto device = Device::Type::kNvidia;
  using FloatTypes = List<DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16>;
  DispatchFunc<FloatTypes, FloatTypes>(
      {static_cast<std::int64_t>(input.dtype()), static_cast<std::int64_t>(out.dtype())},
      [&](auto tag) {
        using InT = TypeMapType<device, ListGet<0>(tag)>;
        using OutT = TypeMapType<device, ListGet<1>(tag)>;
        constexpr std::size_t cap = 65535u * 256u;
        for (std::size_t first = 0; first < elements;) {
          const auto count = std::min(cap, elements - first);
          const auto blocks = static_cast<unsigned>((count + 255) / 256);
          convert<InT, OutT><<<blocks, 256, 0, stream>>>(
              static_cast<const InT *>(input.data()), static_cast<OutT *>(const_cast<void *>(out.data())),
              first, count);
          const auto status = cudaGetLastError();
          if (status != cudaSuccess)
            throw std::runtime_error(std::string("NVIDIA Cast: launch failed: ") +
                                     cudaGetErrorString(status));
          first += count;
        }
      },
      "NVIDIA Cast");
}

} // namespace infini::ops::nvidia::cast_detail
