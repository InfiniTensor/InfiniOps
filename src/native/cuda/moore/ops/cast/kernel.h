#ifndef INFINI_OPS_MOORE_CAST_KERNEL_H_
#define INFINI_OPS_MOORE_CAST_KERNEL_H_

#include <cstring>

#include "base/cast.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/runtime_.h"

namespace infini::ops {
namespace moore_cast_detail {
template <typename InT, typename OutT>
__global__ void Convert(const InT* input, OutT* out, size_t count, size_t rank,
                        const size_t* shape, const ptrdiff_t* input_strides,
                        const ptrdiff_t* out_strides) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const auto in = shape ? IndexToOffset(i, rank, shape, input_strides) : i;
    const auto dest = shape ? IndexToOffset(i, rank, shape, out_strides) : i;
    out[dest] = Caster<Device::Type::kMoore>::template Cast<OutT>(input[in]);
  }
}
}  // namespace moore_cast_detail

template <>
class Operator<Cast, Device::Type::kMoore> : public Cast {
 public:
  bool capture_safe() const override { return true; }
  Operator(const Tensor input, Tensor out) : Cast{input, out} {
    if (!output_size_ || (is_input_contiguous_ && is_out_contiguous_)) return;
    // Same metadata ownership/copy pattern as CudaSilu.
    const size_t shape_bytes = ndim_ * sizeof(Tensor::Size);
    const size_t stride_bytes = ndim_ * sizeof(Tensor::Stride);
    std::vector<std::byte> data(shape_bytes + 2 * stride_bytes);
    auto* ptr = metadata_.Allocate(data.size());
    shape_ = reinterpret_cast<Tensor::Size*>(ptr);
    in_strides_ = reinterpret_cast<Tensor::Stride*>(ptr + shape_bytes);
    device_out_strides_ =
        reinterpret_cast<Tensor::Stride*>(ptr + shape_bytes + stride_bytes);
    std::memcpy(data.data(), input_shape_.data(), shape_bytes);
    std::memcpy(data.data() + shape_bytes, input_strides_.data(), stride_bytes);
    std::memcpy(data.data() + shape_bytes + stride_bytes, out_strides_.data(),
                stride_bytes);
    if (musaMemcpy(ptr, data.data(), data.size(), musaMemcpyHostToDevice) !=
        musaSuccess)
      throw std::runtime_error("Moore Cast metadata copy failed");
  }

  static bool supports(const Tensor input, Tensor out) {
    const auto floating = [](DataType dtype) {
      return dtype == DataType::kFloat32 || dtype == DataType::kFloat16 ||
             dtype == DataType::kBFloat16;
    };
    if (input.device() != out.device() || input.shape() != out.shape() ||
        (!floating(input.dtype()) && input.dtype() != DataType::kInt8) ||
        !floating(out.dtype()))
      return false;
    for (size_t axis = 0; axis < input.ndim(); ++axis)
      if (input.stride(axis) < 0 || out.stride(axis) < 0 ||
          (out.size(axis) > 1 && out.stride(axis) == 0))
        return false;
    const auto span = [](const Tensor t) {
      if (!t.numel()) return size_t{0};
      size_t count = 1;
      for (size_t axis = 0; axis < t.ndim(); ++axis)
        count += (t.size(axis) - 1) * t.stride(axis);
      return count * kDataTypeToSize.at(t.dtype());
    };
    const auto begin = reinterpret_cast<uintptr_t>(input.data());
    const auto end = begin + span(input);
    const auto obegin = reinterpret_cast<uintptr_t>(out.data());
    const auto oend = obegin + span(out);
    return begin >= oend || obegin >= end ||
           (begin == obegin && input.dtype() == out.dtype() &&
            input.strides() == out.strides());
  }

  void operator()(const Tensor input, Tensor out) const override {
    if (!supports(input, out))
      throw std::invalid_argument(
          "Moore Cast does not support these views or aliases");
    if (!output_size_ || input.data() == out.data()) return;
    DispatchFunc<
        List<DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16,
             DataType::kInt8>,
        List<DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16>>(
        {static_cast<int64_t>(input_dtype_), static_cast<int64_t>(out_dtype_)},
        [&](auto tag) {
          using InT = TypeMapType<Device::Type::kMoore, ListGet<0>(tag)>;
          using OutT = TypeMapType<Device::Type::kMoore, ListGet<1>(tag)>;
          const auto blocks =
              std::min<size_t>((output_size_ + 255) / 256, 65535);
          moore_cast_detail::
              Convert<<<blocks, 256, 0, static_cast<musaStream_t>(stream_)>>>(
                  static_cast<const InT*>(input.data()),
                  static_cast<OutT*>(out.data()), output_size_, ndim_, shape_,
                  in_strides_, device_out_strides_);
        },
        "Moore Cast");
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess && "Moore Cast launch failed.");
  }

 private:
  CudaDeviceBuffer<Runtime<Device::Type::kMoore>> metadata_;
  Tensor::Size* shape_{nullptr};
  Tensor::Stride* in_strides_{nullptr};
  Tensor::Stride* device_out_strides_{nullptr};
};
}  // namespace infini::ops
#endif
