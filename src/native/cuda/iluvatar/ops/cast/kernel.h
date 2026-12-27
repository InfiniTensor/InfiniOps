#ifndef INFINI_OPS_ILUVATAR_CAST_KERNEL_H_
#define INFINI_OPS_ILUVATAR_CAST_KERNEL_H_

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "base/cast.h"
#include "native/cuda/iluvatar/caster.cuh"

namespace infini::ops {
namespace iluvatar_cast_detail {

constexpr int kMaxRank = 8;

// Passed by value through kernel parameters (well under the 4 KiB limit).
struct StridedLayout {
  int ndim;
  std::size_t shape[kMaxRank];
  std::ptrdiff_t in_strides[kMaxRank];
  std::ptrdiff_t out_strides[kMaxRank];
};

template <typename InT, typename OutT>
__global__ void Convert(const InT* __restrict__ input, OutT* __restrict__ out,
                        StridedLayout layout, std::size_t count) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  std::size_t rem = i, in_off = 0, out_off = 0;
  for (int d = layout.ndim - 1; d >= 0; --d) {
    const auto idx = rem % layout.shape[d];
    rem /= layout.shape[d];
    in_off += static_cast<std::size_t>(idx * layout.in_strides[d]);
    out_off += static_cast<std::size_t>(idx * layout.out_strides[d]);
  }
  out[out_off] =
      Caster<Device::Type::kIluvatar>::template Cast<OutT>(input[in_off]);
}

}  // namespace iluvatar_cast_detail

template <>
class Operator<Cast, Device::Type::kIluvatar> : public Cast {
 public:
  static bool supports(const Tensor input, Tensor out) {
    if (input.device().type() != Device::Type::kIluvatar ||
        input.device() != out.device() || input.shape() != out.shape() ||
        input.ndim() > iluvatar_cast_detail::kMaxRank ||
        !SupportedDtype(input.dtype()) || !SupportedDtype(out.dtype()))
      return false;
    if (!ValidLayout(input) || !ValidLayout(out)) return false;
    std::size_t input_bytes = 0, out_bytes = 0;
    if (!SpanBytes(input, &input_bytes) || !SpanBytes(out, &out_bytes) ||
        !ValidAddress(input, input_bytes) || !ValidAddress(out, out_bytes))
      return false;
    int current = -1;
    if (cudaGetDevice(&current) != cudaSuccess ||
        current != input.device().index())
      return false;
    const auto ip = reinterpret_cast<std::uintptr_t>(input.data());
    const auto op = reinterpret_cast<std::uintptr_t>(out.data());
    const bool overlap = input_bytes && out_bytes && ip < op + out_bytes &&
                         op < ip + input_bytes;
    return !overlap || SameView(input, out);
  }

  Operator(const Tensor input, Tensor out)
      : Cast{Checked(input, out), out}, device_{input.device()} {}

  void operator()(const Tensor input, Tensor out) const override {
    if (input.dtype() != input_dtype_ || out.dtype() != out_dtype_ ||
        input.shape() != input_shape_ || out.shape() != out_shape_ ||
        input.strides() != input_strides_ || out.strides() != out_strides_ ||
        input.device() != device_ || !supports(input, out))
      throw std::invalid_argument(
          "Iluvatar Cast: call metadata or alias changed after Make");
    if (output_size_ == 0 || SameView(input, out)) return;

    iluvatar_cast_detail::StridedLayout layout{};
    layout.ndim = static_cast<int>(ndim_);
    for (Tensor::Size i = 0; i < ndim_; ++i) {
      layout.shape[i] = input_shape_[i];
      layout.in_strides[i] = input_strides_[i];
      layout.out_strides[i] = out_strides_[i];
    }

    const auto stream = static_cast<cudaStream_t>(stream_);
    DispatchFunc<
        List<DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16>,
        List<DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16>>(
        {static_cast<int64_t>(input_dtype_), static_cast<int64_t>(out_dtype_)},
        [&](auto list_tag) {
          using InT =
              TypeMapType<Device::Type::kIluvatar, ListGet<0>(list_tag)>;
          using OutT =
              TypeMapType<Device::Type::kIluvatar, ListGet<1>(list_tag)>;
          constexpr std::size_t cap = 65535u * 256u;
          for (std::size_t first = 0; first < output_size_;) {
            const auto count = std::min(cap, output_size_ - first);
            const auto blocks = static_cast<unsigned>((count + 255) / 256);
            iluvatar_cast_detail::Convert<InT, OutT>
                <<<blocks, 256, 0, stream>>>(
                    static_cast<const InT*>(input.data()),
                    static_cast<OutT*>(out.data()), layout, first + count);
            const auto status = cudaGetLastError();
            if (status != cudaSuccess)
              throw std::runtime_error(
                  std::string("Iluvatar Cast: launch failed: ") +
                  cudaGetErrorString(status));
            first += count;
          }
        },
        "Iluvatar Cast");
  }

 private:
  static bool SupportedDtype(DataType type) {
    return type == DataType::kFloat32 || type == DataType::kFloat16 ||
           type == DataType::kBFloat16;
  }

  static std::size_t Width(DataType type) {
    return type == DataType::kFloat32 ? 4u : 2u;
  }

  static bool ValidLayout(const Tensor t) {
    if (t.shape().size() != t.strides().size()) return false;
    for (std::size_t axis = 0; axis < t.ndim(); ++axis) {
      if (t.stride(axis) < 0) return false;
    }
    return true;
  }

  // Bytes covered by the dense bounding box; used only for overlap checks.
  static bool SpanBytes(const Tensor t, std::size_t* bytes) {
    std::size_t span = 1;
    bool empty = false;
    for (std::size_t axis = 0; axis < t.ndim(); ++axis) {
      empty = empty || t.size(axis) == 0;
      const auto extent =
          t.size(axis) > 0
              ? static_cast<std::size_t>(t.stride(axis)) * (t.size(axis) - 1) +
                    1
              : 0;
      if (extent > std::numeric_limits<std::size_t>::max() /
                       std::max<std::size_t>(span, 1))
        return false;
      span = std::max(span, extent);
    }
    *bytes = empty ? 0 : span * Width(t.dtype());
    return true;
  }

  static bool ValidAddress(const Tensor t, std::size_t bytes) {
    if (bytes == 0) return true;
    const auto start = reinterpret_cast<std::uintptr_t>(t.data());
    return start && start % Width(t.dtype()) == 0 &&
           start <= std::numeric_limits<std::uintptr_t>::max() - bytes;
  }

  static bool SameView(const Tensor input, const Tensor out) {
    return input.dtype() == out.dtype() && input.data() == out.data() &&
           input.shape() == out.shape() && input.strides() == out.strides();
  }

  static Tensor Checked(const Tensor input, const Tensor out) {
    if (!supports(input, out))
      throw std::invalid_argument(
          "Iluvatar Cast: unsupported dtype/device/layout or alias");
    return input;
  }

  Device device_;
};
}  // namespace infini::ops
#endif
