#pragma once

#include <infini/ops/runtime.h>

#include "common/generic_utils.h"
#include "dispatcher.h"
#include "native/cuda/device_buffer.h"
#include "../metadata.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/runtime_utils.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace infini::ops::cuda_style {

// Kernel arguments are copied by the runtime at launch. Small broadcast and
// strided layouts therefore need no separately allocated device metadata.
inline constexpr std::size_t kInlineBinaryRank = 4;
enum class ScalarBroadcast { None, Left, Right };

inline bool constant_broadcast_offset(const Tensor &out,
                                      const Tensor::Strides &strides) {
  // Singleton axes never contribute to an offset.
  for (Tensor::Size axis = 0; axis < out.ndim(); ++axis)
    if (out.size(axis) > 1 && strides[axis] != 0)
      return false;
  return true;
}

struct InlineBinaryLayout {
  Tensor::Size shape[kInlineBinaryRank]{};
  Tensor::Stride out_strides[kInlineBinaryRank]{};
  Tensor::Stride input_strides[kInlineBinaryRank]{};
  Tensor::Stride other_strides[kInlineBinaryRank]{};
};
static_assert(std::is_trivially_copyable_v<InlineBinaryLayout>,
              "inline binary layout must be copied as a kernel argument");
static_assert(sizeof(InlineBinaryLayout) <= 256,
              "inline binary layout exceeds its kernel argument budget");

template <Device::Type device, class Storage, class KernelPolicy, class... Attributes>
__global__ void inline_binary_kernel(Storage *out, const Storage *input,
                                     const Storage *other, InlineBinaryLayout layout,
                                     Tensor::Size elements, Tensor::Size rank,
                                     bool out_contiguous, bool input_contiguous,
                                     bool other_contiguous, Attributes... attrs) {
  const Tensor::Size index = static_cast<Tensor::Size>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) return;
  const auto out_index = out_contiguous ? index : IndexToOffset(index, rank, layout.shape, layout.out_strides);
  const auto input_index = input_contiguous ? index : IndexToOffset(index, rank, layout.shape, layout.input_strides);
  const auto other_index = other_contiguous ? index : IndexToOffset(index, rank, layout.shape, layout.other_strides);
  out[out_index] = KernelPolicy::template apply<device>(input[input_index], other[other_index], attrs...);
}

// One block traverses only a single head (axis 1). Fold the outer
// singleton away, keep one 32-bit division and full-width physical strides.
template <Device::Type device, class Storage, class KernelPolicy, class... Attributes>
__global__ void plane_binary_kernel(Storage *out, const Storage *lhs, const Storage *rhs,
                                    InlineBinaryLayout layout, std::uint32_t width,
                                    std::uint32_t plane, Attributes... attrs) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= plane) return;
  const auto h = static_cast<Tensor::Stride>(blockIdx.y);
  const auto row = i / width;
  const auto r = static_cast<Tensor::Stride>(row);
  const auto c = static_cast<Tensor::Stride>(i - row * width);
  const auto x = h * layout.input_strides[1] + r * layout.input_strides[2] + c * layout.input_strides[3];
  const auto y = h * layout.other_strides[1] + r * layout.other_strides[2] + c * layout.other_strides[3];
  const auto z = h * layout.out_strides[1] + r * layout.out_strides[2] + c * layout.out_strides[3];
  out[z] = KernelPolicy::template apply<device>(lhs[x], rhs[y], attrs...);
}

// Two non-singleton axes share the same coordinates, including for
// sliced rows and broadcast operands. Keep physical offsets full width.
struct RowBinaryLayout {
  std::uint32_t columns = 0;
  Tensor::Stride lhs_row{}, lhs_col{}, rhs_row{}, rhs_col{}, out_row{}, out_col{};
};

template <Device::Type device, class Storage, class KernelPolicy, class... Attributes>
__global__ void row_binary_kernel(Storage *out, const Storage *input,
                                  const Storage *other, RowBinaryLayout layout,
                                  Tensor::Size elements, Attributes... attrs) {
  const auto index = static_cast<Tensor::Size>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) return;
  const auto linear = static_cast<std::uint32_t>(index);
  const auto quotient = linear / layout.columns;
  const auto row = static_cast<Tensor::Stride>(quotient);
  const auto col = static_cast<Tensor::Stride>(linear - quotient * layout.columns);
  const auto lhs = row * layout.lhs_row + col * layout.lhs_col;
  const auto rhs = row * layout.rhs_row + col * layout.rhs_col;
  const auto dst = row * layout.out_row + col * layout.out_col;
  out[dst] = KernelPolicy::template apply<device>(input[lhs], other[rhs], attrs...);
}

// Direction is selected at submission. Neither variant carries layout
// metadata nor runs stride arithmetic. Keep policy operand order unchanged.
template <bool LeftScalar, Device::Type device, class Storage, class KernelPolicy,
          class... Attributes>
__global__ void linear_scalar_binary_kernel(Storage *out, const Storage *input,
                                            const Storage *other, Tensor::Size elements,
                                            Attributes... attrs) {
  const Tensor::Size index = static_cast<Tensor::Size>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) return;
  out[index] = KernelPolicy::template apply<device>(input[LeftScalar ? 0 : index],
                                                    other[LeftScalar ? index : 0], attrs...);
}

template <class Backend, class KernelPolicy,
          class Metadata = LocalMetadata<CudaDeviceBuffer<Backend>>, bool Inline = true> class BinarySubmission {
  static constexpr auto device = Backend::kDeviceType;

public:
  BinarySubmission(const Tensor &input, const Tensor &other, const Tensor &out)
      : BinarySubmission(out, broadcast_strides(input, out), broadcast_strides(other, out),
                         input.shape() == out.shape() && input.IsContiguous(),
                         other.shape() == out.shape() && other.IsContiguous()) {}

  // The old base object has already prepared broadcast strides. Borrow them
  // for the metadata upload so the compatibility path prepares them once.
  BinarySubmission(const Tensor &out, const Tensor::Strides &input_strides,
                   const Tensor::Strides &other_strides, bool input_contiguous,
                   bool other_contiguous)
      : elements_(out.numel()), rank_(out.ndim()), dtype_(out.dtype()),
        input_contiguous_(input_contiguous), other_contiguous_(other_contiguous),
        out_contiguous_(out.IsContiguous()) {
    // The kernel does not read any metadata when all operands use linear
    // indexing. Only high-rank non-linear layouts need a separate upload.
    if (!rank_ || !elements_ ||
        (input_contiguous_ && other_contiguous_ && out_contiguous_))
      return;
    if constexpr (Inline) {
      if (out_contiguous_) {
        if (other_contiguous_ && constant_broadcast_offset(out, input_strides))
          scalar_broadcast_ = ScalarBroadcast::Left;
        else if (input_contiguous_ && constant_broadcast_offset(out, other_strides))
          scalar_broadcast_ = ScalarBroadcast::Right;
        if (scalar_broadcast_ != ScalarBroadcast::None)
          return;
      }
      // Row layout only needs two non-singleton axes.  It is valid for a
      // higher-rank tensor with singleton leading or middle axes as well, so
      // do not force such tensors through the device metadata path.
      if (elements_ <= std::numeric_limits<std::uint32_t>::max()) {
        Tensor::Size row = rank_, col = rank_;
        for (Tensor::Size axis = 0; axis < rank_; ++axis) {
          if (out.size(axis) == 1) continue;
          if (row == rank_) row = axis;
          else if (col == rank_) col = axis;
          else {
            col = rank_;
            break;
          }
        }
        if (col != rank_) {
          const auto width = static_cast<Tensor::Stride>(out.size(col));
          row_layout_ = {static_cast<std::uint32_t>(width),
                         input_contiguous_ ? width : input_strides[row],
                         input_contiguous_ ? 1 : input_strides[col],
                         other_contiguous_ ? width : other_strides[row],
                         other_contiguous_ ? 1 : other_strides[col],
                         out.stride(row), out.stride(col)};
          return;
        }
      }
      if (rank_ <= kInlineBinaryRank) {
        inline_layout_ = true;
        for (Tensor::Size axis = 0; axis < rank_; ++axis) {
          layout_.shape[axis] = out.shape()[axis];
          layout_.out_strides[axis] = out.strides()[axis];
          layout_.input_strides[axis] = input_strides[axis];
          layout_.other_strides[axis] = other_strides[axis];
        }
        return;
      }
    }
    const auto shape_bytes = rank_ * sizeof(Tensor::Size);
    const auto stride_bytes = rank_ * sizeof(Tensor::Stride);
    std::vector<std::byte> host(3 * (shape_bytes + stride_bytes));
    auto *data = metadata_.Allocate(host.size());
    std::size_t offset = 0;
    const auto append = [&](auto *source, auto *&target, std::size_t bytes) {
      using Element = std::remove_pointer_t<std::decay_t<decltype(target)>>;
      target = reinterpret_cast<Element *>(data + offset);
      std::memcpy(host.data() + offset, source, bytes);
      offset += bytes;
    };
    append(out.shape().data(), input_shape_, shape_bytes);
    append(out.shape().data(), other_shape_, shape_bytes);
    append(out.shape().data(), out_shape_, shape_bytes);
    append(input_strides.data(), input_strides_, stride_bytes);
    append(other_strides.data(), other_strides_, stride_bytes);
    append(out.strides().data(), out_strides_, stride_bytes);
    if (Backend::Memcpy(data, host.data(), host.size(), Backend::kMemcpyHostToDevice) != Backend::kSuccess)
      throw std::runtime_error(KernelPolicy::metadata_error);
    metadata_.publish();
  }

  bool empty() const { return elements_ == 0; }

  template <class... Attributes>
  void run(typename Backend::Stream stream, const void *input, const void *other,
           void *out, Attributes... attrs) const {
    if (empty())
      return;
    metadata_.validate(stream);
    Metadata::check_launch();
    DispatchFunc<AllTypes, AllCudaBlockSizes>(
        {static_cast<int64_t>(dtype_), block_size_},
        [&](auto tag) {
          using Storage = TypeMapType<device, ListGet<0>(tag)>;
          constexpr int size = ListGet<1>(tag);
          const dim3 block(std::min(static_cast<Tensor::Size>(block_size_), elements_));
          const dim3 grid(utils::CeilDiv(elements_, block.x));
          if (scalar_broadcast_ != ScalarBroadcast::None) {
            auto *dst = static_cast<Storage *>(out);
            auto *lhs = static_cast<const Storage *>(input);
            auto *rhs = static_cast<const Storage *>(other);
            if (scalar_broadcast_ == ScalarBroadcast::Left)
              linear_scalar_binary_kernel<true, device, Storage, KernelPolicy>
                  <<<grid, block, 0, stream>>>(dst, lhs, rhs, elements_, attrs...);
            else
              linear_scalar_binary_kernel<false, device, Storage, KernelPolicy>
                  <<<grid, block, 0, stream>>>(dst, lhs, rhs, elements_, attrs...);
            return;
          }
          if (row_layout_.columns) {
            row_binary_kernel<device, Storage, KernelPolicy><<<grid, block, 0, stream>>>(
                static_cast<Storage *>(out), static_cast<const Storage *>(input),
                static_cast<const Storage *>(other), row_layout_, elements_, attrs...);
            return;
          }
          if (inline_layout_) {
            if constexpr (device == Device::Type::kNvidia) {
              if (rank_ == 4 && layout_.shape[0] == 1 &&
                  layout_.shape[1] > 0 && layout_.shape[1] <= 65535 &&
                  layout_.shape[3] >= 32 && elements_ <= 0x7fffffffu) {
                const auto plane = static_cast<std::uint32_t>(elements_ / layout_.shape[1]);
                const dim3 planes((plane + block.x - 1) / block.x, layout_.shape[1]);
                plane_binary_kernel<device, Storage, KernelPolicy><<<planes, block, 0, stream>>>(
                    static_cast<Storage *>(out), static_cast<const Storage *>(input),
                    static_cast<const Storage *>(other), layout_, layout_.shape[3], plane, attrs...);
                return;
              }
            }
            inline_binary_kernel<device, Storage, KernelPolicy><<<grid, block, 0, stream>>>(
                static_cast<Storage *>(out), static_cast<const Storage *>(input),
                static_cast<const Storage *>(other), layout_, elements_, rank_, out_contiguous_,
                input_contiguous_, other_contiguous_, attrs...);
            return;
          }
          KernelPolicy::template launch<device, Storage, size>(grid, block, stream,
              static_cast<Storage *>(out), static_cast<const Storage *>(input),
              static_cast<const Storage *>(other), out_shape_, input_shape_, other_shape_,
              out_strides_, input_strides_, other_strides_, elements_, rank_, out_contiguous_,
              input_contiguous_, other_contiguous_, attrs...);
        },
        KernelPolicy::dispatch_name);
    Metadata::check_launch();
  }

private:
  static Tensor::Strides broadcast_strides(const Tensor &input, const Tensor &out) {
    Tensor::Strides strides(out.ndim(), 0);
    const auto leading = out.ndim() - input.ndim();
    for (Tensor::Size axis = 0; axis < input.ndim(); ++axis)
      strides[leading + axis] = input.size(axis) == 1 ? 0 : input.stride(axis);
    return strides;
  }

  const int block_size_ = RuntimeUtils<device>::GetOptimalBlockSize();
  Tensor::Size elements_, rank_;
  DataType dtype_;
  bool input_contiguous_, other_contiguous_, out_contiguous_;
  bool inline_layout_ = false;
  ScalarBroadcast scalar_broadcast_ = ScalarBroadcast::None;
  RowBinaryLayout row_layout_{};
  InlineBinaryLayout layout_{};
  Metadata metadata_;
  Tensor::Size *input_shape_ = nullptr, *other_shape_ = nullptr, *out_shape_ = nullptr;
  Tensor::Stride *input_strides_ = nullptr, *other_strides_ = nullptr, *out_strides_ = nullptr;
};

} // namespace infini::ops::cuda_style
