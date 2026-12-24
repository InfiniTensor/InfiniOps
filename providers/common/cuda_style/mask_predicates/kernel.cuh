#pragma once

#include <infini/ops/contracts/bool_and.h>
#include <infini/ops/contracts/less_equal_int64.h>
#include <infini/ops/contracts/where_tensor.h>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace infini::ops::cuda_style::mask_predicates {
using contracts::BoolAnd;
using contracts::LessEqualInt64;
using contracts::WhereTensor;

// Right-align the two operands. Leading and singleton dimensions use zero strides.
constexpr int max_rank = 4;

struct Broadcast {
  std::size_t extent[max_rank]{1, 1, 1, 1};
  std::size_t input_stride[max_rank]{};
  std::size_t other_stride[max_rank]{};
};

inline Broadcast broadcast(const Tensor &input, const Tensor &other, const Tensor &out) {
  Broadcast metadata;
  const auto rank = out.ndim();
  const auto input_pad = rank - input.ndim();
  const auto other_pad = rank - other.ndim();
  for (std::size_t i = 0; i < rank; ++i) {
    const auto axis = max_rank - rank + i;
    metadata.extent[axis] = out.size(i);
    if (i >= input_pad && input.size(i - input_pad) != 1)
      metadata.input_stride[axis] = input.stride(i - input_pad);
    if (i >= other_pad && other.size(i - other_pad) != 1)
      metadata.other_stride[axis] = other.stride(i - other_pad);
  }
  return metadata;
}

__device__ inline void offsets(const Broadcast &metadata, std::size_t i,
                               std::size_t &a, std::size_t &b) {
  a = b = 0;
  std::size_t remaining = i;
  for (int axis = max_rank - 1; axis >= 0; --axis) {
    const auto coordinate = remaining % metadata.extent[axis];
    remaining /= metadata.extent[axis];
    a += coordinate * metadata.input_stride[axis];
    b += coordinate * metadata.other_stride[axis];
  }
}
template <class T>
__global__ void predicate(const T *a, const T *b, bool *out, std::size_t n, Broadcast meta) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += std::size_t(gridDim.x) * blockDim.x) {
    std::size_t lhs, rhs;
    offsets(meta, i, lhs, rhs);
    if constexpr (std::is_same_v<T, bool>) out[i] = a[lhs] && b[rhs];
    else out[i] = a[lhs] <= b[rhs];
  }
}

template <class T>
__global__ void choose(const T *a, const T *b, const bool *mask, T *out,
                       std::size_t n, Broadcast values, Broadcast masks) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += std::size_t(gridDim.x) * blockDim.x) {
    std::size_t lhs, rhs, mask_offset, ignored_offset;
    offsets(values, i, lhs, rhs);
    offsets(masks, i, mask_offset, ignored_offset);
    out[i] = mask[mask_offset] ? a[lhs] : b[rhs];
  }
}

template <class T, class Stream>
void select_tensor(const WhereTensor::Args &a, unsigned blocks, Stream stream, Broadcast meta) {
  choose<<<blocks, 256, 0, stream>>>(static_cast<const T *>(a.input.data()),
      static_cast<const T *>(a.other.data()), static_cast<const bool *>(a.mask.data()),
      static_cast<T *>(const_cast<void *>(a.out.data())), a.out.numel(), meta,
      broadcast(a.mask, a.mask, a.out));
}

template <class Backend, class C>
class Plan final : public sdk::Implementation<C> {
public:
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const typename C::Args &a, const typename C::Attrs &) override {
    const auto n = a.out.numel();
    if (!n) return;
    const auto stream = static_cast<typename Backend::Stream>(ctx.stream);
    const auto blocks = unsigned(std::min<std::size_t>(1 + (n - 1) / 256, 65535));
    const auto meta = broadcast(a.input, a.other, a.out);
    if constexpr (std::is_same_v<C, WhereTensor>) {
      switch (a.out.dtype()) {
      case DataType::kFloat32: select_tensor<float>(a, blocks, stream, meta); break;
      case DataType::kFloat16:
      case DataType::kBFloat16: select_tensor<std::uint16_t>(a, blocks, stream, meta); break;
      case DataType::kInt64: select_tensor<std::int64_t>(a, blocks, stream, meta); break;
      case DataType::kBool: select_tensor<bool>(a, blocks, stream, meta); break;
      default: throw std::logic_error("invalid selection type");
      }
    } else {
      using T = std::conditional_t<std::is_same_v<C, BoolAnd>, bool, std::int64_t>;
      predicate<<<blocks, 256, 0, stream>>>(static_cast<const T *>(a.input.data()),
          static_cast<const T *>(a.other.data()), static_cast<bool *>(const_cast<void *>(a.out.data())),
          n, meta);
    }
    Backend::check_launch();
  }
};

template <class Backend, class C>
void add(sdk::Registry &registry, const std::string &id) {
  constexpr auto device = Backend::device;
  registry.add<C>({id, C::hash,
      [](const Context &ctx, const typename C::Args &a, const typename C::Attrs &) {
        if (a.out.ndim() > max_rank || !a.out.IsContiguous() || !ctx.stream || !Backend::current(ctx))
          return Support::No("Mask predicates require rank <= 4 and contiguous output on the owning stream");
        return Support::Yes();
      },
      [](const Context &, const typename C::Args &, const typename C::Attrs &) {
        return std::make_unique<Plan<Backend, C>>();
      }, device});
  registry.set_default<C>(device, id);
}

template<class Backend>
void add(sdk::Registry &r, const std::string &prefix) {
  add<Backend, BoolAnd>(r, prefix + ".bool_and:" + BoolAnd::hash);
  add<Backend, LessEqualInt64>(r, prefix + ".less_equal_int64:" + LessEqualInt64::hash);
  add<Backend, WhereTensor>(r, prefix + ".where_tensor:" + WhereTensor::hash);
}
} // namespace infini::ops::cuda_style::mask_predicates
