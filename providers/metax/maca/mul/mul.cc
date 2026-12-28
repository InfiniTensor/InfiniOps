#include <infini/ops/contracts/mul.h>

#include "submission.h"
#include "context.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#include "../common/binary_plane.cuh"

namespace infini::ops::metax {

void MulSubmission::run(Backend::Stream stream, const void *input, const void *other,
                        void *out) const {
  implementation_.run(stream, input, other, out);
}

} // namespace infini::ops::metax

namespace {
using namespace infini::ops;
using Contract = contracts::Mul;
constexpr auto device = Device::Type::kMetax;

using Checks = metax_training::Backend;

// Remove singleton dimensions and view the result as [groups, rows, width].
// Both inputs can independently broadcast or permute their two leading axes.
// Keep physical strides at full width even when the logical count fits in 32 bits.
struct RowLayout {
  unsigned width = 0, rows = 1;
  Tensor::Stride x[3]{}, y[3]{};
};

RowLayout classify(const Contract::Args &a) {
  const auto n = a.out.numel();
  const auto type = a.out.dtype();
  if (n < 2048 || n > std::numeric_limits<unsigned>::max() || !a.out.IsContiguous() ||
      (type != DataType::kFloat32 && type != DataType::kFloat16 && type != DataType::kBFloat16))
    return {};
  if (a.input.numel() == n && a.other.numel() == n &&
      a.input.IsContiguous() && a.other.IsContiguous())
    return {static_cast<unsigned>(n), 1, {1}, {1}};

  RowLayout layout;
  const auto stride = [&](const Tensor &v, std::size_t axis) -> Tensor::Stride {
    const auto pad = a.out.ndim() - v.ndim();
    if (axis < pad || v.size(axis - pad) == 1) return 0;
    return v.stride(axis - pad);
  };
  unsigned slot = 0;
  for (auto axis = a.out.ndim(); axis-- > 0;) {
    if (a.out.size(axis) == 1) continue;
    if (slot == 3) return {};
    if (slot == 0) layout.width = a.out.size(axis);
    if (slot == 1) layout.rows = a.out.size(axis);
    layout.x[slot] = stride(a.input, axis);
    layout.y[slot] = stride(a.other, axis);
    ++slot;
  }
  const unsigned lanes = type == DataType::kFloat32 ? 4 : 8;
  const auto compatible = [&](const Tensor::Stride *s) {
    return s[0] == 0 || (s[0] == 1 && s[1] % lanes == 0 && s[2] % lanes == 0);
  };
  if (layout.width % lanes || !compatible(layout.x) || !compatible(layout.y)) return {};
  return layout;
}

template <class T>
struct alignas(16) Pack {
  static constexpr unsigned lanes = 16 / sizeof(T);
  T values[lanes];
};

template <class T>
__device__ Pack<T> load_row(const T *p, const Tensor::Stride *s, unsigned group,
                            unsigned row, unsigned col) {
  p += group * s[2] + row * s[1];
  Pack<T> result;
  if (s[0]) {
    __builtin_memcpy(&result, __builtin_assume_aligned(p + col, 16), 16);
  } else {
    const auto scale = *p;
#pragma unroll
    for (unsigned j = 0; j < Pack<T>::lanes; ++j) result.values[j] = scale;
  }
  return result;
}

template <class T, bool Dense>
__global__ void mul_packs(const T *x, const T *y, T *out, unsigned n, RowLayout layout) {
  constexpr unsigned lanes = Pack<T>::lanes;
  const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
  for (unsigned j = tid; j < n / lanes; j += gridDim.x * blockDim.x) {
    const unsigned i = j * lanes;
    Pack<T> a, b;
    if constexpr (Dense) {
      __builtin_memcpy(&a, __builtin_assume_aligned(x + i, 16), 16);
      __builtin_memcpy(&b, __builtin_assume_aligned(y + i, 16), 16);
    } else {
      const unsigned q = i / layout.width, col = i % layout.width;
      const unsigned group = q / layout.rows, row = q % layout.rows;
      a = load_row(x, layout.x, group, row, col);
      b = load_row(y, layout.y, group, row, col);
    }
#pragma unroll
    for (unsigned k = 0; k < lanes; ++k)
      a.values[k] = MulOp<device>{}(a.values[k], b.values[k]);
    __builtin_memcpy(__builtin_assume_aligned(out + i, 16), &a, 16);
  }
  if constexpr (Dense) {
    if (tid < n % lanes) {
      const unsigned i = n - n % lanes + tid;
      out[i] = MulOp<device>{}(x[i], y[i]);
    }
  }
}

template <class T>
void launch(mcStream_t stream, const Contract::Args &a, const RowLayout &layout) {
  const auto *x = static_cast<const T *>(a.input.data());
  const auto *y = static_cast<const T *>(a.other.data());
  auto *out = static_cast<T *>(const_cast<void *>(a.out.data()));
  const unsigned n = a.out.numel();
  const auto grid = std::min(65535u, 1 + (n / Pack<T>::lanes - 1) / 256);
  if (layout.width == n && layout.x[0] && layout.y[0])
    mul_packs<T, true><<<grid, 256, 0, stream>>>(x, y, out, n, layout);
  else
    mul_packs<T, false><<<grid, 256, 0, stream>>>(x, y, out, n, layout);
}

class MulPlan final : public metax::BoundMul {
public:
  explicit MulPlan(const Args &args)
      : layout_(classify(args)), submission_(args.input, args.other, args.out) {}

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.out.numel()) return;
    const auto stream = static_cast<mcStream_t>(ctx.stream);
    const auto bits = reinterpret_cast<std::uintptr_t>(a.input.data()) |
                      reinterpret_cast<std::uintptr_t>(a.other.data()) |
                      reinterpret_cast<std::uintptr_t>(a.out.data());
    Checks::check_launch();
    // Rebinding a cached plan can change all three alignments.
    if (metax_plane::run(stream, a, MulOp<device>{})) {
      Checks::check_launch();
      return;
    }
    if (!layout_.width || bits % 16) {
      submission_.run(stream, a.input.data(), a.other.data(), const_cast<void *>(a.out.data()));
    } else if (a.out.dtype() == DataType::kFloat32) {
      launch<float>(stream, a, layout_);
    } else if (a.out.dtype() == DataType::kFloat16) {
      launch<__half>(stream, a, layout_);
    } else {
      launch<__maca_bfloat16>(stream, a, layout_);
    }
    Checks::check_launch();
  }

private:
  RowLayout layout_;
  metax::MulSubmission submission_;
};

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
  if (!metax::BoundMul::current(context))
    return Support::No("MetaX Mul requires its owning device and stream");
  const int current = context.device.index();
  const auto count = args.out.numel();
  if (count == 0)
    return Support::Yes();
  if (args.out.data() && (args.input.data() == args.out.data() || args.other.data() == args.out.data()))
    return Support::No("MetaX Mul requires disjoint output");
  constexpr auto index_limit = std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
  // Only cache immutable launch limits. The active device and stream are live checks.
  static thread_local int ordinal = -1;
  static thread_local std::uint64_t capacity = 0;
  if (ordinal != current) {
    const auto block = RuntimeUtils<device>::GetOptimalBlockSize();
    int max_grid = 0, max_threads = 0;
    if (mcDeviceGetAttribute(&max_grid, mcDeviceAttributeMaxGridDimX, current) != mcSuccess ||
        mcDeviceGetAttribute(&max_threads, mcDeviceAttributeMaxThreadsPerBlock, current) != mcSuccess ||
        max_threads < block || max_threads < 256 || max_grid <= 0)
      return Support::No("MetaX Mul exceeds the supported launch range");
    capacity = std::min(index_limit, std::uint64_t(max_grid) * block);
    ordinal = current;
  }
  if (count > capacity)
    return Support::No("MetaX Mul exceeds the supported launch range");
  return Support::Yes();
}

struct metax_maca_mul final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_mul::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.metax.mul.0:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
                          [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
                            return std::make_unique<MulPlan>(args);
                          },
                          device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_mul)
