#include <infini/ops/contracts/add.h>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "../../../common/cuda_style/add/submission.h"
#include "../../../common/cuda_style/pointwise_layout.h"

#include "../training_backend.h"
#include "../common/primary_handle.h"
#include <algorithm>
#include <cstdint>
#include <limits>

#include "../common/binary_plane.cuh"

namespace {
using namespace infini::ops;
using Contract = contracts::Add;
constexpr auto device = Device::Type::kMetax;
using Backend = Runtime<device>;

// Add's integer contract requires representable results. Preserve all
// 64 bits of the position index; a floating alpha conversion loses precision.
__global__ void add_integer(const std::uint64_t *x, const std::uint64_t *y,
                          std::uint64_t *z, std::size_t n, bool sx, bool sy) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += std::size_t(gridDim.x) * blockDim.x)
    z[i] = x[sx ? 0 : i] + y[sy ? 0 : i];
}

using IntegerLayout = cuda_style::PointwiseLayout<3>;

bool linear_integer_add(const Contract::Args &a) {
  const auto linear = [&](const Tensor &v) {
    return v.IsContiguous() && (v.numel() == 1 || v.shape() == a.out.shape());
  };
  return a.out.IsContiguous() && linear(a.input) && linear(a.other);
}

__global__ void add_integer_strided(const std::uint64_t *x, const std::uint64_t *y,
                                    std::uint64_t *z, IntegerLayout layout,
                                    Tensor::Size rank, Tensor::Size n) {
  for (Tensor::Size i = Tensor::Size(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += Tensor::Size(gridDim.x) * blockDim.x) {
    Tensor::Size offsets[3]{};
    layout.offsets(i, rank, offsets);
    z[offsets[0]] = x[offsets[1]] + y[offsets[2]];
  }
}

class IntegerAddPlan final : public sdk::Implementation<Contract> {
  bool linear_;
  IntegerLayout layout_{};

public:
  explicit IntegerAddPlan(const Contract::Args &a) : linear_(linear_integer_add(a)) {
    if (linear_) return;
    layout_.assign(a.out);
    // Leading and singleton axes keep their zero strides for broadcasting.
    const auto bind = [&](const Tensor &v, unsigned slot) {
      const auto pad = a.out.ndim() - v.ndim();
      for (Tensor::Size i = 0; i < v.ndim(); ++i)
        if (v.size(i) != 1) layout_.strides[slot][pad + i] = v.stride(i);
    };
    bind(a.input, 1);
    bind(a.other, 2);
  }

  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    if (!metax_training::Backend::current(ctx))
      throw std::invalid_argument("MetaX integer Add requires the current device and stream");
    const auto n = a.out.numel();
    if (!n) return;
    const auto grid = unsigned(std::min<std::size_t>(65535, 1 + (n - 1) / 256));
    const auto stream = static_cast<mcStream_t>(ctx.stream);
    const auto *x = static_cast<const std::uint64_t *>(a.input.data());
    const auto *y = static_cast<const std::uint64_t *>(a.other.data());
    auto *z = static_cast<std::uint64_t *>(const_cast<void *>(a.out.data()));
    if (linear_)
      add_integer<<<grid, 256, 0, stream>>>(x, y, z, n, a.input.numel() == 1, a.other.numel() == 1);
    else
      add_integer_strided<<<grid, 256, 0, stream>>>(x, y, z, layout_, a.out.ndim(), n);
    metax_training::Backend::check_launch();
  }
};

// The contract has already checked broadcast compatibility. A contiguous
// [D] or [1,...,1,D] repeats exactly one row, in either operand position.
enum class AddLayout { Generic, Dense, LeftBias, RightBias };

AddLayout classify(const Contract::Args &a) {
  const auto type = a.out.dtype();
  const auto n = a.out.numel();
  if ((type != DataType::kFloat32 && type != DataType::kBFloat16) ||
      n < 2048 || !a.out.IsContiguous() || !a.input.IsContiguous() || !a.other.IsContiguous())
    return AddLayout::Generic;

  const unsigned lanes = type == DataType::kFloat32 ? 4 : 8;
  if (n % lanes) return AddLayout::Generic;
  if (a.input.numel() == n && a.other.numel() == n) return AddLayout::Dense;
  const auto width = a.out.size(a.out.ndim() - 1);
  if (width % lanes) return AddLayout::Generic;
  const auto bias = [width](const Tensor &v) {
    return v.ndim() && v.size(v.ndim() - 1) == width && v.numel() == width;
  };
  if (a.input.numel() == n && bias(a.other)) return AddLayout::RightBias;
  if (a.other.numel() == n && bias(a.input)) return AddLayout::LeftBias;
  return AddLayout::Generic;
}

template <class T, AddLayout layout>
__global__ void add_packs(const T *x, const T *y, T *z, unsigned count, unsigned row, double alpha) {
  constexpr unsigned lanes = 16 / sizeof(T);
  const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
  for (unsigned i = tid; i < count; i += gridDim.x * blockDim.x) {
    const unsigned ix = layout == AddLayout::LeftBias ? i % row : i;
    const unsigned iy = layout == AddLayout::RightBias ? i % row : i;
    alignas(16) T a[lanes], b[lanes];
    __builtin_memcpy(a, __builtin_assume_aligned(x + ix * lanes, 16), 16);
    __builtin_memcpy(b, __builtin_assume_aligned(y + iy * lanes, 16), 16);
#pragma unroll
    for (unsigned j = 0; j < lanes; ++j)
      a[j] = AddOp<device>{alpha}(a[j], b[j]);
    __builtin_memcpy(__builtin_assume_aligned(z + i * lanes, 16), a, 16);
  }
}

template <class T>
void submit_packs(Backend::Stream stream, const Contract::Args &a, AddLayout layout, double alpha) {
  constexpr unsigned lanes = 16 / sizeof(T);
  const auto count = static_cast<unsigned>(a.out.numel() / lanes);
  const auto row = static_cast<unsigned>(a.out.size(a.out.ndim() - 1) / lanes);
  const auto grid = std::min(65535u, (count + 255) / 256);
  auto *x = static_cast<const T *>(a.input.data());
  auto *y = static_cast<const T *>(a.other.data());
  auto *z = static_cast<T *>(const_cast<void *>(a.out.data()));
  if (layout == AddLayout::Dense)
    add_packs<T, AddLayout::Dense><<<grid, 256, 0, stream>>>(x, y, z, count, row, alpha);
  else if (layout == AddLayout::RightBias)
    add_packs<T, AddLayout::RightBias><<<grid, 256, 0, stream>>>(x, y, z, count, row, alpha);
  else
    add_packs<T, AddLayout::LeftBias><<<grid, 256, 0, stream>>>(x, y, z, count, row, alpha);
}

// A scalar may be read repeatedly, but only the full vector may be written.
// The common Add rule checks each input for partial overlap and exact views.
bool short_linear(const Contract::Args &a, double alpha) {
  const auto n = a.out.numel();
  const auto type = a.out.dtype();
  if (alpha != 1 || (type != DataType::kFloat32 && type != DataType::kBFloat16) ||
      n < 2048 || n > 32768 || !a.out.IsContiguous())
    return false;
  const auto linear = [&](const Tensor &t) {
    return t.IsContiguous() && (t.numel() == 1 || t.shape() == a.out.shape());
  };
  return linear(a.input) && linear(a.other);
}

// The generic dense kernel has restrict-qualified pointers. Use independent
// element loads for aliased tails and naturally aligned, non-packed views.
template <class T>
__global__ void add_in_place(const T *x, const T *y, T *z, unsigned n) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) z[i] = AddOp<device>{1.0}(x[i], y[i]);
}

template <class T>
void submit_in_place(Backend::Stream stream, const Contract::Args &a) {
  const auto n = static_cast<unsigned>(a.out.numel());
  add_in_place<<<(n + 1023) / 1024, 1024, 0, stream>>>(
      static_cast<const T *>(a.input.data()), static_cast<const T *>(a.other.data()),
      static_cast<T *>(const_cast<void *>(a.out.data())), n);
}

bool aliases_output(const Contract::Args &a) {
  return a.out.data() == a.input.data() || a.out.data() == a.other.data();
}

class AddPlan final : public sdk::Implementation<Contract> {
public:
  explicit AddPlan(const Contract::Args &args)
      : layout_(classify(args)), submission_(args.input, args.other, args.out) {}

  Support binding_support(const Context &) const override {
    if (!owner_.context || !(metax::current_context() == owner_))
      return Support::No("MetaX Add plan requires the preparing context");
    return Support::Yes();
  }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    double alpha = attrs.alpha;
    if (args.input.dtype() == DataType::kFloat16)
      alpha = Caster<device>::Cast<float>(Caster<device>::Cast<__half>(alpha));
    else if (args.input.dtype() == DataType::kBFloat16)
      alpha = Caster<device>::Cast<float>(Caster<device>::Cast<__maca_bfloat16>(alpha));
    // Metadata is fixed by the plan, but all three addresses can be rebound.
    const auto stream = static_cast<Backend::Stream>(context.stream);
    const auto addresses = reinterpret_cast<std::uintptr_t>(args.input.data()) |
                           reinterpret_cast<std::uintptr_t>(args.other.data()) |
                           reinterpret_cast<std::uintptr_t>(args.out.data());
    metax_training::Backend::check_launch();
    if (layout_ == AddLayout::Generic && metax_plane::run(stream, args, AddOp<device>{alpha})) {
      metax_training::Backend::check_launch();
      return;
    }
    if (layout_ == AddLayout::Generic || addresses % 16) {
      // A qualified scalar broadcast already uses the alias-safe linear
      // scalar kernel. Only the dense fallback needs another launch path.
      if (args.out.numel() && aliases_output(args) && args.input.numel() != 1 && args.other.numel() != 1) {
        if (args.input.dtype() == DataType::kFloat32)
          submit_in_place<float>(stream, args);
        else
          submit_in_place<__maca_bfloat16>(stream, args);
      } else {
        submission_.run(stream, args.input.data(), args.other.data(), const_cast<void *>(args.out.data()), alpha);
      }
    } else if (args.input.dtype() == DataType::kFloat32)
      submit_packs<float>(stream, args, layout_, alpha);
    else
      submit_packs<__maca_bfloat16>(stream, args, layout_, alpha);
    metax_training::Backend::check_launch();
  }

private:
  const metax::ContextIdentity owner_ = metax::current_context();
  AddLayout layout_;
  cuda_style::AddSubmission<Backend, cuda_style::LocalMetadata<CudaDeviceBuffer<Backend>>, true> submission_;
};

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
  if (args.out.dtype() == DataType::kInt64) {
    if (attrs.alpha != 1 || !metax_training::Backend::current(context))
      return Support::No("MetaX INT64 Add requires unit alpha and the current device");
    if (!linear_integer_add(args) && !IntegerLayout::fits(args.out))
      return Support::No("MetaX INT64 Add strided broadcast requires rank <= 4 and at most UINT32_MAX elements");
  } else if (args.out.dtype() != DataType::kFloat32 && args.out.dtype() != DataType::kFloat16 &&
      args.out.dtype() != DataType::kBFloat16 &&
      !(args.out.dtype() == DataType::kInt32 && attrs.alpha == 1))
    return Support::No("MetaX Add requires FP32, FP16, BF16 or INT32 with alpha=1");
  constexpr auto max_elements = std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
  if (args.out.numel() > max_elements)
    return Support::No("MetaX Add exceeds the kernel index range");
  if (args.out.numel() && args.out.data() && aliases_output(args) && !short_linear(args, attrs.alpha))
    return Support::No("MetaX Add alias requires short contiguous vectors and unit alpha");
  if (!metax_training::Backend::current(context))
    return Support::No("MetaX Add requires its owning device and stream");
  return Support::Yes();
}

struct metax_maca_add final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_add::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.metax.add.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash, supports,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        if (args.out.dtype() == DataType::kInt64)
          return std::unique_ptr<sdk::Kernel<Contract>>(std::make_unique<IntegerAddPlan>(args));
        return std::unique_ptr<sdk::Kernel<Contract>>(std::make_unique<AddPlan>(args));
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_add)
