#include <infini/ops/contracts/add.h>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "../../../common/cuda_style/add/submission.h"
#include "../../../common/cuda_style/pointwise_layout.h"

#include "../training_backend.h"
#include <algorithm>
#include <cstdint>
#include <limits>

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

class AddPlan final : public sdk::Implementation<Contract> {
public:
  explicit AddPlan(const Contract::Args &args)
      : submission_(args.input, args.other, args.out) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    double alpha = attrs.alpha;
    if (args.input.dtype() == DataType::kFloat16)
      alpha = Caster<device>::Cast<float>(Caster<device>::Cast<__half>(alpha));
    else if (args.input.dtype() == DataType::kBFloat16)
      alpha = Caster<device>::Cast<float>(Caster<device>::Cast<__maca_bfloat16>(alpha));
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input.data(),
                    args.other.data(), const_cast<void *>(args.out.data()), alpha);
  }

private:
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
  if (args.out.numel() && args.out.data() &&
      (args.out.data() == args.input.data() || args.out.data() == args.other.data()))
    return Support::No("MetaX Add requires disjoint output storage");
  int current = -1;
  if (Backend::GetDevice(&current) != Backend::kSuccess || current != context.device.index())
    return Support::No("MetaX Add requires its owning device");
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
