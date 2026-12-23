#include <infini/ops/contracts/add_v2.h>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "../../../common/cuda_style/add/submission.h"

#include "../training_backend.h"
#include <algorithm>
#include <cstdint>
#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::AddV2;
constexpr auto device = Device::Type::kMetax;
using Backend = Runtime<device>;

// AddV2's integer contract requires representable results. Preserve all
// 64 bits of the position index; a floating alpha conversion loses precision.
__global__ void add_integer(const std::uint64_t *x, const std::uint64_t *y,
                          std::uint64_t *z, std::size_t n, bool sx, bool sy) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += std::size_t(gridDim.x) * blockDim.x)
    z[i] = x[sx ? 0 : i] + y[sy ? 0 : i];
}

class IntegerAddPlan final : public sdk::Implementation<Contract> {
public:
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    const auto n = a.out.numel();
    if (!n) return;
    const auto grid = unsigned(std::min<std::size_t>(65535, 1 + (n - 1) / 256));
    add_integer<<<grid, 256, 0, static_cast<mcStream_t>(ctx.stream)>>>(
        static_cast<const std::uint64_t *>(a.input.data()),
        static_cast<const std::uint64_t *>(a.other.data()),
        static_cast<std::uint64_t *>(const_cast<void *>(a.out.data())),
        n, a.input.numel() == 1, a.other.numel() == 1);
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
    const auto compatible = [&](const Tensor &v) {
      return v.IsContiguous() && (v.numel() == 1 || v.shape() == args.out.shape());
    };
    if (attrs.alpha != 1 || !compatible(args.input) || !compatible(args.other) ||
        !args.out.IsContiguous() || !metax_training::Backend::current(context))
      return Support::No("MetaX INT64 AddV2 requires dense equal shapes or a scalar and unit alpha");
  } else if (args.out.dtype() != DataType::kFloat32 && args.out.dtype() != DataType::kFloat16 &&
      args.out.dtype() != DataType::kBFloat16 &&
      !(args.out.dtype() == DataType::kInt32 && attrs.alpha == 1))
    return Support::No("MetaX AddV2 requires FP32, FP16, BF16 or INT32 with alpha=1");
  constexpr auto max_elements = std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
  if (args.out.numel() > max_elements)
    return Support::No("MetaX AddV2 exceeds the kernel index range");
  if (args.out.numel() && args.out.data() &&
      (args.out.data() == args.input.data() || args.out.data() == args.other.data()))
    return Support::No("MetaX AddV2 requires disjoint output storage");
  int current = -1;
  if (Backend::GetDevice(&current) != Backend::kSuccess || current != context.device.index())
    return Support::No("MetaX AddV2 requires its owning device");
  return Support::Yes();
}

void register_add(sdk::Registry &registry) {
  const auto id = std::string("pilot.metax.add.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash, supports,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        if (args.out.dtype() == DataType::kInt64)
          return std::unique_ptr<sdk::Kernel<Contract>>(std::make_unique<IntegerAddPlan>());
        return std::unique_ptr<sdk::Kernel<Contract>>(std::make_unique<AddPlan>(args));
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(metax_maca_add_v2, register_add)
