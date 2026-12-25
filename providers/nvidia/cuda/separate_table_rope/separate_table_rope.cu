#include <infini/ops/contracts/separate_table_rope.h>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../../../common/cuda_style/separate_table_rope/submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::SeparateTableRope;
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

Support supports_rope(const Context &context, const Contract::Args &args,
                      const Contract::Attrs &attrs) {
  const auto floating = [](DataType dtype) {
    return dtype == DataType::kFloat16 || dtype == DataType::kBFloat16 ||
           dtype == DataType::kFloat32;
  };
  if (args.out.numel() && (!args.input.data() || !args.positions.data() ||
                           !args.sin_table.data() || !args.cos_table.data() || !args.out.data()))
    return Support::No("pinned separate-table RoPE preparation requires storage");
  if (!floating(args.input.dtype()) || !floating(args.sin_table.dtype()) ||
      (args.positions.dtype() != DataType::kInt32 && args.positions.dtype() != DataType::kInt64) ||
      args.positions.stride(-1) != 1 || args.input.stride(-1) != 1 || args.out.stride(-1) != 1 ||
      args.sin_table.stride(1) != 1 || args.cos_table.stride(1) != 1 ||
      args.sin_table.stride(0) != static_cast<Tensor::Stride>(args.sin_table.size(1)) ||
      args.cos_table.stride(0) != args.sin_table.stride(0) ||
      !separate_rope_nvidia::layout_supported(
          args.input, args.positions, args.sin_table, args.cos_table, attrs.is_neox, args.out))
    return Support::No("provider rejected metadata");
  int current = -1;
  if (Backend::GetDevice(&current) != Backend::kSuccess || current != context.device.index())
    return Support::No("NVIDIA separate-table RoPE requires its owning device");
  return Support::Yes();
}

class SeparateTableRopePlan final : public sdk::Implementation<Contract> {
public:
  bool capture_safe() const override { return false; }

  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input,
                    args.positions, args.sin_table, args.cos_table, attrs.is_neox, args.out);
  }

private:
  cuda_style::SeparateTableRopeSubmission<Backend> submission_;
};

struct nvidia_cuda_separate_table_rope final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_separate_table_rope::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_SEPARATE_TABLE_ROPE_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.separate_table_rope.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.separate_table_rope";
#endif
  registry.add<Contract>({
      id, Contract::hash, supports_rope,
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<SeparateTableRopePlan>();
      },
      device});
#ifdef INFINIOPS_NVIDIA_SEPARATE_TABLE_ROPE_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_separate_table_rope)
