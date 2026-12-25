#include <infini/ops/contracts/silu_and_mul.h>

#include <acl/acl.h>
#include "aclrtlaunch_infini_silu_bf16.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace {
using namespace infini::ops;
using Contract = contracts::SiluAndMul;

class PackedSilu final : public sdk::Implementation<Contract> {
public:
  PackedSilu(const Contract::Args &args, uint32_t tile)
      : tile_(tile), width_(args.out.size(-1)), tiles_(args.out.numel() / tile) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    const auto status = aclrtlaunch_infini_silu_bf16(
        std::min(tiles_, 40u), context.stream, const_cast<void *>(args.input.data()),
        const_cast<void *>(args.out.data()), tiles_, width_, tile_);
    if (status != ACL_SUCCESS)
      throw std::runtime_error("AscendC packed SiLU launch failed: " + std::to_string(status));
  }

private:
  const uint32_t tile_, width_, tiles_;
};

struct ascend_ascendc_silu final {
  static void publish(sdk::Registry &registry);
};

void ascend_ascendc_silu::publish(sdk::Registry &registry) {
  for (uint32_t tile : {128u, 512u}) {
    registry.add_binding_limited<Contract>({
        "ascend.ascendc.silu_and_mul.t" + std::to_string(tile), Contract::hash,
        [tile](const Context &ctx, const Contract::Args &args, const Contract::Attrs &) {
          if (!ctx.stream || args.input.dtype() != DataType::kBFloat16 ||
              (args.out.ndim() != 2 && args.out.ndim() != 3) || !args.out.numel() ||
              args.out.numel() > UINT32_MAX / 2 ||
              args.out.size(-1) % tile || !args.input.IsContiguous() || !args.out.IsContiguous() ||
              reinterpret_cast<uintptr_t>(args.input.data()) % 32 ||
              reinterpret_cast<uintptr_t>(args.out.data()) % 32)
            return Support::No("AscendC packed SiLU requires aligned contiguous BF16 tiles");
          int32_t current;
          const auto *soc = aclrtGetSocName();
          if (!soc || std::strcmp(soc, "Ascend910B2C") ||
              aclrtGetDevice(&current) != ACL_SUCCESS || current != ctx.device.index())
            return Support::No("AscendC packed SiLU requires the current 910B2C device");
          return Support::Yes();
        },
        [tile](const Context &, const Contract::Args &args, const Contract::Attrs &) {
          return std::make_unique<PackedSilu>(args, tile);
        }, Device::Type::kAscend});
  }
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_ascendc_silu)
