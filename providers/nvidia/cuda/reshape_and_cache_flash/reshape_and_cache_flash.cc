#include <infini/ops/contracts/reshape_and_cache_flash.h>

#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::ReshapeAndCacheFlash;
constexpr auto device = Device::Type::kNvidia;

class CacheWritePlan final : public sdk::Implementation<Contract> {
public:
  explicit CacheWritePlan(const Contract::Args &a)
      : layout_(cuda_style::kv_write_geometry(a)) {}

  bool capture_safe() const override { return true; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    nvidia_kv_write::submit(static_cast<cudaStream_t>(context.stream), layout_,
        args.key.data(), args.value.data(), static_cast<const std::int64_t *>(args.slot_mapping.data()),
        const_cast<void *>(args.key_cache.data()), const_cast<void *>(args.value_cache.data()));
  }

private:
  nvidia_kv_write::Geometry layout_;
};

struct nvidia_cuda_reshape_and_cache_flash final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_reshape_and_cache_flash::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_KV_WRITE_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.reshape_and_cache_flash.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.reshape_and_cache_flash";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &, const Contract::Args &a, const Contract::Attrs &) {
        if (!cuda_style::packed_kv_write_layout(a) || !cuda_style::bounded_kv_write_grid(a))
          return Support::No("pinned KV write requires NVIDIA, contiguous head/slot dimensions and a bounded CUDA grid");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<CacheWritePlan>(args);
      },
      device});
#ifdef INFINIOPS_NVIDIA_KV_WRITE_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_reshape_and_cache_flash)
