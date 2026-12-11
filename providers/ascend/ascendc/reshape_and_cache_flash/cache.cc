#include <infini/ops/contracts/reshape_and_cache_flash.h>

#include "aclrtlaunch_reshape_and_cache_flash_strided.h"
#include "execution.h"

#include <stdexcept>

namespace infini::ops::ascend::cache {
#ifdef INFINIOPS_ASCEND_ATB_KV
INFINIOPS_INTERNAL bool try_atb(const Context &context,
                               const contracts::ReshapeAndCacheFlash::Args &args);
#endif

void submit(const Geometry &g, void *stream, const void *key, const void *value,
            const void *slots, void *key_cache, void *value_cache) {
  if (!g.tokens || !g.blocks)
    return;
  const auto status = aclrtlaunch_reshape_and_cache_flash_strided(
      1, static_cast<aclrtStream>(stream), const_cast<void *>(key), const_cast<void *>(value),
      const_cast<void *>(slots), key_cache, value_cache, g.tokens, g.heads, g.width, g.page,
      g.blocks, g.key_token, g.key_head, g.value_token, g.value_head, g.key_cache_block,
      g.key_cache_page, g.key_cache_head, g.value_cache_block, g.value_cache_page,
      g.value_cache_head, g.element_size);
  if (status != 0)
    throw std::runtime_error("AscendC paged KV launch failed with status " + std::to_string(status));
}
} // namespace infini::ops::ascend::cache

namespace {
using namespace infini::ops;
using Contract = contracts::ReshapeAndCacheFlash;
namespace cache = ascend::cache;
constexpr auto device = Device::Type::kAscend;

class CacheKernel final : public sdk::Kernel<Contract> {
public:
  explicit CacheKernel(const Contract::Args &args)
      : geometry_(cache::prepare(args.key, args.value, args.slot_mapping,
                                 args.key_cache, args.value_cache)) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
#ifdef INFINIOPS_ASCEND_ATB_KV
    if (cache::try_atb(context, args))
      return;
#endif
    cache::submit(geometry_, context.stream, args.key.data(), args.value.data(),
                  args.slot_mapping.data(), const_cast<void *>(args.key_cache.data()),
                  const_cast<void *>(args.value_cache.data()));
  }

private:
  cache::Geometry geometry_;
};

void register_cache(sdk::Registry &registry) {
#ifdef INFINIOPS_ASCEND_ATB_KV
  const std::string id = std::string("pilot.ascend.cann82.reshape_and_cache_flash.atb.1:") + Contract::hash;
#else
  const std::string id = std::string("pilot.ascend.cann82.reshape_and_cache_flash.0:") + Contract::hash;
#endif
  registry.add<Contract>(
      {id, Contract::hash,
       [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
         if (!context.stream)
           return Support::No("AscendC paged KV requires an explicit stream");
         if (args.slot_mapping.stride(0) != 1 || args.key.stride(2) != 1 ||
             args.value.stride(2) != 1 || args.key_cache.stride(3) != 1 ||
             args.value_cache.stride(3) != 1 ||
             args.key_cache.HasBroadcastDim() || args.value_cache.HasBroadcastDim() ||
             !cache::supports_geometry(args.key, args.value, args.slot_mapping,
                                       args.key_cache, args.value_cache))
           return Support::No("provider rejected metadata");
         return Support::Yes();
       },
       [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
         return std::make_unique<CacheKernel>(args);
       }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(ascend_ascendc_cache, register_cache)
