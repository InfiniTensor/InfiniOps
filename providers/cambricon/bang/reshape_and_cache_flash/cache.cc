#include <infini/ops/contracts/reshape_and_cache_flash.h>

#include "execution.h"

namespace {
using namespace infini::ops;
using Contract = contracts::ReshapeAndCacheFlash;
namespace cache = cambricon::cache;
constexpr auto device = Device::Type::kCambricon;

class CacheKernel final : public sdk::Implementation<Contract> {
public:
  explicit CacheKernel(const Contract::Args &args)
      : geometry_{args.key.dtype(), args.slot_mapping.size(0), args.key.size(1),
                  args.key.size(2), args.key_cache.size(1), args.key.stride(0),
                  args.value.stride(0), args.key.stride(1), args.value.stride(1),
                  args.key_cache.stride(0), args.value_cache.stride(0),
                  args.key_cache.stride(1), args.value_cache.stride(1),
                  args.key_cache.stride(2), args.value_cache.stride(2)},
        config_(geometry_.tokens ? cache::prepare<true>(args.key.device()) : cache::LaunchConfig{}) {}

  void execute(const Context &ctx, const Contract::Args &args,
               const Contract::Attrs &) override {
    cache::submit<true>(geometry_, config_, ctx.stream, args.key.data(), args.value.data(),
                        args.slot_mapping.data(), const_cast<void *>(args.key_cache.data()),
                        const_cast<void *>(args.value_cache.data()));
  }

private:
  cache::Geometry geometry_;
  cache::LaunchConfig config_;
};

struct cambricon_bang_cache final {
  static void publish(sdk::Registry &registry);
};

void cambricon_bang_cache::publish(sdk::Registry &registry) {
  const std::string id = std::string("pilot.cambricon.reshape_and_cache_flash.0:") + Contract::hash;
  registry.add<Contract>(
      {id, Contract::hash,
       [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
         if (args.slot_mapping.stride(0) != 1 || args.key.stride(2) != 1 ||
             args.value.stride(2) != 1 || args.key_cache.stride(3) != 1 ||
             args.value_cache.stride(3) != 1)
           return Support::No("Cambricon KV write requires contiguous slots and head lanes");
         return Support::Yes();
       },
       [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
         return std::make_unique<CacheKernel>(args);
       }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_cache)
