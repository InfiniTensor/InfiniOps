#include <infini/ops/contracts/rotary_cache.h>
#include <cnrt.h>
#include "launch.h"

#include <limits>
#include <memory>

namespace {
using namespace infini::ops;
using Contract = contracts::RotaryCache;
constexpr auto device = Device::Type::kCambricon;

class RotaryCacheKernel final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    int dtype = 0;
    if (args.out.dtype() == DataType::kFloat16) dtype = 1;
    if (args.out.dtype() == DataType::kBFloat16) dtype = 2;
    launch_cambricon_rotary_cache(const_cast<void *>(args.out.data()), dtype,
                                  static_cast<int>(args.out.size(0)), static_cast<int>(args.out.size(1)),
                                  static_cast<float>(attrs.base),
                                  static_cast<cnrtQueue_t>(context.stream));
  }
};

struct cambricon_bang_rotary_cache final {
  static void publish(sdk::Registry &registry);
};

void cambricon_bang_rotary_cache::publish(sdk::Registry &registry) {
  const auto id = std::string("cambricon.bang.rotary_cache:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
      if (!args.out.size(1) || args.out.size(1) > 128 ||
          args.out.size(0) > static_cast<std::size_t>(std::numeric_limits<int>::max() / 128))
        return Support::No("Cambricon RotaryCache requires width <= 128 and int32-safe indexing");
      int current = -1;
      if (cnrtGetDevice(&current) != cnrtSuccess || current != context.device.index())
        return Support::No("Cambricon RotaryCache requires its owning device");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &, const Contract::Attrs &) {
      return std::make_unique<RotaryCacheKernel>();
    }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_rotary_cache)
