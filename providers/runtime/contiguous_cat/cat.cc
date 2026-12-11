#include <infini/ops/contracts/cat.h>
#include <infini/rt.h>
#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::Cat;
namespace rt = infini::rt::runtime;

Support supports(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) {
  if (ctx.device.type() == Device::Type::kCpu || ctx.device.type() != infini::rt::runtime_device_type() ||
      args.out.device() != ctx.device || !args.out.IsContiguous())
    return Support::No("runtime Cat requires contiguous output on the current device");
  int current = -1;
  if (rt::GetDevice(&current) != rt::kSuccess || current != ctx.device.index())
    return Support::No("runtime Cat requires its owning current device");
  const auto width = args.out.element_size();
  if (!width || args.out.numel() > std::numeric_limits<std::size_t>::max() / width)
    return Support::No("runtime Cat output byte size overflows");
  for (const auto &input : args.inputs) {
    if (input.device() != ctx.device || !input.IsContiguous() ||
        input.numel() > std::numeric_limits<std::size_t>::max() / width)
      return Support::No("runtime Cat requires contiguous inputs on the same device");
  }
  return Support::Yes();
}

class Plan final : public sdk::Kernel<Contract> {
public:
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) override {
    if (!args.out.numel()) return;
    const auto rank = static_cast<int64_t>(args.out.ndim());
    const auto axis = attrs.dim < 0 ? attrs.dim + rank : attrs.dim;
    std::size_t outer = 1;
    for (int64_t i = 0; i < axis; ++i) outer *= args.out.size(i);
    const auto element_size = args.out.element_size();
    const auto output_pitch = (args.out.numel() / outer) * element_size;
    auto *output = static_cast<char *>(const_cast<void *>(args.out.data()));
    std::size_t offset = 0;
    for (const auto &input : args.inputs) {
      if (!input.numel()) continue;
      const auto bytes = (input.numel() / outer) * element_size;
      const auto *source = static_cast<const char *>(input.data());
      for (std::size_t row = 0; row < outer; ++row) {
        const auto status = rt::MemcpyAsync(output + row * output_pitch + offset,
                                            source + row * bytes, bytes,
                                            rt::kMemcpyDeviceToDevice,
                                            static_cast<rt::Stream>(ctx.stream));
        if (status != rt::kSuccess)
          throw std::runtime_error("InfiniRT Cat device copy failed: " + std::to_string(int(status)));
      }
      offset += bytes;
    }
  }
};
void register_provider(sdk::Registry &registry) {
  const auto id = std::string("runtime.contiguous.cat:") + Contract::hash;
  // Published device-specific Cat defaults still take precedence.
  registry.add<Contract>({id, Contract::hash, supports,
    [](const Context &, const Contract::Args &, const Contract::Attrs &) { return std::make_unique<Plan>(); },
    std::nullopt});
}
}
INFINIOPS_REGISTER_PROVIDER_SET(runtime_contiguous_cat, register_provider)
