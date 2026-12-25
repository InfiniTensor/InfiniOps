#include <infini/ops/contracts/max_dim.h>

#include <cnrt.h>
#include <climits>
#include <memory>
#include <stdexcept>
#include <string>

extern "C" void cambricon_max_dim_rows(cnrtQueue_t, const void*, void*, void*, int, int);

namespace {
using namespace infini::ops;
using Contract = contracts::MaxDim;
constexpr auto device = Device::Type::kCambricon;

class MaxDimKernel final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &ctx, const Contract::Args &args,
               const Contract::Attrs &) override {
    if (!args.values.numel())
      return;
    cambricon_max_dim_rows(static_cast<cnrtQueue_t>(ctx.stream), args.input.data(),
                           const_cast<void *>(args.values.data()),
                           const_cast<void *>(args.indices.data()),
                           static_cast<int>(args.values.numel()),
                           static_cast<int>(args.input.size(args.input.ndim() - 1)));
    if (cnrtGetLastError() != cnrtSuccess)
      throw std::runtime_error("Cambricon MaxDim launch failed");
  }
};

struct cambricon_bang_max_dim final {
  static void publish(sdk::Registry &registry);
};

void cambricon_bang_max_dim::publish(sdk::Registry &registry) {
  const auto id = std::string("cambricon.bang.max_dim:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
      [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
        const auto rank = args.input.ndim();
        if (ctx.device.type() != device || !ctx.stream || rank == 0 || rank > 3 ||
            (attrs.dim != -1 && attrs.dim != static_cast<std::int64_t>(rank - 1)) ||
            !args.input.IsContiguous() || !args.values.IsContiguous() ||
            !args.indices.IsContiguous() || args.input.size(rank - 1) > INT_MAX ||
            args.values.numel() > INT_MAX)
          return Support::No("Cambricon MaxDim requires contiguous FP32 last-axis reduction");
        int current = -1;
        if (cnrtGetDevice(&current) != cnrtSuccess || current != ctx.device.index())
          return Support::No("Cambricon MaxDim requires its owning current device");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<MaxDimKernel>();
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_max_dim)
