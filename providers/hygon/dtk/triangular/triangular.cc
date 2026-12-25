#include <infini/ops/contracts/tril.h>
#include <infini/ops/contracts/triu.h>

#include "submission.h"

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kHygon;

template <class Contract, bool Upper>
class MaskPlan final : public sdk::Implementation<Contract> {
public:
  MaskPlan(const typename Contract::Args &args, const typename Contract::Attrs &attrs)
      : metadata_(triangular_detail::Validate(args.input, attrs.diagonal, args.out)) {}

  void execute(const Context &context, const typename Contract::Args &args,
               const typename Contract::Attrs &) override {
    hygon::triangular::submit<Upper>(args.input, args.out, static_cast<cudaStream_t>(context.stream),
                                     metadata_);
  }

private:
  triangular_detail::Metadata metadata_;
};

template <class Contract, bool Upper>
void register_mask(sdk::Registry &registry, const char *provider_id) {
  const auto id = std::string(provider_id) + ":" + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const typename Contract::Args &args,
         const typename Contract::Attrs &attrs) {
        try {
          triangular_detail::Validate(args.input, attrs.diagonal, args.out);
        } catch (const std::invalid_argument &error) {
          return Support::No(error.what());
        }
        int current = -1;
        if (cudaGetDevice(&current) != cudaSuccess || current < 0)
          return Support::No("Hygon Triangular could not query the current device");
        if (current != context.device.index())
          return Support::No("Hygon Triangular requires its owning device");
        return Support::Yes();
      },
      [](const Context &, const typename Contract::Args &args, const typename Contract::Attrs &attrs) {
        return std::make_unique<MaskPlan<Contract, Upper>>(args, attrs);
      },
      device});
  registry.set_default<Contract>(device, id);
}

struct hygon_dtk_triangular final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_triangular::publish(sdk::Registry &registry) {
  register_mask<contracts::Triu, true>(registry, "pilot.hygon.triu.0");
  register_mask<contracts::Tril, false>(registry, "pilot.hygon.tril.0");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_triangular)
