#include <infini/ops/contracts/tril.h>
#include <infini/ops/contracts/triu.h>

#include "submission.h"

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;

template <class Contract, bool Upper>
class MaskPlan final : public sdk::Implementation<Contract> {
public:
  MaskPlan(const typename Contract::Args &args, const typename Contract::Attrs &attrs)
      : metadata_(triangular_detail::Validate(args.input, attrs.diagonal, args.out)) {}

  void execute(const Context &context, const typename Contract::Args &args,
               const typename Contract::Attrs &) override {
    metax::triangular::submit<Upper>(args.input, args.out,
                                    static_cast<mcStream_t>(context.stream), metadata_);
  }

private:
  triangular_detail::Metadata metadata_;
};

template <class Contract, bool Upper>
void register_mask(sdk::Registry &registry, const char *id) {
  registry.add<Contract>(
      {id, Contract::hash,
       [](const Context &context, const typename Contract::Args &args,
          const typename Contract::Attrs &attrs) {
         try {
           const auto metadata = triangular_detail::Validate(args.input, attrs.diagonal, args.out);
           if (metadata.elements) {
             if (const auto *reason = metax::triangular::launch_rejection(
                     context.device.index(), static_cast<mcStream_t>(context.stream)))
               return Support::No(reason);
           }
         } catch (const std::invalid_argument &error) {
           return Support::No(error.what());
         }
         return Support::Yes();
       },
       [](const Context &, const typename Contract::Args &args,
          const typename Contract::Attrs &attrs) {
         return std::make_unique<MaskPlan<Contract, Upper>>(args, attrs);
       },
       device});
  registry.set_default<Contract>(device, id);
}

struct metax_maca_triangular final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_triangular::publish(sdk::Registry &registry) {
  register_mask<contracts::Triu, true>(registry, "metax.maca.triu");
  register_mask<contracts::Tril, false>(registry, "metax.maca.tril");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_triangular)
