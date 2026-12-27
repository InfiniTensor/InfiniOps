#include <infini/ops/contracts/embedding.h>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "../../../common/cuda_style/embedding/domain.h"
#include "../../../common/cuda_style/embedding/submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Embedding;
constexpr auto device = Device::Type::kMetax;
using Backend = Runtime<device>;

class EmbeddingPlan final : public sdk::Implementation<Contract> {
public:
  EmbeddingPlan(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs)
      : submission_(args.input, args.weight, args.out, attrs.max_norm.has_value(), &context) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input, args.weight,
                    attrs.max_norm, attrs.norm_type, args.out, &context);
  }

private:
  cuda_style::EmbeddingSubmission<Backend> submission_;
};

struct metax_maca_embedding final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_embedding::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.metax.embedding.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        int current = -1;
        if (context.device.type() != device || Backend::GetDevice(&current) != Backend::kSuccess ||
            current != context.device.index())
          return Support::No("MetaX Embedding requires its owning device");
        return cuda_style::embedding_domain(
            args.input, args.weight, attrs.max_norm.has_value(), "MetaX Embedding");
      },
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<EmbeddingPlan>(context, args, attrs);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_embedding)
