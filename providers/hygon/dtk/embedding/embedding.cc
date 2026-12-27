#include <infini/ops/contracts/embedding.h>

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "../../../common/cuda_style/embedding/domain.h"
#include "../../../common/cuda_style/embedding/submission.h"
#include "../common/device_qualification.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Embedding;
constexpr auto device = Device::Type::kHygon;
using Backend = Runtime<device>;

class EmbeddingPlan final : public sdk::Implementation<Contract> {
public:
  EmbeddingPlan(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs)
      : submission_(args.input, args.weight, args.out, attrs.max_norm.has_value(), &context) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input,
                    args.weight, attrs.max_norm, attrs.norm_type, args.out, &context);
  }

private:
  // DTK compiles this kernel with max_flat_workgroup_size = 256 on gfx936.
  cuda_style::EmbeddingSubmission<Backend, 256> submission_;
};

struct hygon_dtk_embedding final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_embedding::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.hygon.embedding.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        const auto support = cuda_style::embedding_domain(
            args.input, args.weight, attrs.max_norm.has_value(), "Hygon Embedding");
        return support ? hygon::qualify_current_device<Backend>(context, "Embedding") : support;
      },
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<EmbeddingPlan>(context, args, attrs);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_embedding)
