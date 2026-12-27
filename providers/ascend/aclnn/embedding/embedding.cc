#include <infini/ops/contracts/embedding.h>

#include "execution.h"

#include <memory>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::Embedding;
constexpr auto device = Device::Type::kAscend;

class EmbeddingPlan final : public sdk::Implementation<Contract> {
public:
  explicit EmbeddingPlan(const Contract::Args &args)
      : execution_(args.input, args.weight, args.out) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    if (!args.input.numel()) return;
    execution_.run(static_cast<aclrtStream>(context.stream), args.input,
                   args.weight, args.out, std::nullopt, 2.0, &context);
  }

private:
  ascend::aclnn::EmbeddingExecution<true> execution_;
};

struct ascend_aclnn_embedding final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_embedding::publish(sdk::Registry &registry) {
  const std::string id = std::string("pilot.ascend.embedding.0:") + Contract::hash;
  registry.add<Contract>(
      {id, Contract::hash,
       [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
         if (!context.stream || attrs.max_norm)
           return Support::No("Ascend Embedding qualifies gather on an explicit stream");
         if ((args.input.dtype() != DataType::kInt32 && args.input.dtype() != DataType::kInt64) ||
             !args.input.IsContiguous() || !args.weight.IsContiguous() ||
             !args.out.IsContiguous())
           return Support::No("Ascend Embedding requires contiguous storage and signed indices");
         return Support::Yes();
       },
       [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
         return std::make_unique<EmbeddingPlan>(args);
       }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_embedding)
