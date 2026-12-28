#include <infini/ops/contracts/embedding.h>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../../../common/cuda_style/embedding/domain.h"
#include "../../../common/cuda_style/embedding/submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Embedding;
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

class EmbeddingPlan final : public sdk::Implementation<Contract> {
public:
  EmbeddingPlan(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs)
      : submission_(args.input, args.weight, args.out, attrs.max_norm.has_value(), &context),
        capture_safe_(!attrs.max_norm.has_value()) {}

  bool capture_safe() const override { return capture_safe_; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input,
                    args.weight, attrs.max_norm, attrs.norm_type, args.out, &context);
  }

private:
  cuda_style::EmbeddingSubmission<Backend> submission_;
  bool capture_safe_;
};

struct nvidia_cuda_embedding final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_embedding::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_EMBEDDING_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.embedding.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.embedding";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        if (context.device.type() != device)
          return Support::No("NVIDIA Embedding requires an NVIDIA context");
        int current = -1;
        if (Backend::GetDevice(&current) != Backend::kSuccess || current < 0 ||
            context.device.index() != current)
          return Support::No("NVIDIA Embedding requires its owning device");
        return cuda_style::embedding_domain(args.input, args.weight, attrs.max_norm.has_value());
      },
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<EmbeddingPlan>(context, args, attrs);
      },
      device});
#ifdef INFINIOPS_NVIDIA_EMBEDDING_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_embedding)
