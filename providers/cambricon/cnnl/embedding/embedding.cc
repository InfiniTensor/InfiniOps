#include <infini/ops/contracts/embedding.h>

#include "submission.h"

#include <cmath>
#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::Embedding;
namespace embedding = cambricon::embedding;
constexpr auto device = Device::Type::kCambricon;

class EmbeddingKernel final : public sdk::Implementation<Contract> {
public:
  EmbeddingKernel(const Contract::Args &args, const Contract::Attrs &attrs)
      : input_shape_(args.input.shape()), weight_shape_(args.weight.shape()),
        output_shape_(args.out.shape()), input_strides_(args.input.strides()),
        weight_strides_(args.weight.strides()), output_strides_(args.out.strides()),
        submission_(args.input, args.weight, args.out, layout(), args.input.numel(),
                    attrs.max_norm.has_value()) {}

  std::size_t workspace_size_in_bytes() const override {
    return submission_.workspace_size_in_bytes();
  }

  void execute(const Context &ctx, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    submission_.run(ctx.stream, ctx.workspace, ctx.workspace_size_in_bytes, layout(),
                    args.input, args.weight, attrs.max_norm, attrs.norm_type,
                    const_cast<void *>(args.out.data()));
  }

private:
  embedding::Layout layout() const {
    return {input_shape_, weight_shape_, output_shape_,
            input_strides_, weight_strides_, output_strides_};
  }

  Tensor::Shape input_shape_, weight_shape_, output_shape_;
  Tensor::Strides input_strides_, weight_strides_, output_strides_;
  embedding::Submission<true> submission_;
};

struct cambricon_cnnl_embedding final {
  static void publish(sdk::Registry &registry);
};

void cambricon_cnnl_embedding::publish(sdk::Registry &registry) {
  const std::string id = std::string("pilot.cambricon.embedding.0:") + Contract::hash;
  registry.add<Contract>(
      {id, Contract::hash,
       [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
         if (args.input.dtype() != DataType::kInt32 && args.input.dtype() != DataType::kInt64)
           return Support::No("Cambricon Embedding requires signed indices");
         constexpr auto largest = std::numeric_limits<float>::max();
         if (attrs.max_norm && (*attrs.max_norm > largest ||
                               (std::isfinite(attrs.norm_type) && std::abs(attrs.norm_type) > largest)))
           return Support::No("Cambricon Embedding renormalization parameters exceed FP32 range");
         return Support::Yes();
       },
       [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
         return std::make_unique<EmbeddingKernel>(args, attrs);
       }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_cnnl_embedding)
