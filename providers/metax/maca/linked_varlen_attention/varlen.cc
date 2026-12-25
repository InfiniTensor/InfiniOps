#include "qualification.h"
#include "../linked_torch/tensor_view.h"
#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::FlashAttnVarlenFunc;
namespace torch_view = infini::ops::metax::linked_torch;
constexpr auto device = Device::Type::kMetax;

class LinkedVarlenAttentionPlan final : public sdk::Implementation<Contract> {
public:
  LinkedVarlenAttentionPlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : scale_(static_cast<float>(attrs.softmax_scale.value_or(
            1.0 / std::sqrt(static_cast<double>(args.q.size(-1)))))) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    const c10::cuda::CUDAStreamGuard guard(torch_view::stream(context));
    auto q = torch_view::view(args.q);
    const auto k = torch_view::view(args.k), v = torch_view::view(args.v);
    const auto lengths_q = torch_view::view(args.cu_seqlens_q);
    const auto lengths_k = torch_view::view(args.cu_seqlens_k);
    auto pages = torch_view::optional_view(args.block_table);
    auto alibi = torch_view::optional_view(args.alibi_slopes);
    std::optional<at::Tensor> vendor_out, seqused_k, extension;
    std::optional<const at::Tensor> leftpad_k;
    const auto result = metax::linked_varlen_attention::submit(q, k, v, vendor_out, lengths_q, lengths_k, seqused_k,
        leftpad_k, pages, alibi, static_cast<int>(attrs.max_seqlen_q),
        static_cast<int>(attrs.max_seqlen_k), 0.0f, scale_, false, attrs.causal,
        static_cast<int>(attrs.window_size[0]), static_cast<int>(attrs.window_size[1]), 0.0f,
        false, std::nullopt, extension);
    torch_view::write_outputs(result,1U,"MetaX linked varlen Attention returned no output",
        [&](const at::Tensor &value){torch_view::view(args.out).copy_(value);},
        [](const auto &){});
  }

private:
  float scale_;
};

struct metax_maca_linked_varlen_attention final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_linked_varlen_attention::publish(sdk::Registry &registry) {
  const auto id = std::string("metax.flash_attention.linked.varlen:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return metax::qualify_linked_varlen_attention(args, attrs);
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<LinkedVarlenAttentionPlan>(args, attrs);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_linked_varlen_attention)
