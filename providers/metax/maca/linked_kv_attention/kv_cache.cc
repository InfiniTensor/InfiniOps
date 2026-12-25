#include "qualification.h"
#include "../linked_torch/tensor_view.h"
#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::FlashAttnWithKvcache;
namespace torch_view = infini::ops::metax::linked_torch;
constexpr auto device = Device::Type::kMetax;

class LinkedKvAttentionPlan final : public sdk::Implementation<Contract> {
public:
  LinkedKvAttentionPlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : scale_(static_cast<float>(attrs.softmax_scale.value_or(
            1.0 / std::sqrt(static_cast<double>(args.q.size(-1)))))) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    const c10::cuda::CUDAStreamGuard guard(torch_view::stream(context));
    auto q = torch_view::view(args.q);
    const auto k_cache = torch_view::view(args.k_cache), v_cache = torch_view::view(args.v_cache);
    auto out = torch_view::view(args.out);
    auto lse = torch_view::optional_view(args.softmax_lse);
    auto k = torch_view::optional_view<const at::Tensor>(args.k);
    auto v = torch_view::optional_view<const at::Tensor>(args.v);
    auto lengths = torch_view::optional_view<const at::Tensor>(args.cache_seqlens);
    auto cos = torch_view::optional_view<const at::Tensor>(args.rotary_cos);
    auto sin = torch_view::optional_view<const at::Tensor>(args.rotary_sin);
    auto batch_idx = torch_view::optional_view<const at::Tensor>(args.cache_batch_idx);
    auto leftpad = torch_view::optional_view<const at::Tensor>(args.cache_leftpad);
    auto pages = torch_view::optional_view(args.block_table);
    auto alibi = torch_view::optional_view(args.alibi_slopes);
    std::optional<at::Tensor> vendor_out, extension;
    const auto result = metax::linked_kv_attention::submit(q, k_cache, v_cache, k, v, lengths, cos, sin, batch_idx,
        leftpad, pages, alibi, vendor_out, scale_, attrs.causal,
        static_cast<int>(attrs.window_size[0]), static_cast<int>(attrs.window_size[1]),
        static_cast<float>(attrs.softcap), attrs.rotary_interleaved,
        static_cast<int>(attrs.num_splits), extension);
    metax::linked_kv_attention::finish(result,out,lse,
        "MetaX linked KV Attention returned too few outputs");
  }

private:
  float scale_;
};

struct metax_maca_linked_kv_attention final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_linked_kv_attention::publish(sdk::Registry &registry) {
  const auto id = std::string("metax.flash_attention.linked.kv_cache:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return metax::qualify_linked_kv_attention(args, attrs);
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<LinkedKvAttentionPlan>(args, attrs);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_linked_kv_attention)
