#include "../../../../../providers/ascend/aclnn/flash_attn_varlen_func/submission.h"
#include "base/flash_attn_varlen_func.h"
#include <infini/ops/compat/generated.h>

#include <stdexcept>

namespace {
using namespace infini::ops;
namespace bsh = infini::ops::ascend::bsh;
using bsh::provider_id;
constexpr auto device = Device::Type::kAscend;

class BshAttention final : public FlashAttnVarlenFunc {
public:
  using FlashAttnVarlenFunc::FlashAttnVarlenFunc;
  using FlashAttnVarlenFunc::operator();

  static bool supports(const Tensor &q, const Tensor &k, const Tensor &v,
                       const Tensor &cq, const Tensor &ck, int64_t max_q,
                       int64_t max_k, const Tensor &out) {
    return supports(q, k, v, cq, ck, {}, {}, max_q, max_k, 0.0, {}, false,
                    {-1, -1}, 0.0, false, false, out, {}, {});
  }

  static bool supports(const Tensor &q, const Tensor &k, const Tensor &v,
                       const Tensor &cq, const Tensor &ck,
                       const std::optional<Tensor> &alibi, const std::optional<Tensor> &pages,
                       int64_t max_q, int64_t max_k, double dropout, std::optional<double> scale,
                       bool causal, const std::vector<int64_t> &window, double softcap,
                       bool deterministic, bool return_probs, const Tensor &out,
                       const std::optional<Tensor> &lse, const std::optional<Tensor> &mask) {
    if (!FlashAttnVarlenFunc::supports(q, k, v, cq, ck, alibi, pages, max_q, max_k,
                                      dropout, scale, causal, window, softcap, deterministic,
                                      return_probs, out, lse, mask) ||
        alibi || lse || mask)
      return false;
    return bsh::supports(q, k, v, cq, ck, pages, max_q, max_k, scale, causal, window, out);
  }

  void operator()(Tensor q, Tensor k, Tensor v, Tensor cq, Tensor ck,
                  std::optional<Tensor> alibi, std::optional<Tensor> pages,
                  int64_t max_q, int64_t max_k, double dropout, std::optional<double> scale,
                  bool causal, std::vector<int64_t> window, double softcap, bool deterministic,
                  bool return_probs, Tensor out, std::optional<Tensor> lse,
                  std::optional<Tensor> mask) const override {
    if (!supports(q, k, v, cq, ck, alibi, pages, max_q, max_k, dropout, scale, causal,
                  window, softcap, deterministic, return_probs, out, lse, mask))
      throw std::invalid_argument("CANN 8.2 BSH attention replay requires supported metadata");
    bsh::submit(stream_, q, k, v, cq, ck, pages, max_q, max_k, scale, causal, window, out);
  }
};

void register_varlen_attention(sdk::Registry &registry) {
#ifdef INFINIOPS_ASCEND_CANN82_LEGACY_PAGED_ONLY
  using Legacy = compat::FlashAttnVarlenFuncOverload1;
  compat::add_overload<FlashAttnVarlenFunc, BshAttention, Legacy, true>(
      registry, "FlashAttnVarlenFunc", provider_id, device, 0,
      [](const Context &, const Legacy::Args &args, const Legacy::Attrs &attrs) {
        // The legacy dense overload is used as a probe for LM static Prefill.
        const auto &block_table = std::get<6>(args);
        if (!block_table)
          return Support::No("BSH legacy paging requires a block table");
        return std::apply(
            [&](const auto &...values) {
              return compat::supports_config<BshAttention>(0, attrs.get(), values...);
            },
            args);
      });
#else
  compat::add_overload<FlashAttnVarlenFunc, BshAttention, compat::FlashAttnVarlenFuncOverload0>(
      registry, "FlashAttnVarlenFunc", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_overload<FlashAttnVarlenFunc, BshAttention, compat::FlashAttnVarlenFuncOverload1>(
      registry, "FlashAttnVarlenFunc", provider_id, device, 0, compat::legacy_interface_only);
#endif
}
} // namespace

struct pilot_ascend_cann82_flash_attn_varlen_bsh final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_varlen_attention(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_ascend_cann82_flash_attn_varlen_bsh)
