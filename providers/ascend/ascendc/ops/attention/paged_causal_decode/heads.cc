#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_decode_heads(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR y, GM_ADDR pages, GM_ADDR lengths,
    int64_t group, int64_t kvheads, int64_t page, float scale) {
  using namespace infini_vector;
  const int64_t h = AscendC::GetBlockIdx();
  const int64_t length = get<int32_t>(lengths, 0);
  if (!length) {
    for (int d = 0; d < 128; ++d) put<uint16_t>(y, h * 128 + d, 0);
    return;
  }
  Math math;
  float query[128], acc[128];
  for (int d = 0; d < 128; ++d) {
    query[d] = widen(get<uint16_t>(q, h * 128 + d));
    acc[d] = 0.f;
  }
  float peak = -3.40282346e38f, denom = 0.f;
  // One page lookup per live page. Never consume padding in the last page.
  for (int64_t first = 0; first < length; first += page) {
    const int64_t physical = get<int32_t>(pages, first / page);
    const int64_t live = length - first < page ? length - first : page;
    for (int64_t i = 0; i < live; ++i) {
      const int64_t src = ((physical * page + i) * kvheads + h / group) * 128;
      float score = 0.f;
      for (int d = 0; d < 128; ++d)
        score += query[d] * widen(get<uint16_t>(k, src + d));
      score *= scale;
      const float next = peak > score ? peak : score;
      const float alpha = first + i == 0 ? 0.f : math.exp(peak - next);
      const float beta = math.exp(score - next);
      denom = denom * alpha + beta;
      for (int d = 0; d < 128; ++d)
        acc[d] = acc[d] * alpha + beta * widen(get<uint16_t>(v, src + d));
      peak = next;
    }
  }
  for (int d = 0; d < 128; ++d)
    put<uint16_t>(y, h * 128 + d, narrow(acc[d] / denom));
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/paged_causal_decode.h>
#include "aclrtlaunch_infini_decode_heads.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Heads final : sdk::Implementation<contracts::PagedCausalDecode> {
  static Support supports(const Context &c, const Args &a, const Attrs &) {
    // Scalar stores by different cores must not share an output cache line.
    if (!active(c) || a.q.dtype() != DataType::kBFloat16 || a.q.size(0) != 1 ||
        a.q.size(-2) > 40 || a.q.size(-1) != 128 || a.out.size(-1) != 128 ||
        (reinterpret_cast<uintptr_t>(a.out.data()) % 256) ||
        !all_dense({&a.q, &a.k_cache, &a.v_cache, &a.out, &a.block_table, &a.cache_seqlens}))
      return Support::No("AscendC decode heads requires dense single-request BF16 rows and aligned output");
    namespace rt = infini::rt::runtime;
    if (infini::rt::runtime_device_type() != c.device.type())
      return Support::No("AscendC decode requires an active Ascend runtime");
    const auto owner = rt::CurrentGraphContext(static_cast<rt::Stream>(c.stream));
    if (!owner.valid() || owner.device != c.device)
      return Support::No("AscendC decode requires an InfiniRT stream on the active device");
    return Support::Yes();
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    const auto heads = a.q.size(-2), kv = a.k_cache.size(2);
    check(aclrtlaunch_infini_decode_heads(heads, static_cast<aclrtStream>(c.stream),
          ptr(a.q), ptr(a.k_cache), ptr(a.v_cache), ptr(a.out), ptr(a.block_table),
          ptr(a.cache_seqlens), heads / kv, kv, a.k_cache.size(1),
          float(v.softmax_scale.value_or(1. / std::sqrt(128.)))));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(VARIANT, Heads)
