#include <infini/ops/contracts/attention_with_kv_cache.h>

#include "submission.h"

#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::FlashAttnWithKvcache;
using ascend::aclnn::CachedAttentionSubmission;
using ascend::aclnn::check;
constexpr auto device = Device::Type::kAscend;

aclrtContext owning_context(const Context &ctx) {
  aclrtContext owner = nullptr;
  std::int32_t ordinal = -1;
  check(aclrtGetCurrentContext(&owner), "read cached attention CANN context");
  check(aclrtGetDevice(&ordinal), "read cached attention device");
  if (!owner || ordinal < 0 || static_cast<std::size_t>(ordinal) != ctx.device.index())
    throw std::invalid_argument("Ascend cached attention requires the owning CANN context on the prepared device");
  return owner;
}

class CachedAttentionPlan final : public sdk::Implementation<Contract> {
public:
  CachedAttentionPlan(const Context &ctx, const Contract::Args &args)
      : owner_(owning_context(ctx)), stream_(static_cast<aclrtStream>(ctx.stream)),
        page_ids_(args.block_table ? args.block_table->numel() : 0),
        submission_(std::in_place, args.q, args.out, args.block_table) {}

  ~CachedAttentionPlan() override {
    aclrtContext caller = nullptr;
    const bool in_owner = aclrtGetCurrentContext(&caller) == ACL_SUCCESS && caller &&
                          (caller == owner_ || aclrtSetCurrentContext(owner_) == ACL_SUCCESS);
    if (!in_owner)
      submission_->abandon_descriptors();
    submission_.reset();
    if (in_owner && caller != owner_)
      aclrtSetCurrentContext(caller);
  }

  void execute(const Context &ctx, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    aclrtContext current = nullptr;
    if (ctx.stream != stream_ || aclrtGetCurrentContext(&current) != ACL_SUCCESS ||
        current != owner_)
      throw std::invalid_argument("Ascend cached attention requires its original stream and CANN context");
    submission_->RunChecked(ctx, args.q, args.k_cache, args.v_cache, args.cache_seqlens,
                            args.block_table, page_ids_, attrs.logical_kv_upper_bound,
                            attrs.softmax_scale, args.out, stream_);
  }

private:
  aclrtContext owner_;
  aclrtStream stream_;
  std::vector<int32_t> page_ids_;
  std::optional<CachedAttentionSubmission<true>> submission_;
};

Support supports(const Context &ctx, const Contract::Args &args,
                 const Contract::Attrs &attrs) {
  const auto dtype = args.q.dtype();
  const bool bf16_paged = dtype == DataType::kBFloat16 && args.block_table && args.q.size(3) == 128;
  if (!ctx.stream || (dtype != DataType::kFloat16 && !bf16_paged) || args.q.size(1) != 1 ||
      args.q.size(3) > 256 || !args.q.IsContiguous() || !args.k_cache.IsContiguous() ||
      !args.v_cache.IsContiguous() || !args.out.IsContiguous() ||
      args.k || args.v || args.rotary_cos ||
      args.rotary_sin || args.cache_batch_idx || args.cache_leftpad || args.alibi_slopes ||
      args.softmax_lse || attrs.causal || attrs.window_size[0] != -1 ||
      attrs.window_size[1] != -1 || attrs.softcap != 0 || attrs.num_splits != 0)
    return Support::No("Ascend cached attention requires contiguous single-token read-only attention "
                       "with FP16 or paged head-128 BF16 on an explicit stream");
  if (args.cache_seqlens && !args.cache_seqlens->IsContiguous())
    return Support::No("Ascend cached attention requires contiguous int32 lengths");
  const auto extent = args.k_cache.size(1);
  if (args.block_table &&
      (!args.block_table->IsContiguous() || (extent != 256 && extent != 512)))
    return Support::No("Ascend cached attention requires contiguous page IDs and a 256- or 512-token page");
  const auto columns = args.block_table ? args.block_table->size(1) : 1;
  if (extent > std::uint64_t(std::numeric_limits<int64_t>::max()) / columns)
    return Support::No("Ascend cached attention capacity exceeds the ACLNN length range");
  return Support::Yes();
}

struct ascend_aclnn_flash_attn_with_kvcache final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_flash_attn_with_kvcache::publish(sdk::Registry &registry) {
  const std::string id = std::string("pilot.ascend.flash_attn_with_kvcache.0:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<CachedAttentionPlan>(ctx, args);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_flash_attn_with_kvcache)
