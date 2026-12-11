#include <infini/ops/contracts/flash_attn_varlen_func.h>
#include <infini/ops/contracts/attention_with_kv_cache.h>
#include <flash_attn/flash_attn.h>

#include <cmath>
#include <limits>
#include <memory>
#include <deque>
#include <vector>

namespace {
using namespace infini::ops;
using Contract = contracts::FlashAttnVarlenFunc;
constexpr auto device = Device::Type::kMetax;

Support supports(const Contract::Args &args, const Contract::Attrs &attrs) {
  constexpr auto max = std::numeric_limits<int>::max();
  if (args.block_table || args.alibi_slopes || args.softmax_lse ||
      attrs.max_seqlen_q <= 0 || attrs.max_seqlen_q > max ||
      attrs.max_seqlen_k <= 0 || attrs.max_seqlen_k > max ||
      attrs.window_size.size() != 2 || attrs.window_size[0] != -1 ||
      attrs.window_size[1] != -1 ||
      (attrs.softmax_scale && !std::isfinite(static_cast<float>(*attrs.softmax_scale))))
    return Support::No("MetaX native varlen attention unsupported attributes");
  if ((args.q.dtype() != DataType::kFloat16 && args.q.dtype() != DataType::kBFloat16) ||
      args.q.size(-1) > 256 || args.q.size(-1) % 8 ||
      !args.cu_seqlens_q.IsContiguous() || !args.cu_seqlens_k.IsContiguous())
    return Support::No("MetaX native varlen attention unsupported dtype or layout");
  for (const auto *tensor : {&args.q, &args.k, &args.v, &args.out,
                             &args.cu_seqlens_q, &args.cu_seqlens_k}) {
    for (int i = 0; i < tensor->ndim(); ++i)
      if (tensor->size(i) > max || tensor->stride(i) < 0 || tensor->stride(i) > max)
        return Support::No("MetaX attention descriptor exceeds int range");
    if (tensor->stride(-1) != 1)
      return Support::No("MetaX attention requires unit last stride");
  }
  if (args.q.size(0) && args.q.size(1) > std::numeric_limits<std::size_t>::max() / args.q.size(0) / sizeof(float))
    return Support::No("MetaX attention workspace size overflow");
  return Support::Yes();
}

class Descriptors {
  struct Releaser { void operator()(::Tensor *tensor) const { if (tensor) release_tensor(tensor); } };
  using Descriptor = std::unique_ptr<::Tensor, Releaser>;
  struct Batch { mcEvent_t event; std::vector<Descriptor> descriptors; };
  std::vector<Descriptor> current_;
  std::deque<Batch> pending_;

public:
  ~Descriptors() {
    for (auto &batch : pending_) {
      if (!batch.event) continue;
      if (mcEventSynchronize(batch.event) != mcSuccess) std::terminate();
      if (mcEventDestroy(batch.event) != mcSuccess) std::terminate();
    }
  }
  void collect() {
    while (!pending_.empty()) {
      auto status = mcEventQuery(pending_.front().event);
      if (status == mcErrorNotReady) break;
      if (status != mcSuccess) throw std::runtime_error("MetaX attention event query failed");
      if (mcEventDestroy(pending_.front().event) != mcSuccess) std::terminate();
      pending_.pop_front();
    }
  }
  void retain(Tensor_t result) {
    if (!result) throw std::runtime_error("MetaX attention descriptor creation failed");
    Descriptor owner(result);
    current_.push_back(std::move(owner));
  }
  void submitted(mcStream_t stream) {
    mcEvent_t event{};
    try { pending_.emplace_back(); }
    catch (...) {
      if (mcStreamSynchronize(stream) != mcSuccess) std::terminate();
      throw;
    }
    if (mcEventCreateWithFlags(&event, mcEventDisableTiming) != mcSuccess ||
        mcEventRecord(event, stream) != mcSuccess) {
      if (mcStreamSynchronize(stream) != mcSuccess) std::terminate();
      if (event) mcEventDestroy(event);
      current_.clear();
      pending_.pop_back();
      throw std::runtime_error("MetaX attention event record failed");
    }
    pending_.back().event = event;
    pending_.back().descriptors.swap(current_);
  }
  Tensor_t tensor(const infini::ops::Tensor &t) {
    auto type = t.dtype() == DataType::kFloat16 ? MCFLASHATTN_DATATYPE_FP16 :
                t.dtype() == DataType::kBFloat16 ? MCFLASHATTN_DATATYPE_BF16 : MCFLASHATTN_DATATYPE_INT32;
    Tensor_t result = nullptr;
    if (t.ndim() == 1)
      result = make_tensor1d(const_cast<void *>(t.data()), type, int(t.size(0)), int(t.stride(0)));
    else if (t.ndim() == 3)
      result = make_tensor3d(const_cast<void *>(t.data()), type, int(t.size(0)), int(t.size(1)), int(t.size(2)),
                             int(t.stride(0)), int(t.stride(1)), int(t.stride(2)));
    else if (t.ndim() == 2)
      result = make_tensor2d(const_cast<void *>(t.data()), type, int(t.size(0)), int(t.size(1)), int(t.stride(0)), int(t.stride(1)));
    else if (t.ndim() == 4)
      result = make_tensor4d(const_cast<void *>(t.data()), type, int(t.size(0)), int(t.size(1)), int(t.size(2)), int(t.size(3)),
                             int(t.stride(0)), int(t.stride(1)), int(t.stride(2)), int(t.stride(3)));
    retain(result);
    return result;
  }
};

class VarlenPlan final : public sdk::Kernel<Contract> {
  Descriptors descriptors_;
  std::size_t bytes_;
public:
  explicit VarlenPlan(const Contract::Args &args) : bytes_(args.q.size(0) * args.q.size(1) * sizeof(float)) {}
  std::size_t workspace_size_in_bytes() const override { return bytes_; }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) override {
    descriptors_.collect();
    const auto q = descriptors_.tensor(args.q), k = descriptors_.tensor(args.k), v = descriptors_.tensor(args.v), out = descriptors_.tensor(args.out);
    const auto cuq = descriptors_.tensor(args.cu_seqlens_q), cuk = descriptors_.tensor(args.cu_seqlens_k);
    const auto lse = make_contiguous_tensor3d(ctx.workspace, MCFLASHATTN_DATATYPE_FP32,
                                             int(args.q.size(1)), int(args.q.size(0)), 1);
    if (!lse) throw std::runtime_error("MetaX attention workspace descriptor creation failed");
    descriptors_.retain(lse);
    float scale = float(attrs.softmax_scale.value_or(1.0 / std::sqrt(double(args.q.size(-1)))));
    auto status = mha_varlen_fwd(args.cu_seqlens_q.size(0) - 1, args.q.size(0), args.q.size(1),
      args.k.size(0), args.k.size(1), args.q.size(2), q, k, v, out, cuq, cuk, nullptr, nullptr,
      lse, nullptr, nullptr, int(attrs.max_seqlen_q), int(attrs.max_seqlen_k), 0, scale,
      attrs.causal, -1, -1, static_cast<mcStream_t>(ctx.stream), nullptr);
    descriptors_.submitted(static_cast<mcStream_t>(ctx.stream));
    if (status != MCFLASHATTN_STATUS_SUCCESS)
      throw std::runtime_error("MetaX mha_varlen_fwd failed: " + std::to_string(int(status)));
  }
};

using KV = contracts::FlashAttnWithKvcache;
Support supports_kv(const KV::Args &args, const KV::Attrs &attrs) {
  if (!args.block_table || !args.cache_seqlens || args.k || args.v || args.rotary_cos ||
      args.rotary_sin || args.cache_batch_idx || args.cache_leftpad || args.alibi_slopes ||
      args.softmax_lse || args.q.size(1) != 1 || attrs.softcap != 0 ||
      (attrs.num_splits != 0 && attrs.num_splits != 1) || attrs.window_size.size() != 2 ||
      attrs.window_size[0] != -1 || attrs.window_size[1] != -1 ||
      (attrs.softmax_scale && !std::isfinite(static_cast<float>(*attrs.softmax_scale))))
    return Support::No("MetaX native KV attention supports single-token read-only paged attention");
  if ((args.q.dtype() != DataType::kFloat16 && args.q.dtype() != DataType::kBFloat16) ||
      args.q.size(-1) > 256 || args.q.size(-1) % 8 || !args.cache_seqlens->IsContiguous() ||
      !args.block_table->IsContiguous())
    return Support::No("MetaX native KV attention unsupported dtype or layout");
  constexpr auto max = std::numeric_limits<int>::max();
  for (const auto *tensor : {&args.q, &args.k_cache, &args.v_cache, &args.out,
                             &*args.cache_seqlens, &*args.block_table}) {
    for (int i = 0; i < tensor->ndim(); ++i)
      if (tensor->size(i) > max || tensor->stride(i) < 0 || tensor->stride(i) > max)
        return Support::No("MetaX attention descriptor exceeds int range");
    if (tensor->stride(-1) != 1) return Support::No("MetaX attention requires unit last stride");
  }
  if (args.q.size(0) && args.q.size(2) > std::numeric_limits<std::size_t>::max() / args.q.size(0) / sizeof(float))
    return Support::No("MetaX attention workspace size overflow");
  return Support::Yes();
}

class KVPlan final : public sdk::Kernel<KV> {
  Descriptors descriptors_;
  std::size_t bytes_;
public:
  explicit KVPlan(const KV::Args &args) : bytes_(args.q.size(0) * args.q.size(2) * sizeof(float)) {}
  std::size_t workspace_size_in_bytes() const override { return bytes_; }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const KV::Args &args, const KV::Attrs &attrs) override {
    descriptors_.collect();
    auto q = descriptors_.tensor(args.q), k = descriptors_.tensor(args.k_cache), v = descriptors_.tensor(args.v_cache);
    auto lengths = descriptors_.tensor(*args.cache_seqlens), pages = descriptors_.tensor(*args.block_table);
    auto out = descriptors_.tensor(args.out);
    auto lse = make_contiguous_tensor3d(ctx.workspace, MCFLASHATTN_DATATYPE_FP32,
                                        int(args.q.size(0)), int(args.q.size(2)), 1);
    descriptors_.retain(lse);
    float scale = float(attrs.softmax_scale.value_or(1.0 / std::sqrt(double(args.q.size(-1)))));
    auto stream = static_cast<mcStream_t>(ctx.stream);
    auto status = mha_fwd_kvcache(q, k, v, nullptr, nullptr, lengths, nullptr, nullptr, nullptr,
      pages, nullptr, lse, out, scale, attrs.causal, -1, -1, false, stream, 1);
    descriptors_.submitted(stream);
    if (status != MCFLASHATTN_STATUS_SUCCESS)
      throw std::runtime_error("MetaX mha_fwd_kvcache failed: " + std::to_string(int(status)));
  }
};

void register_attention(sdk::Registry &registry) {
  const auto id = std::string("metax.mcflash.varlen:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
      if (!ctx.stream) return Support::No("MetaX native varlen attention requires an explicit stream");
      return supports(args, attrs);
    },
    [](const Context &, const Contract::Args &args, const Contract::Attrs &) { return std::make_unique<VarlenPlan>(args); }, device});
  registry.set_default<Contract>(device, id);
  const auto kv_id = std::string("metax.mcflash.kv:") + KV::hash;
  registry.add<KV>({kv_id, KV::hash,
    [](const Context &ctx, const KV::Args &args, const KV::Attrs &attrs) {
      if (!ctx.stream) return Support::No("MetaX native KV attention requires an explicit stream");
      return supports_kv(args, attrs);
    },
    [](const Context &, const KV::Args &args, const KV::Attrs &) { return std::make_unique<KVPlan>(args); }, device});
  registry.set_default<KV>(device, kv_id);
}
}
INFINIOPS_REGISTER_PROVIDER_SET(metax_maca_mcflash_attention, register_attention)
