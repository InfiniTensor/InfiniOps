#include <infini/ops/contracts/attention_with_kv_cache.h>
#include "../common/runtime.h"
#include <cnnl_extra.h>
#include <cmath>
#include <limits>
#include <vector>

namespace {
using namespace infini::ops;
using Contract = contracts::FlashAttnWithKvcache;
namespace cnnl = infini::ops::cambricon::cnnl;
constexpr auto device = Device::Type::kCambricon;
void check(cnnlStatus_t status, const char *operation) {
  cnnl::check<true>(status == CNNL_STATUS_SUCCESS, operation);
}
cnnl::Descriptor descriptor(const Tensor &tensor) {
  std::vector<std::int64_t> shape(tensor.shape().begin(), tensor.shape().end());
  std::vector<std::int64_t> stride(tensor.strides().begin(), tensor.strides().end());
  return cnnl::create_descriptor<true>(tensor.dtype(), int(shape.size()), shape.data(), stride.data());
}
cnnl::Descriptor cache_descriptor(const Tensor &tensor) {
  const std::int64_t shape[] = {std::int64_t(tensor.size(0)), std::int64_t(tensor.size(2)),
                                std::int64_t(tensor.size(1)), std::int64_t(tensor.size(3))};
  // Singleton axes do not constrain the physical layout. Give CNNL a
  // canonical dense PHBD descriptor even for a single KV head.
  const std::int64_t stride[] = {shape[1] * shape[2] * shape[3], shape[2] * shape[3], shape[3], 1};
  return cnnl::create_descriptor<true>(tensor.dtype(), 4, shape, stride);
}
bool cache_layout(const Tensor &t) {
  const auto page = t.size(1), heads = t.size(2), width = t.size(3);
  if (!page || !heads || !width || page > INT32_MAX || heads > INT32_MAX || width > INT32_MAX ||
      heads > std::size_t(INT32_MAX) / width || page > std::size_t(INT32_MAX) / (heads * width))
    return false;
  return t.stride(3) == 1 && t.stride(1) == int64_t(width) &&
         (heads == 1 || t.stride(2) == int64_t(page * width)) &&
         (t.size(0) == 1 || t.stride(0) == int64_t(page * heads * width));
}
Support supports(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) {
  if (ctx.device.type() != device || !ctx.stream || !a.cache_seqlens || !a.block_table ||
      a.k || a.v || a.rotary_cos || a.rotary_sin || a.cache_batch_idx || a.cache_leftpad ||
      a.alibi_slopes || a.softmax_lse || attrs.softcap != 0 || attrs.num_splits != 0 ||
      attrs.window_size != std::vector<int64_t>{-1, -1} || a.q.size(1) != 1 ||
      attrs.logical_kv_upper_bound <= 0 || attrs.logical_kv_upper_bound > INT32_MAX ||
      (attrs.softmax_scale && !std::isfinite(float(*attrs.softmax_scale))))
    return Support::No("Cambricon cached attention requires read-only single-token paged inference");
  if ((a.q.dtype() != DataType::kFloat16 && a.q.dtype() != DataType::kBFloat16) ||
      a.q.size(3) != 128 || a.k_cache.size(1) != 16 || a.v_cache.size(1) != 16 ||
      !a.q.IsContiguous() || !a.out.IsContiguous() ||
      !a.cache_seqlens->IsContiguous() || !a.block_table->IsContiguous() ||
      !cache_layout(a.k_cache) || !cache_layout(a.v_cache))
    return Support::No("Cambricon cached attention requires FP16/BF16 head128 and PHBD physical cache");
  for (const auto *tensor : {&a.q, &a.k_cache, &a.v_cache, &a.out, &*a.cache_seqlens, &*a.block_table})
    for (std::size_t i = 0; i < tensor->ndim(); ++i)
      if (tensor->size(i) > INT32_MAX || tensor->stride(i) > INT32_MAX)
        return Support::No("Cambricon cached attention exceeds CNNL descriptor range");
  return Support::Yes();
}
class Attention final : public sdk::Implementation<Contract> {
public:
  Attention(const Contract::Args &a, const Contract::Attrs &attrs)
      : handle_(cnnl::create_handle<true>()), q_(descriptor(a.q)), k_(cache_descriptor(a.k_cache)),
        v_(cache_descriptor(a.v_cache)), out_(descriptor(a.out)), lengths_(descriptor(*a.cache_seqlens)),
        table_(descriptor(*a.block_table)), maxk_(int(attrs.logical_kv_upper_bound)),
        scale_(float(attrs.softmax_scale.value_or(1.0 / std::sqrt(double(a.q.size(3)))))) {
    check(cnnlGetSingleQueryCachedKVAttnWorkspaceSize_v4(handle_.get(), nullptr, out_.get(),
          q_.get(), k_.get(), v_.get(), table_.get(), maxk_, &bytes_),
          "cnnlGetSingleQueryCachedKVAttnWorkspaceSize_v4");
  }
  std::size_t workspace_size_in_bytes() const override { return bytes_; }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    check(cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(ctx.stream)), "cnnlSetQueue");
    check(cnnlSingleQueryCachedKVAttn_v9(handle_.get(), nullptr, q_.get(), a.q.data(),
      k_.get(), a.k_cache.data(), v_.get(), a.v_cache.data(),
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, lengths_.get(), a.cache_seqlens->data(), table_.get(), a.block_table->data(),
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
      CNNL_QUANTIZE_NONE, CNNL_QUANTIZE_NONE, CNNL_QUANTIZE_NONE, CNNL_QUANTIZE_NONE,
      1, maxk_, -1, -1, 128, 128, scale_, false, CNNL_DTYPE_FLOAT, CNNL_ATTN_MASK_CAUSAL,
      ctx.workspace, bytes_, out_.get(), const_cast<void *>(a.out.data()), nullptr, nullptr, nullptr, nullptr),
      "cnnlSingleQueryCachedKVAttn_v9");
  }
private:
  cnnl::Handle handle_;
  cnnl::Descriptor q_, k_, v_, out_, lengths_, table_;
  int maxk_;
  float scale_;
  std::size_t bytes_ = 0;
};
struct cambricon_cnnl_flash_attn_with_kvcache final {
  static void publish(sdk::Registry &registry);
};

void cambricon_cnnl_flash_attn_with_kvcache::publish(sdk::Registry &registry) {
  const auto id = std::string("cambricon.cnnl.flash_attn_with_kvcache:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
    [](const Context &, const Contract::Args &a, const Contract::Attrs &attrs) {
      return std::make_unique<Attention>(a, attrs);
    }, device});
  registry.set_default<Contract>(device, id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, cambricon_cnnl_flash_attn_with_kvcache)
