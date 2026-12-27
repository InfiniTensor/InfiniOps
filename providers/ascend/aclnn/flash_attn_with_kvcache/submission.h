#pragma once

#include "../common/launch.h"
#include "aclnnop/aclnn_incre_flash_attention_v4.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <optional>
#include <vector>

namespace infini::ops::ascend::aclnn {

// The fixed Ascend V4 path. Legacy calls keep their original descriptor,
// stream and validation policy. The typed plan checks CANN failures.
template <bool Checked>
class CachedAttentionSubmission {
  mutable EagerWorkspace eager_;
 public:
  CachedAttentionSubmission(const Tensor q, const Tensor out,
                            const std::optional<Tensor>& block_table)
      : paged_(block_table.has_value()), head_size_(q.size(3)) {
    auto q_view = paged_ ? BnsdView(q) : q;
    auto out_view = paged_ ? BnsdView(out) : out;
    query_cache_ = AclTensorCache(q_view);
    out_cache_ = AclTensorCache(out_view);
    if (paged_) block_table_cache_ = AclTensorCache(*block_table);
    seq_i32_host_.resize(q.size(0));
    seq_i64_host_.resize(q.size(0));
  }

  void abandon_descriptors() {
    query_cache_.release();
    out_cache_.release();
    block_table_cache_.release();
  }

  void Run(const Tensor q, const Tensor k_cache, const Tensor v_cache,
           const std::optional<Tensor> cache_seqlens,
           const std::optional<int64_t> scalar_cache_seqlens,
           const std::optional<Tensor> block_table,
           const std::optional<double> softmax_scale, Tensor out,
           aclrtStream stream) const {
    assert(block_table.has_value() == paged_ &&
           "Ascend `FlashAttnWithKvcache` cache mode changed between calls");
    InvocationDescriptors live;
    live.lengths = MakeSeqLengths(cache_seqlens, scalar_cache_seqlens, stream);
    assert((!paged_ || live.lengths) &&
                          "Ascend paged attention requires sequence lengths");

    auto max_cache_length = static_cast<int64_t>(
        paged_ ? block_table->size(1) * k_cache.size(1) : k_cache.size(1));
    assert(std::all_of(seq_i64_host_.begin(), seq_i64_host_.end(),
                       [&](int64_t length) {
                         return length >= 0 && length <= max_cache_length;
                       }) &&
           "Ascend `FlashAttnWithKvcache` received invalid sequence lengths");

    Submit(q, k_cache, v_cache, block_table, softmax_scale, out, stream, live);
  }

  void RunChecked(const Context &ctx, const Tensor &q, const Tensor &k_cache, const Tensor &v_cache,
                  const std::optional<Tensor> &cache_seqlens,
                  const std::optional<Tensor> &block_table,
                  std::vector<int32_t> &page_ids, int64_t logical_limit,
                  std::optional<double> softmax_scale, const Tensor &out,
                  aclrtStream stream) const {
    static_assert(Checked);
    InvocationDescriptors live;
    if (cache_seqlens || block_table) {
      const auto read = [stream](std::vector<int32_t> &host, const Tensor &device) {
        const auto bytes = host.size() * sizeof(int32_t);
        return aclrtMemcpyAsync(host.data(), bytes, device.data(), bytes,
                                ACL_MEMCPY_DEVICE_TO_HOST, stream);
      };
      const auto lengths_status = cache_seqlens ? read(seq_i32_host_, *cache_seqlens) : ACL_SUCCESS;
      const auto pages_status = block_table && lengths_status == ACL_SUCCESS
                                    ? read(page_ids, *block_table) : ACL_SUCCESS;
      // Drain an earlier read even when a later read failed to enqueue.
      const auto wait_status = aclrtSynchronizeStream(stream);
      check(lengths_status, "read cached attention lengths");
      check(pages_status, "read cached attention page table");
      check(wait_status, "wait for cached attention index data");

      const auto block_size = k_cache.size(1);
      const auto columns = block_table ? block_table->size(1) : 1;
      const auto capacity = static_cast<int64_t>(columns * block_size);
      const auto limit = logical_limit ? logical_limit : capacity;
      for (std::size_t row = 0; row < seq_i64_host_.size(); ++row) {
        const int64_t length = cache_seqlens ? seq_i32_host_[row] : capacity;
        if (length < 0 || length > limit)
          throw std::invalid_argument("Ascend cached attention length exceeds its declared bounds");
        seq_i64_host_[row] = length;
        if (block_table) {
          // The runtime only consumes page IDs contributing to the live length.
          const auto full = std::size_t(length) / block_size;
          const auto used = full + (std::size_t(length) % block_size != 0);
          for (std::size_t page = 0; page < used; ++page) {
            const auto id = page_ids[row * columns + page];
            if (id < 0 || std::size_t(id) >= k_cache.size(0))
              throw std::invalid_argument("Ascend cached attention page index is outside allocated KV storage");
          }
        }
      }
      live.lengths = aclCreateIntArray(seq_i64_host_.data(), seq_i64_host_.size());
      if (!live.lengths)
        throw std::runtime_error("Ascend cached attention could not describe its lengths");
    }
    Submit(q, k_cache, v_cache, block_table, softmax_scale, out, stream, live, &ctx);
  }

 private:
  struct InvocationDescriptors {
    aclTensor *key = nullptr, *value = nullptr;
    aclTensorList *keys = nullptr, *values = nullptr;
    aclIntArray *lengths = nullptr;

    ~InvocationDescriptors() {
      // A tensor list owns its entry once creation succeeds.
      if (keys) aclDestroyTensorList(keys);
      else if (key) aclDestroyTensor(key);
      if (values) aclDestroyTensorList(values);
      else if (value) aclDestroyTensor(value);
      if (lengths) aclDestroyIntArray(lengths);
    }
  };

  void Submit(const Tensor &q, const Tensor &k_cache, const Tensor &v_cache,
              const std::optional<Tensor> &block_table, std::optional<double> softmax_scale,
              const Tensor &out, aclrtStream stream, InvocationDescriptors &live, const Context *ctx = nullptr) const {
    auto query_view = paged_ ? BnsdView(q) : q;
    auto key_view = paged_ ? BnsdView(k_cache) : k_cache;
    auto value_view = paged_ ? BnsdView(v_cache) : v_cache;
    auto out_view = paged_ ? BnsdView(out) : out;
    auto t_query = query_cache_.get(const_cast<void*>(query_view.data()));
    live.key = BuildAclTensor(key_view);
    live.value = BuildAclTensor(value_view);
    auto t_out = out_cache_.get(out_view.data());
    aclTensor* t_block_table = nullptr;
    if (block_table.has_value()) {
      t_block_table =
          block_table_cache_.get(const_cast<void*>(block_table->data()));
    }

    if constexpr (Checked) {
      if (!t_query || !t_out || !live.key || !live.value || (block_table && !t_block_table))
        throw std::runtime_error("Ascend cached attention could not bind a tensor descriptor");
    }
    const aclTensor* key_tensors[] = {live.key};
    const aclTensor* value_tensors[] = {live.value};
    live.keys = aclCreateTensorList(key_tensors, 1);
    live.values = aclCreateTensorList(value_tensors, 1);
    if constexpr (Checked) {
      if (!live.keys || !live.values)
        throw std::runtime_error("Ascend cached attention could not create a KV tensor list");
    }
    assert(live.keys && live.values &&
           "Ascend `FlashAttnWithKvcache` failed to create tensor lists");

    auto scale = softmax_scale.value_or(
        1.0 / std::sqrt(static_cast<double>(head_size_)));
    auto num_heads = static_cast<int64_t>(q.size(2));
    auto num_kv_heads = static_cast<int64_t>(k_cache.size(2));
    auto block_size = paged_ ? static_cast<int64_t>(k_cache.size(1)) : 0;
    auto* layout = paged_ ? bnsd_layout_.data() : bsnd_layout_.data();

    aclOpExecutor* executor = nullptr;
    uint64_t workspace_size = 0;
    auto ret = aclnnIncreFlashAttentionV4GetWorkspaceSize(
        t_query, live.keys, live.values, nullptr, nullptr, live.lengths,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        t_block_table, nullptr, num_heads, scale, layout, num_kv_heads,
        block_size, 0, t_out, &workspace_size, &executor);
    vendor_status(ret, "Ascend `FlashAttnWithKvcache` workspace query failed");

    auto *arena = eager_.get(ctx, stream, workspace_size);
    if constexpr (Checked) {
      if (!executor || (workspace_size && !arena))
        throw std::runtime_error("Ascend cached attention workspace or executor unavailable");
    }
    ret =
        aclnnIncreFlashAttentionV4(arena, workspace_size, executor, stream);
    vendor_status(ret, "Ascend `FlashAttnWithKvcache` execution failed");
  }

  static void vendor_status([[maybe_unused]] int status,
                            [[maybe_unused]] const char *operation) {
    if constexpr (Checked)
      check(status, operation);
    else
      assert(status == ACL_SUCCESS && operation);
  }

  static Tensor BnsdView(const Tensor tensor) {
    auto shape = Tensor::Shape{tensor.shape()};
    auto strides = Tensor::Strides{tensor.strides()};
    std::swap(shape[1], shape[2]);
    std::swap(strides[1], strides[2]);
    return Tensor{const_cast<void*>(tensor.data()), shape, tensor.dtype(),
                  tensor.device(), strides};
  }

  aclIntArray* MakeSeqLengths(
      const std::optional<Tensor>& cache_seqlens,
      const std::optional<int64_t>& scalar_cache_seqlens,
      aclrtStream stream) const {
    if (scalar_cache_seqlens.has_value()) {
      std::fill(seq_i64_host_.begin(), seq_i64_host_.end(),
                *scalar_cache_seqlens);
    } else if (cache_seqlens.has_value()) {
      auto bytes = seq_i32_host_.size() * sizeof(seq_i32_host_[0]);
      auto ret =
          aclrtMemcpyAsync(seq_i32_host_.data(), bytes, cache_seqlens->data(),
                           bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream);
      vendor_status(ret, "Ascend `FlashAttnWithKvcache` failed to copy sequence lengths");
      ret = aclrtSynchronizeStream(stream);
      vendor_status(ret, "Ascend `FlashAttnWithKvcache` failed to synchronize lengths");
      std::transform(
          seq_i32_host_.begin(), seq_i32_host_.end(), seq_i64_host_.begin(),
          [](int32_t length) { return static_cast<int64_t>(length); });
    } else {
      return nullptr;
    }

    return aclCreateIntArray(seq_i64_host_.data(), seq_i64_host_.size());
  }

  bool paged_{false};
  std::size_t head_size_;
  mutable ascend::AclTensorCache query_cache_;
  mutable ascend::AclTensorCache out_cache_;
  mutable ascend::AclTensorCache block_table_cache_;
  mutable std::vector<int32_t> seq_i32_host_;
  mutable std::vector<int64_t> seq_i64_host_;
  mutable std::array<char, 5> bsnd_layout_{'B', 'S', 'N', 'D', '\0'};
  mutable std::array<char, 5> bnsd_layout_{'B', 'N', 'S', 'D', '\0'};
};

}  // namespace infini::ops::ascend::aclnn
