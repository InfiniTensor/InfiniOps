#pragma once

#include "../common/launch.h"
#include "aclnnop/aclnn_copy.h"
#include "aclnnop/aclnn_index_select.h"
#include "aclnnop/aclnn_rotary_position_embedding.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <optional>
#include <vector>

namespace infini::ops::ascend::aclnn {

// CANN 8.2 expects BSND even for the flattened token views. The synthetic
// batch dimension has extent one, preserving the view's token and head strides.
struct RotaryGeometry {
  int64_t tokens, head_size, rotary_size;
  std::size_t query_heads, key_heads;
  int64_t query_token_stride, key_token_stride, query_head_stride, key_head_stride;
  bool neox;
};

template <bool Checked>
class RotarySubmission {
 public:
  RotarySubmission(const Tensor positions, Tensor query, std::optional<Tensor> key,
                   const Tensor cos_sin_cache, RotaryGeometry geometry)
      : num_tokens_(geometry.tokens), head_size_(geometry.head_size),
        rot_dim_(geometry.rotary_size), num_heads_(geometry.query_heads),
        num_kv_heads_(geometry.key_heads), query_token_stride_(geometry.query_token_stride),
        key_token_stride_(geometry.key_token_stride), query_head_stride_(geometry.query_head_stride),
        key_head_stride_(geometry.key_head_stride), is_neox_(geometry.neox),
        query_type_(query.dtype()), max_seq_len_(static_cast<int64_t>(cos_sin_cache.size(0))),
        element_size_(cos_sin_cache.element_size()), has_key_(key.has_value()),
        rotary_mode_(geometry.neox ? 0 : 1),
        live_positions_(Checked ? std::size_t(geometry.tokens) : 0) {
    if constexpr (Checked) {
      try {
        Prepare(positions, query, key, cos_sin_cache);
      } catch (...) {
        Release(true);
        throw;
      }
    } else {
      Prepare(positions, query, key, cos_sin_cache);
    }
  }

 private:
  void Prepare(const Tensor positions, Tensor query, std::optional<Tensor> key,
               const Tensor cos_sin_cache) {
    const auto num_tokens = static_cast<int64_t>(num_tokens_);
    const auto head_dim = head_size_;
    const auto acl_dtype = ascend::ToAclDtype(query.dtype());
    const auto table_bytes =
        static_cast<size_t>(max_seq_len_ * head_dim) * element_size_;
    auto ret =
        aclrtMalloc(&cos_table_data_, table_bytes, ACL_MEM_MALLOC_NORMAL_ONLY);
    Status(ret, "Ascend RotaryEmbedding cosine table allocation");
    ret =
        aclrtMalloc(&sin_table_data_, table_bytes, ACL_MEM_MALLOC_NORMAL_ONLY);
    Status(ret, "Ascend RotaryEmbedding sine table allocation");

    if constexpr (!Checked) {
      UploadCosSinCache(cos_sin_cache);
      cos_sin_cache_data_ = cos_sin_cache.data();
    }

    const auto gathered_bytes =
        static_cast<size_t>(num_tokens * head_dim) * element_size_;
    ret = aclrtMalloc(&cos_data_, gathered_bytes, ACL_MEM_MALLOC_NORMAL_ONLY);
    Status(ret, "Ascend RotaryEmbedding gathered cosine allocation");
    ret = aclrtMalloc(&sin_data_, gathered_bytes, ACL_MEM_MALLOC_NORMAL_ONLY);
    Status(ret, "Ascend RotaryEmbedding gathered sine allocation");

    cos_table_cache_ = ascend::AclTensorCache({max_seq_len_, head_dim},
                                              acl_dtype, cos_table_data_);
    sin_table_cache_ = ascend::AclTensorCache({max_seq_len_, head_dim},
                                              acl_dtype, sin_table_data_);
    positions_cache_ = ascend::AclTensorCache(
        {num_tokens}, ACL_INT64, const_cast<void*>(positions.data()));
    cos_out_cache_ =
        ascend::AclTensorCache({num_tokens, head_dim}, acl_dtype, cos_data_);
    sin_out_cache_ =
        ascend::AclTensorCache({num_tokens, head_dim}, acl_dtype, sin_data_);
    cos_rotary_cache_ =
        ascend::AclTensorCache({1, num_tokens, 1, head_dim}, acl_dtype, cos_data_);
    sin_rotary_cache_ =
        ascend::AclTensorCache({1, num_tokens, 1, head_dim}, acl_dtype, sin_data_);
    query_cache_ = ascend::AclTensorCache(
        Tensor{query.data(),
               {1, std::size_t(num_tokens), num_heads_, std::size_t(head_dim)},
               query.dtype(),
               query.device(),
               {num_tokens * query_token_stride_, query_token_stride_, query_head_stride_, 1}});

    query_bytes_ = static_cast<size_t>(query.numel()) * element_size_;
    ret =
        aclrtMalloc(&query_out_data_, query_bytes_, ACL_MEM_MALLOC_NORMAL_ONLY);
    Status(ret, "Ascend RotaryEmbedding query output allocation");
    query_out_cache_ = ascend::AclTensorCache(
        {1, num_tokens, static_cast<int64_t>(num_heads_), head_dim}, acl_dtype,
        query_out_data_);

    if (key.has_value()) {
      key_cache_ = ascend::AclTensorCache(
          Tensor{key->data(),
                 {1, std::size_t(num_tokens), num_kv_heads_, std::size_t(head_dim)},
                 key->dtype(),
                 key->device(),
                 {num_tokens * key_token_stride_, key_token_stride_, key_head_stride_, 1}});
      key_bytes_ = static_cast<size_t>(key->numel()) * element_size_;
      ret = aclrtMalloc(&key_out_data_, key_bytes_, ACL_MEM_MALLOC_NORMAL_ONLY);
      Status(ret, "Ascend RotaryEmbedding key output allocation");
      key_out_cache_ = ascend::AclTensorCache(
          {1, num_tokens, static_cast<int64_t>(num_kv_heads_), head_dim},
          acl_dtype, key_out_data_);
    }
  }

 public:
  ~RotarySubmission() {
    if constexpr (!Checked)
      Release(IsAclRuntimeAlive());
  }

  void Release(bool runtime_alive) {
    bool destroy_descriptors = Checked && runtime_alive;
    if constexpr (Checked) {
      if (runtime_alive) {
        for (auto *executor : {cos_index_executor_, sin_index_executor_,
                              query_rotary_executor_, key_rotary_executor_}) {
          if (executor && aclDestroyAclOpExecutor(executor) != ACL_SUCCESS)
            destroy_descriptors = false;
        }
      }
    }
    for (auto *cache : {&cos_table_cache_, &sin_table_cache_, &positions_cache_,
                        &cos_out_cache_, &sin_out_cache_, &cos_rotary_cache_,
                        &sin_rotary_cache_, &query_cache_, &key_cache_,
                        &query_out_cache_, &key_out_cache_}) {
      if (destroy_descriptors)
        cache->destroy();
      else
        cache->release();
    }
    if (runtime_alive) {
      if (cos_table_data_) aclrtFree(cos_table_data_);
      if (sin_table_data_) aclrtFree(sin_table_data_);
      if (cos_data_) aclrtFree(cos_data_);
      if (sin_data_) aclrtFree(sin_data_);
      if (query_out_data_) aclrtFree(query_out_data_);
      if (key_out_data_) aclrtFree(key_out_data_);
    }
  }

  void Run(const Tensor positions, Tensor query, std::optional<Tensor> key,
           const Tensor cos_sin_cache, aclrtStream stream) const {
    assert(key.has_value() == has_key_ &&
           "Ascend `RotaryEmbedding` key presence changed after planning");

    if constexpr (Checked) {
      check(aclrtSynchronizeStream(stream), "wait for RoPE input producers");
      const auto bytes = live_positions_.size() * sizeof(int64_t);
      check(aclrtMemcpy(live_positions_.data(), bytes, positions.data(), bytes,
                        ACL_MEMCPY_DEVICE_TO_HOST), "read RoPE positions");
      if (std::any_of(live_positions_.begin(), live_positions_.end(),
                      [&](int64_t row) { return row < 0 || row >= max_seq_len_; }))
        throw std::invalid_argument("Ascend rotary position is outside the packed cache");
      UploadCosSinCache(cos_sin_cache);
      PrepareOwnedExecutors();
    } else if (cos_sin_cache.data() != cos_sin_cache_data_) {
      UploadCosSinCache(cos_sin_cache);
      cos_sin_cache_data_ = cos_sin_cache.data();
    }

    auto t_cos_table = cos_table_cache_.get(cos_table_data_);
    auto t_sin_table = sin_table_cache_.get(sin_table_data_);
    auto t_positions =
        positions_cache_.get(const_cast<void*>(positions.data()));
    auto t_cos_out = cos_out_cache_.get(cos_data_);
    auto t_sin_out = sin_out_cache_.get(sin_data_);

    if constexpr (Checked) {
      BindIndex(cos_index_executor_, t_cos_table, cos_table_data_, t_positions,
                positions.data(), t_cos_out, cos_data_);
    } else if (!cos_index_executor_) {
      aclnnIndexSelectGetWorkspaceSize(t_cos_table, 0, t_positions, t_cos_out,
                                       &cos_index_ws_size_,
                                       &cos_index_executor_);
      aclSetAclOpExecutorRepeatable(cos_index_executor_);
    } else {
      aclSetInputTensorAddr(cos_index_executor_, 1, t_positions,
                            const_cast<void*>(positions.data()));
    }

    if constexpr (Checked) {
      BindIndex(sin_index_executor_, t_sin_table, sin_table_data_, t_positions,
                positions.data(), t_sin_out, sin_data_);
    } else if (!sin_index_executor_) {
      aclnnIndexSelectGetWorkspaceSize(t_sin_table, 0, t_positions, t_sin_out,
                                       &sin_index_ws_size_,
                                       &sin_index_executor_);
      aclSetAclOpExecutorRepeatable(sin_index_executor_);
    } else {
      aclSetInputTensorAddr(sin_index_executor_, 1, t_positions,
                            const_cast<void*>(positions.data()));
    }

    auto index_ws_size = std::max(cos_index_ws_size_, sin_index_ws_size_);
    auto& index_arena =
        ascend::GetWorkspacePool().Ensure(stream, index_ws_size);
    auto cos_status = aclnnIndexSelect(index_arena.buf, cos_index_ws_size_, cos_index_executor_, stream);
    auto sin_status = aclnnIndexSelect(index_arena.buf, sin_index_ws_size_, sin_index_executor_, stream);
    if constexpr (Checked) {
      check(cos_status, "submit RoPE cosine gather");
      check(sin_status, "submit RoPE sine gather");
    }

    auto t_cos = cos_rotary_cache_.get(cos_data_);
    auto t_sin = sin_rotary_cache_.get(sin_data_);
    auto t_query = query_cache_.get(query.data());
    RunOne(t_query, t_cos, t_sin, query.data(), query_out_cache_,
           query_out_data_, query_rotary_executor_, query_rotary_ws_size_,
           stream);

    if (key.has_value()) {
      auto t_key = key_cache_.get(key->data());
      RunOne(t_key, t_cos, t_sin, key->data(), key_out_cache_, key_out_data_,
             key_rotary_executor_, key_rotary_ws_size_, stream);
    }
  }

 private:
  void PrepareOwnedExecutors() const {
    // Live addresses enter CANN's executor cache. Query on unbound metadata to
    // avoid sharing an executor with the frozen legacy index or rotary path.
    const auto prepare = [](auto query, uint64_t &bytes, aclOpExecutor *&executor) {
      if (executor)
        return;
      aclOpExecutor *created = nullptr;
      check(query(&bytes, &created), "prepare independent RoPE executor");
      if (!created)
        throw std::runtime_error("CANN returned no RoPE executor");
      check(aclSetAclOpExecutorRepeatable(created), "enable independent RoPE executor reuse");
      executor = created;
    };
    const auto index = [&](AclTensorCache &table, AclTensorCache &out,
                           uint64_t &bytes, aclOpExecutor *&executor) {
      prepare([&](auto *size, auto **result) {
        return aclnnIndexSelectGetWorkspaceSize(table.get(nullptr), 0,
            positions_cache_.get(nullptr), out.get(nullptr), size, result);
      }, bytes, executor);
    };
    const auto rotary = [&](AclTensorCache &input, AclTensorCache &out,
                            uint64_t &bytes, aclOpExecutor *&executor) {
      prepare([&](auto *size, auto **result) {
        return aclnnRotaryPositionEmbeddingGetWorkspaceSize(input.get(nullptr),
            cos_rotary_cache_.get(nullptr), sin_rotary_cache_.get(nullptr),
            rotary_mode_, out.get(nullptr), size, result);
      }, bytes, executor);
    };
    index(cos_table_cache_, cos_out_cache_, cos_index_ws_size_, cos_index_executor_);
    index(sin_table_cache_, sin_out_cache_, sin_index_ws_size_, sin_index_executor_);
    rotary(query_cache_, query_out_cache_, query_rotary_ws_size_, query_rotary_executor_);
    if (has_key_)
      rotary(key_cache_, key_out_cache_, key_rotary_ws_size_, key_rotary_executor_);
  }

  static void BindIndex(aclOpExecutor *executor, aclTensor *table, void *table_data,
                        aclTensor *indices, const void *index_data,
                        aclTensor *out, void *out_data) {
    check(aclSetInputTensorAddr(executor, 0, table, table_data), "bind RoPE table");
    check(aclSetInputTensorAddr(executor, 1, indices, const_cast<void *>(index_data)), "bind RoPE positions");
    check(aclSetOutputTensorAddr(executor, 0, out, out_data), "bind gathered RoPE output");
  }

  static void Status([[maybe_unused]] int status, [[maybe_unused]] const char *operation) {
    if constexpr (Checked)
      check(status, operation);
    else
      assert(status == ACL_SUCCESS && operation);
  }

  void RunOne(aclTensor* input, aclTensor* cos, aclTensor* sin,
              void* input_data, ascend::AclTensorCache& output_cache,
              void* output_data, aclOpExecutor*& executor,
              uint64_t& workspace_size, aclrtStream stream) const {
    auto output = output_cache.get(output_data);
    if constexpr (!Checked) {
      if (!executor) {
        auto ret = aclnnRotaryPositionEmbeddingGetWorkspaceSize(
            input, cos, sin, rotary_mode_, output, &workspace_size, &executor);
        Status(ret, "prepare Ascend RotaryPositionEmbedding");
        aclSetAclOpExecutorRepeatable(executor);
      } else {
        aclSetInputTensorAddr(executor, 0, input, input_data);
        aclSetInputTensorAddr(executor, 1, cos, cos_data_);
        aclSetInputTensorAddr(executor, 2, sin, sin_data_);
        aclSetOutputTensorAddr(executor, 0, output, output_data);
      }
    } else {
      check(aclSetInputTensorAddr(executor, 0, input, input_data), "bind RoPE query or key");
      check(aclSetInputTensorAddr(executor, 1, cos, cos_data_), "bind RoPE cosine");
      check(aclSetInputTensorAddr(executor, 2, sin, sin_data_), "bind RoPE sine");
      check(aclSetOutputTensorAddr(executor, 0, output, output_data), "bind rotary output");
    }

    auto& rotary_arena =
        ascend::GetWorkspacePool().Ensure(stream, workspace_size);
    auto ret = aclnnRotaryPositionEmbedding(rotary_arena.buf, workspace_size,
                                            executor, stream);
    Status(ret, "submit Ascend RotaryPositionEmbedding");

    // Q/K can be narrow views into a fused QKV projection. Preserve their
    // real token strides when copying the contiguous ACLNN output back.
    aclOpExecutor* copy_executor = nullptr;
    uint64_t copy_workspace_size = 0;
    ret = aclnnInplaceCopyGetWorkspaceSize(input, output, &copy_workspace_size,
                                           &copy_executor);
    Status(ret, "prepare Ascend RotaryEmbedding output copy");
    auto& copy_arena =
        ascend::GetWorkspacePool().Ensure(stream, copy_workspace_size);
    ret = aclnnInplaceCopy(copy_arena.buf, copy_workspace_size, copy_executor,
                           stream);
    Status(ret, "submit Ascend RotaryEmbedding output copy");
  }

  void UploadCosSinCache(const Tensor cos_sin_cache) const {
    const auto half_dim = rot_dim_ / 2;
    const auto packed_bytes =
        static_cast<size_t>(max_seq_len_ * rot_dim_) * element_size_;
    const auto table_bytes =
        static_cast<size_t>(max_seq_len_ * head_size_) * element_size_;
    std::vector<uint8_t> packed(packed_bytes);
    std::vector<uint8_t> cosine(table_bytes);
    std::vector<uint8_t> sine(table_bytes);

    auto ret = aclrtMemcpy(packed.data(), packed_bytes, cos_sin_cache.data(),
                           packed_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    Status(ret, "read Ascend RotaryEmbedding packed cache");
    for (int64_t position = 0; position < max_seq_len_; ++position) {
      for (int64_t index = 0; index < head_size_; ++index) {
        const auto destination_index = position * head_size_ + index;
        WriteOne(cosine.data() + destination_index * element_size_);
      }
      for (int64_t index = 0; index < rot_dim_; ++index) {
        const auto source_index = is_neox_ ? index % half_dim : index / 2;
        const auto cos_source =
            packed.data() +
            (position * rot_dim_ + source_index) * element_size_;
        const auto sin_source =
            packed.data() +
            (position * rot_dim_ + half_dim + source_index) * element_size_;
        const auto destination_index = position * head_size_ + index;
        std::memcpy(cosine.data() + destination_index * element_size_,
                    cos_source, element_size_);
        std::memcpy(sine.data() + destination_index * element_size_, sin_source,
                    element_size_);
      }
    }

    ret = aclrtMemcpy(cos_table_data_, table_bytes, cosine.data(), table_bytes,
                      ACL_MEMCPY_HOST_TO_DEVICE);
    Status(ret, "upload Ascend RotaryEmbedding cosine table");
    ret = aclrtMemcpy(sin_table_data_, table_bytes, sine.data(), table_bytes,
                      ACL_MEMCPY_HOST_TO_DEVICE);
    Status(ret, "upload Ascend RotaryEmbedding sine table");
  }

  void WriteOne(uint8_t* destination) const {
    if (query_type_ == DataType::kFloat16) {
      const uint16_t one = 0x3c00;
      std::memcpy(destination, &one, sizeof(one));
    } else if (query_type_ == DataType::kBFloat16) {
      const uint16_t one = 0x3f80;
      std::memcpy(destination, &one, sizeof(one));
    } else {
      const float one = 1.0f;
      std::memcpy(destination, &one, sizeof(one));
    }
  }

  int64_t num_tokens_, head_size_, rot_dim_;
  std::size_t num_heads_, num_kv_heads_;
  int64_t query_token_stride_, key_token_stride_, query_head_stride_, key_head_stride_;
  bool is_neox_;
  DataType query_type_;
  int64_t max_seq_len_{0};
  size_t element_size_{0};
  bool has_key_{false};
  int64_t rotary_mode_{0};
  mutable std::vector<int64_t> live_positions_;
  size_t query_bytes_{0};
  size_t key_bytes_{0};
  mutable const void* cos_sin_cache_data_{nullptr};
  void* cos_table_data_{nullptr};
  void* sin_table_data_{nullptr};
  void* cos_data_{nullptr};
  void* sin_data_{nullptr};
  void* query_out_data_{nullptr};
  void* key_out_data_{nullptr};
  mutable ascend::AclTensorCache cos_table_cache_;
  mutable ascend::AclTensorCache sin_table_cache_;
  mutable ascend::AclTensorCache positions_cache_;
  mutable ascend::AclTensorCache cos_out_cache_;
  mutable ascend::AclTensorCache sin_out_cache_;
  mutable ascend::AclTensorCache cos_rotary_cache_;
  mutable ascend::AclTensorCache sin_rotary_cache_;
  mutable ascend::AclTensorCache query_cache_;
  mutable ascend::AclTensorCache key_cache_;
  mutable ascend::AclTensorCache query_out_cache_;
  mutable ascend::AclTensorCache key_out_cache_;
  mutable aclOpExecutor* cos_index_executor_{nullptr};
  mutable uint64_t cos_index_ws_size_{0};
  mutable aclOpExecutor* sin_index_executor_{nullptr};
  mutable uint64_t sin_index_ws_size_{0};
  mutable aclOpExecutor* query_rotary_executor_{nullptr};
  mutable uint64_t query_rotary_ws_size_{0};
  mutable aclOpExecutor* key_rotary_executor_{nullptr};
  mutable uint64_t key_rotary_ws_size_{0};
};

} // namespace infini::ops::ascend::aclnn
