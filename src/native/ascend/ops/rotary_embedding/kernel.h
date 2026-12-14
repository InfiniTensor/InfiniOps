#ifndef INFINI_OPS_ASCEND_ROTARY_EMBEDDING_KERNEL_H_
#define INFINI_OPS_ASCEND_ROTARY_EMBEDDING_KERNEL_H_

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <tuple>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_copy.h"
#include "aclnnop/aclnn_index_select.h"
#include "aclnnop/aclnn_rotary_position_embedding.h"
#include "base/rotary_embedding.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

// NeoX/GPT-J RoPE. Positions select rows from the packed [cos, sin] cache,
// then CANN rotates the configured prefix of query and an optional key.
template <>
class Operator<RotaryEmbedding, Device::Type::kAscend>
    : public RotaryEmbedding {
 public:
  Operator(const Tensor positions, Tensor query, std::optional<Tensor> key,
           const Tensor cos_sin_cache, int64_t head_size, bool is_neox,
           int64_t rope_dim_offset = 0, bool inverse = false)
      : RotaryEmbedding(positions, query, key, cos_sin_cache, head_size,
                        is_neox, rope_dim_offset, inverse),
        max_seq_len_(static_cast<int64_t>(cos_sin_cache.size(0))),
        element_size_(cos_sin_cache.element_size()),
        has_key_(key.has_value()),
        rotary_mode_(is_neox ? 0 : 1) {
    assert(rope_dim_offset_ == 0 && !inverse_ && rot_dim_ <= head_size_ &&
           (!is_neox_ || rot_dim_ == head_size_) &&
           "Ascend `RotaryEmbedding` supports full-dimension forward "
           "NeoX/GPT-J rotation and partial-prefix forward GPT-J rotation");
    assert(cos_sin_cache_type_ == query_type_ &&
           "Ascend `RotaryEmbedding` requires cache and query dtypes to "
           "match");
    assert(cos_sin_cache.IsContiguous() &&
           "Ascend `RotaryEmbedding` requires a contiguous cache tensor");

    const auto num_tokens = static_cast<int64_t>(num_tokens_);
    const auto head_dim = head_size_;
    const auto acl_dtype = ascend::ToAclDtype(query.dtype());
    tables_ = GetTables(cos_sin_cache);
    cos_sin_cache_data_ = cos_sin_cache.data();

    const auto gathered_bytes =
        static_cast<size_t>(num_tokens * head_dim) * element_size_;
    auto ret = aclrtMalloc(&cos_data_, gathered_bytes, ACL_MEM_MALLOC_NORMAL_ONLY);
    ascend::CheckAcl(ret, "RoPE gathered cosine allocation");
    ret = aclrtMalloc(&sin_data_, gathered_bytes, ACL_MEM_MALLOC_NORMAL_ONLY);
    ascend::CheckAcl(ret, "RoPE gathered sine allocation");

    cos_table_cache_ = ascend::AclTensorCache({max_seq_len_, head_dim},
                                              acl_dtype, tables_->cosine);
    sin_table_cache_ = ascend::AclTensorCache({max_seq_len_, head_dim},
                                              acl_dtype, tables_->sine);
    positions_cache_ = ascend::AclTensorCache(
        {num_tokens}, ACL_INT64, const_cast<void*>(positions.data()));
    cos_out_cache_ =
        ascend::AclTensorCache({num_tokens, head_dim}, acl_dtype, cos_data_);
    sin_out_cache_ =
        ascend::AclTensorCache({num_tokens, head_dim}, acl_dtype, sin_data_);
    cos_rotary_cache_ =
        ascend::AclTensorCache({num_tokens, 1, head_dim}, acl_dtype, cos_data_);
    sin_rotary_cache_ =
        ascend::AclTensorCache({num_tokens, 1, head_dim}, acl_dtype, sin_data_);
    query_bytes_ = static_cast<size_t>(query.numel()) * element_size_;
    ret =
        aclrtMalloc(&query_out_data_, query_bytes_, ACL_MEM_MALLOC_NORMAL_ONLY);
    ascend::CheckAcl(ret, "RoPE query output allocation");
    MakeChunks(query, num_heads_, query_token_stride_, query_head_stride_,
               query_out_data_, query_chunks_);

    if (key.has_value()) {
      key_bytes_ = static_cast<size_t>(key->numel()) * element_size_;
      ret = aclrtMalloc(&key_out_data_, key_bytes_, ACL_MEM_MALLOC_NORMAL_ONLY);
      ascend::CheckAcl(ret, "RoPE key output allocation");
      MakeChunks(*key, num_kv_heads_, key_token_stride_, key_head_stride_,
                 key_out_data_, key_chunks_);
    }
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;

    cos_table_cache_.release();
    sin_table_cache_.release();
    positions_cache_.release();
    cos_out_cache_.release();
    sin_out_cache_.release();
    cos_rotary_cache_.release();
    sin_rotary_cache_.release();
    for (auto* chunks : {&query_chunks_, &key_chunks_}) {
      for (auto& chunk : *chunks) {
        chunk.input.release();
        chunk.output.release();
      }
    }
    if (cos_data_)
      ascend::CheckAcl(aclrtFree(cos_data_), "RoPE gathered cosine release");
    if (sin_data_)
      ascend::CheckAcl(aclrtFree(sin_data_), "RoPE gathered sine release");
    if (query_out_data_)
      ascend::CheckAcl(aclrtFree(query_out_data_), "RoPE query output release");
    if (key_out_data_)
      ascend::CheckAcl(aclrtFree(key_out_data_), "RoPE key output release");
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor positions, Tensor query,
                  std::optional<Tensor> key, const Tensor cos_sin_cache,
                  int64_t head_size, bool is_neox, int64_t rope_dim_offset = 0,
                  bool inverse = false) const override {
    assert(key.has_value() == has_key_ &&
           "Ascend `RotaryEmbedding` key presence changed after planning");
    auto stream = static_cast<aclrtStream>(stream_);

    const bool tables_changed = cos_sin_cache.data() != cos_sin_cache_data_;
    if (tables_changed) {
      // Recorded CANN tasks retain the addresses used at capture.
      if (std::find(previous_tables_.begin(), previous_tables_.end(), tables_)
          == previous_tables_.end()) {
        previous_tables_.push_back(tables_);
      }
      tables_ = GetTables(cos_sin_cache);
      cos_sin_cache_data_ = cos_sin_cache.data();
    }

    auto t_cos_table = cos_table_cache_.get(tables_->cosine);
    auto t_sin_table = sin_table_cache_.get(tables_->sine);
    auto t_positions =
        positions_cache_.get(const_cast<void*>(positions.data()));
    auto t_cos_out = cos_out_cache_.get(cos_data_);
    auto t_sin_out = sin_out_cache_.get(sin_data_);

    if (!cos_index_executor_) {
      ascend::CheckAcl(aclnnIndexSelectGetWorkspaceSize(
                           t_cos_table, 0, t_positions, t_cos_out,
                           &cos_index_ws_size_, &cos_index_executor_),
                       "RoPE cosine gather workspace query");
      ascend::CheckAcl(aclSetAclOpExecutorRepeatable(cos_index_executor_),
                       "RoPE repeatable cosine gather executor");
    } else {
      if (tables_changed) {
        ascend::CheckAcl(aclSetInputTensorAddr(cos_index_executor_, 0,
                                              t_cos_table, tables_->cosine),
                         "RoPE cosine table address");
      }
      ascend::CheckAcl(
          aclSetInputTensorAddr(cos_index_executor_, 1, t_positions,
                                const_cast<void*>(positions.data())),
          "RoPE cosine positions address");
    }

    if (!sin_index_executor_) {
      ascend::CheckAcl(aclnnIndexSelectGetWorkspaceSize(
                           t_sin_table, 0, t_positions, t_sin_out,
                           &sin_index_ws_size_, &sin_index_executor_),
                       "RoPE sine gather workspace query");
      ascend::CheckAcl(aclSetAclOpExecutorRepeatable(sin_index_executor_),
                       "RoPE repeatable sine gather executor");
    } else {
      if (tables_changed) {
        ascend::CheckAcl(aclSetInputTensorAddr(sin_index_executor_, 0,
                                              t_sin_table, tables_->sine),
                         "RoPE sine table address");
      }
      ascend::CheckAcl(
          aclSetInputTensorAddr(sin_index_executor_, 1, t_positions,
                                const_cast<void*>(positions.data())),
          "RoPE sine positions address");
    }

    auto index_ws_size = std::max(cos_index_ws_size_, sin_index_ws_size_);
    auto& index_arena =
        ascend::GetWorkspacePool().Ensure(stream, index_ws_size);
    ascend::CheckAcl(aclnnIndexSelect(index_arena.buf, cos_index_ws_size_,
                                      cos_index_executor_, stream),
                     "RoPE cosine gather execution");
    ascend::CheckAcl(aclnnIndexSelect(index_arena.buf, sin_index_ws_size_,
                                      sin_index_executor_, stream),
                     "RoPE sine gather execution");

    auto t_cos = cos_rotary_cache_.get(cos_data_);
    auto t_sin = sin_rotary_cache_.get(sin_data_);
    RunChunks(query.data(), t_cos, t_sin, query_out_data_, query_chunks_,
              stream);

    if (key.has_value()) {
      RunChunks(key->data(), t_cos, t_sin, key_out_data_, key_chunks_, stream);
    }
  }

 private:
  struct RotaryChunk {
    ascend::AclTensorCache input;
    ascend::AclTensorCache output;
    size_t input_offset;
    size_t output_offset;
    aclOpExecutor* executor{nullptr};
    uint64_t workspace_size{0};
  };

  void MakeChunks(Tensor tensor, int64_t heads, int64_t token_stride,
                  int64_t head_stride, void* output_data,
                  std::vector<RotaryChunk>& chunks) {
    // CANN 9.1 on 310P produces incomplete output for FP16 single-token
    // NeoX RoPE with D=64/128 above eight heads. Limit each ACLNN launch.
    const auto chunk_heads = ascend::IsAscend310P() &&
                                     query_type_ == DataType::kFloat16 &&
                                     num_tokens_ == 1 && is_neox_ &&
                                     (head_size_ == 64 || head_size_ == 128)
                                 ? std::min<int64_t>(heads, 8)
                                 : heads;
    for (int64_t first = 0; first < heads; first += chunk_heads) {
      const auto count = std::min(chunk_heads, heads - first);
      const auto input_offset = first * head_stride * element_size_;
      const auto output_offset = first * head_size_ * element_size_;
      chunks.push_back(
          {ascend::AclTensorCache(
               Tensor{static_cast<uint8_t*>(tensor.data()) + input_offset,
                      {static_cast<int64_t>(num_tokens_), count, head_size_},
                      tensor.dtype(),
                      tensor.device(),
                      {token_stride, head_stride, 1}}),
           ascend::AclTensorCache(
               {static_cast<int64_t>(num_tokens_), count, head_size_},
               ascend::ToAclDtype(tensor.dtype()),
               static_cast<uint8_t*>(output_data) + output_offset),
           input_offset, output_offset});
    }
  }

  void RunChunks(void* input_data, aclTensor* cos, aclTensor* sin,
                 void* output_data, std::vector<RotaryChunk>& chunks,
                 aclrtStream stream) const {
    for (auto& chunk : chunks) {
      auto input = static_cast<uint8_t*>(input_data) + chunk.input_offset;
      auto output = static_cast<uint8_t*>(output_data) + chunk.output_offset;
      RunOne(chunk.input.get(input), cos, sin, input, chunk.output, output,
             chunk.executor, chunk.workspace_size, stream);
    }
  }

  void RunOne(aclTensor* input, aclTensor* cos, aclTensor* sin,
              void* input_data, ascend::AclTensorCache& output_cache,
              void* output_data, aclOpExecutor*& executor,
              uint64_t& workspace_size, aclrtStream stream) const {
    auto output = output_cache.get(output_data);
    if (!executor) {
      auto ret = aclnnRotaryPositionEmbeddingGetWorkspaceSize(
          input, cos, sin, rotary_mode_, output, &workspace_size, &executor);
      ascend::CheckAcl(ret, "aclnnRotaryPositionEmbeddingGetWorkspaceSize");
      ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor),
                       "aclSetAclOpExecutorRepeatable RoPE");
    } else {
      ascend::CheckAcl(aclSetInputTensorAddr(executor, 0, input, input_data),
                       "RoPE input address");
      ascend::CheckAcl(aclSetInputTensorAddr(executor, 1, cos, cos_data_),
                       "RoPE cosine address");
      ascend::CheckAcl(aclSetInputTensorAddr(executor, 2, sin, sin_data_),
                       "RoPE sine address");
      ascend::CheckAcl(aclSetOutputTensorAddr(executor, 0, output, output_data),
                       "RoPE output address");
    }

    auto& rotary_arena =
        ascend::GetWorkspacePool().Ensure(stream, workspace_size);
    auto ret = aclnnRotaryPositionEmbedding(rotary_arena.buf, workspace_size,
                                            executor, stream);
    ascend::CheckAcl(ret, "aclnnRotaryPositionEmbedding");

    // Q/K can be narrow views into a fused QKV projection. Preserve their
    // real token strides when copying the contiguous ACLNN output back.
    aclOpExecutor* copy_executor = nullptr;
    uint64_t copy_workspace_size = 0;
    ret = aclnnInplaceCopyGetWorkspaceSize(input, output, &copy_workspace_size,
                                           &copy_executor);
    ascend::CheckAcl(ret, "aclnnInplaceCopyGetWorkspaceSize RoPE");
    auto& copy_arena =
        ascend::GetWorkspacePool().Ensure(stream, copy_workspace_size);
    ret = aclnnInplaceCopy(copy_arena.buf, copy_workspace_size, copy_executor,
                           stream);
    ascend::CheckAcl(ret, "aclnnInplaceCopy RoPE");
  }

  struct Tables {
    void* cosine = nullptr;
    void* sine = nullptr;
    ~Tables() {
      if (!ascend::IsAclRuntimeAlive()) return;
      if (cosine) (void)aclrtFree(cosine);
      if (sine) (void)aclrtFree(sine);
    }
  };

  std::shared_ptr<Tables> GetTables(const Tensor source) const {
    // The packed RoPE cache is immutable and shared by the model's layers.
    // Reuse its expanded ACLNN tables across token shapes and captured plans.
    using Key = std::tuple<uintptr_t, int, int64_t, int64_t, int64_t, int, bool>;
    thread_local std::map<Key, std::weak_ptr<Tables>> cache;
    const Key key{reinterpret_cast<uintptr_t>(source.data()), source.device().index(),
                  max_seq_len_, head_size_, rot_dim_, static_cast<int>(source.dtype()), is_neox_};
    auto& entry = cache[key];
    if (auto found = entry.lock()) return found;
    auto tables = std::make_shared<Tables>();
    const auto bytes = static_cast<size_t>(max_seq_len_ * head_size_) * element_size_;
    ascend::CheckAcl(aclrtMalloc(&tables->cosine, bytes, ACL_MEM_MALLOC_NORMAL_ONLY),
                     "RoPE cosine table allocation");
    ascend::CheckAcl(aclrtMalloc(&tables->sine, bytes, ACL_MEM_MALLOC_NORMAL_ONLY),
                     "RoPE sine table allocation");
    UploadCosSinCache(source, *tables);
    entry = tables;
    return tables;
  }

  void UploadCosSinCache(const Tensor cos_sin_cache, const Tables& tables) const {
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
    ascend::CheckAcl(ret, "RoPE cos/sin cache download");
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

    ret = aclrtMemcpy(tables.cosine, table_bytes, cosine.data(), table_bytes,
                      ACL_MEMCPY_HOST_TO_DEVICE);
    ascend::CheckAcl(ret, "RoPE cosine table upload");
    ret = aclrtMemcpy(tables.sine, table_bytes, sine.data(), table_bytes,
                      ACL_MEMCPY_HOST_TO_DEVICE);
    ascend::CheckAcl(ret, "RoPE sine table upload");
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

  int64_t max_seq_len_{0};
  size_t element_size_{0};
  bool has_key_{false};
  int64_t rotary_mode_{0};
  size_t query_bytes_{0};
  size_t key_bytes_{0};
  mutable const void* cos_sin_cache_data_{nullptr};
  mutable std::shared_ptr<Tables> tables_;
  mutable std::vector<std::shared_ptr<Tables>> previous_tables_;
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
  mutable std::vector<RotaryChunk> query_chunks_;
  mutable std::vector<RotaryChunk> key_chunks_;
  mutable aclOpExecutor* cos_index_executor_{nullptr};
  mutable uint64_t cos_index_ws_size_{0};
  mutable aclOpExecutor* sin_index_executor_{nullptr};
  mutable uint64_t sin_index_ws_size_{0};
};

}  // namespace infini::ops

#endif
