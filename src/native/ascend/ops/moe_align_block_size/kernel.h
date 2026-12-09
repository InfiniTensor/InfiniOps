#ifndef INFINI_OPS_ASCEND_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_
#define INFINI_OPS_ASCEND_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

#include "acl/acl.h"
#include "base/moe_align_block_size.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "operator.h"

namespace infini::ops {

// Ascend `MoeAlignBlockSize`：参考 `Qwen3 patch/01` 中
// `src/infiniop/ops/moe_align/ascend/moe_align_ascend.cc` 的 bring-up 实现思路，
// 按重构后的 `Operator<Key, Device>` 结构重写：
//   D2H 取 topk_ids（及可选 expert_map）-> host 计算 vLLM 的 block 对齐布局
//   -> H2D 写回 sorted_token_ids / expert_ids / num_tokens_post_padded。
// 该算子需要主机同步，`capture_safe()` 返回 false；InfiniLM 的调用点使用
// `RecordingPolicy::AllowHostReplay`，图模式下会以 eager 方式回放。
template <>
class Operator<MoeAlignBlockSize, Device::Type::kAscend> : public MoeAlignBlockSize {
 public:
  Operator(const Tensor topk_ids, const std::optional<Tensor> expert_map,
           const int64_t num_experts, const int64_t block_size,
           Tensor sorted_token_ids, Tensor experts_ids,
           Tensor num_tokens_post_pad)
      : MoeAlignBlockSize(topk_ids, expert_map, num_experts, block_size,
                          sorted_token_ids, experts_ids, num_tokens_post_pad),
        num_tokens_(topk_ids.size(0)) {}

  bool capture_safe() const override { return false; }

  // 基类 operator() 负责校验后调用虚函数 Run()
  void Run(const Tensor topk_ids, const std::optional<Tensor> expert_map,
           const int64_t num_experts, const int64_t block_size,
           Tensor sorted_token_ids, Tensor experts_ids,
           Tensor num_tokens_post_pad) const override {
    auto stream = static_cast<aclrtStream>(stream_);

    const size_t numel = static_cast<size_t>(numel_);
    const size_t E = static_cast<size_t>(num_experts_);
    const size_t block = static_cast<size_t>(block_size_);
    const size_t max_padded = static_cast<size_t>(sorted_token_ids_size_);
    const size_t max_blocks = static_cast<size_t>(experts_ids_size_);
    const size_t topk = numel / num_tokens_;
    const int32_t sentinel = static_cast<int32_t>(numel);

    topk_ids_host_.resize(numel);
    ascend::CheckAcl(aclrtMemcpyAsync(topk_ids_host_.data(), numel * sizeof(int32_t),
                                      const_cast<void *>(topk_ids.data()), numel * sizeof(int32_t),
                                      ACL_MEMCPY_DEVICE_TO_HOST, stream), "MoeAlignBlockSize D2H topk_ids");
    const bool has_map = expert_map.has_value();
    if (has_map) {
      expert_map_host_.resize(E);
      ascend::CheckAcl(aclrtMemcpyAsync(expert_map_host_.data(), E * sizeof(int32_t),
                                        const_cast<void *>(expert_map->data()), E * sizeof(int32_t),
                                        ACL_MEMCPY_DEVICE_TO_HOST, stream), "MoeAlignBlockSize D2H expert_map");
    }
    ascend::CheckAcl(aclrtSynchronizeStream(stream), "MoeAlignBlockSize sync");

    sorted_host_.assign(max_padded, sentinel);
    experts_host_.assign(max_blocks, -1);
    counts_.assign(E, 0);
    offsets_.assign(E, 0);
    running_.assign(E, 0);

    auto map_expert = [&](int32_t raw) -> int32_t {
      if (!has_map) return raw;
      if (raw < 0 || static_cast<size_t>(raw) >= E) return -1;
      return expert_map_host_[static_cast<size_t>(raw)];
    };

    for (size_t i = 0; i < numel; ++i) {
      const int32_t e = map_expert(topk_ids_host_[i]);
      if (e >= 0 && static_cast<size_t>(e) < E) ++counts_[static_cast<size_t>(e)];
    }
    size_t total = 0;
    for (size_t e = 0; e < E; ++e) {
      offsets_[e] = total;
      total += (counts_[e] + block - 1) / block * block;
    }
    for (size_t i = 0; i < numel; ++i) {
      const int32_t e = map_expert(topk_ids_host_[i]);
      if (e < 0 || static_cast<size_t>(e) >= E) continue;
      const size_t pos = offsets_[static_cast<size_t>(e)] + running_[static_cast<size_t>(e)]++;
      if (pos < max_padded) sorted_host_[pos] = static_cast<int32_t>(i);
    }
    for (size_t e = 0; e < E; ++e) {
      const size_t nblocks = ((counts_[e] + block - 1) / block);
      const size_t block_off = offsets_[e] / block;
      for (size_t b = 0; b < nblocks && (block_off + b) < max_blocks; ++b) {
        experts_host_[block_off + b] = static_cast<int32_t>(e);
      }
    }
    num_tokens_post_pad_host_ = static_cast<int32_t>(std::min(total, max_padded));

    ascend::CheckAcl(aclrtMemcpyAsync(sorted_token_ids.data(), max_padded * sizeof(int32_t),
                                      sorted_host_.data(), max_padded * sizeof(int32_t),
                                      ACL_MEMCPY_HOST_TO_DEVICE, stream), "MoeAlignBlockSize H2D sorted");
    ascend::CheckAcl(aclrtMemcpyAsync(experts_ids.data(), max_blocks * sizeof(int32_t),
                                      experts_host_.data(), max_blocks * sizeof(int32_t),
                                      ACL_MEMCPY_HOST_TO_DEVICE, stream), "MoeAlignBlockSize H2D experts");
    ascend::CheckAcl(aclrtMemcpyAsync(num_tokens_post_pad.data(), sizeof(int32_t),
                                      &num_tokens_post_pad_host_, sizeof(int32_t),
                                      ACL_MEMCPY_HOST_TO_DEVICE, stream), "MoeAlignBlockSize H2D total");
  }

 private:
  const size_t num_tokens_;
  mutable std::vector<int32_t> topk_ids_host_;
  mutable std::vector<int32_t> expert_map_host_;
  mutable std::vector<int32_t> sorted_host_;
  mutable std::vector<int32_t> experts_host_;
  mutable std::vector<size_t> counts_;
  mutable std::vector<size_t> offsets_;
  mutable std::vector<size_t> running_;
  mutable int32_t num_tokens_post_pad_host_{0};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_
