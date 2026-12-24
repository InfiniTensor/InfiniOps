#ifndef INFINI_OPS_ASCEND_PLE_EMBEDDING_LOOKUP_KERNEL_H_
#define INFINI_OPS_ASCEND_PLE_EMBEDDING_LOOKUP_KERNEL_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "acl/acl.h"
#include "base/ple_embedding_lookup.h"
#ifdef INFINI_HAS_CUSTOM_KERNELS
#include "aclrtlaunch_qwen4_ple_gather_bf16.h"
#endif
#include "native/ascend/common.h"
#include "native/ascend/qwen4_aclnn_utils_.h"
#include "native/ascend/qwen4_host_utils_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<PleEmbeddingLookup, Device::Type::kAscend>
    : public PleEmbeddingLookup {
 public:
  Operator(const Tensor ids, const std::vector<Tensor> shards,
           int64_t rows_per_shard, int64_t first_shard, Tensor out)
      : PleEmbeddingLookup(ids, shards, rows_per_shard, first_shard, out) {
    const int64_t zero = 0;
    ascend::CheckAcl(aclrtMalloc(&zero_i64_dev_, sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST),
                     "PleEmbeddingLookup malloc zero");
    ascend::CheckAcl(aclrtMemcpy(zero_i64_dev_, sizeof(int64_t), &zero,
                                 sizeof(int64_t), ACL_MEMCPY_HOST_TO_DEVICE),
                     "PleEmbeddingLookup H2D zero");
  }

  ~Operator() override {
    if (zero_i64_dev_ && ascend::IsAclRuntimeAlive()) {
      (void)aclrtFree(zero_i64_dev_);
      zero_i64_dev_ = nullptr;
    }
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor ids, const std::vector<Tensor> shards,
                  int64_t rows_per_shard, int64_t first_shard,
                  Tensor out) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    const int64_t pairs = static_cast<int64_t>(ids.numel());
    const int64_t head_dim = static_cast<int64_t>(out.size(1) / ids.size(1));
    const int64_t num_shards = static_cast<int64_t>(shards.size());
    if (pairs <= 0 || head_dim <= 0) return;

    const aclDataType out_adt = ascend::ToAclDtype(out.dtype());
    const size_t out_elem = ascend::qwen4::ElemBytes(out.dtype());

    auto t_out = ascend::qwen4::MakeContigTensor({pairs, head_dim}, out_adt, out.data());
    ascend::qwen4::RunFillScalar(t_out, 0.0f, stream);
    if (num_shards == 0) return;

#ifdef INFINI_HAS_CUSTOM_KERNELS
    // Shards own disjoint intervals. Skip non-local IDs instead of gathering
    // the first row of every shard for every token and masking it afterwards.
    if (pairs >= 256 && pairs % 4 == 0 && head_dim == 128 &&
        ids.dtype() == DataType::kInt64 && out.dtype() == DataType::kBFloat16 &&
        ids.IsContiguous() && out.IsContiguous() &&
        std::all_of(shards.begin(), shards.end(), [](const Tensor& sh) {
          return sh.dtype() == DataType::kBFloat16 && sh.IsContiguous();
        })) {
      const auto blocks = static_cast<uint32_t>(
          std::min<int64_t>(40, (pairs + 255) / 256));
      for (int64_t s = 0; s < num_shards; ++s) {
        auto& sh = shards[s];
        if (sh.size(0) == 0) continue;
        ascend::CheckAcl(aclrtlaunch_qwen4_ple_gather_bf16(
            blocks, stream, const_cast<void*>(ids.data()),
            const_cast<void*>(sh.data()), out.data(), pairs,
            (first_shard + s) * rows_per_shard, sh.size(0)),
            "PLE shard gather");
      }
      return;
    }
#endif

    const size_t ids_i64_b = ascend::qwen4::Align256(static_cast<size_t>(pairs) * sizeof(int64_t));
    const size_t mask_b = ascend::qwen4::Align256(static_cast<size_t>(pairs));
    const size_t gath_b = ascend::qwen4::Align256(static_cast<size_t>(pairs * head_dim) * out_elem);

    auto& ws = ascend::GetWorkspacePool().Ensure(
        stream, 3 * ids_i64_b + 3 * mask_b + gath_b, "qwen4_tmp");
    auto* ptr = static_cast<uint8_t*>(ws.buf);
    auto alloc = [&](size_t bytes) -> void* {
      void* p = ptr;
      ptr += bytes;
      return p;
    };

    void* ids_i64_p = alloc(ids_i64_b);
    void* loc_i64_p = alloc(ids_i64_b);
    void* safe_i64_p = alloc(ids_i64_b);
    void* ge_p = alloc(mask_b);
    void* lt_p = alloc(mask_b);
    void* mask_p = alloc(mask_b);
    void* gath_p = alloc(gath_b);

    auto t_ids_i64 = ascend::qwen4::MakeContigTensor({pairs}, ACL_INT64, ids_i64_p);
    auto t_ids_in = ascend::qwen4::MakeContigTensor(
        {pairs}, ascend::ToAclDtype(ids.dtype()), const_cast<void*>(ids.data()));
    if (ids.dtype() == DataType::kInt64) {
      ascend::qwen4::RunCopy(t_ids_i64, t_ids_in, stream);
    } else {
      ascend::qwen4::RunCast(t_ids_in, ACL_INT64, t_ids_i64, stream);
    }

    auto t_loc = ascend::qwen4::MakeContigTensor({pairs}, ACL_INT64, loc_i64_p);
    auto t_safe = ascend::qwen4::MakeContigTensor({pairs}, ACL_INT64, safe_i64_p);
    auto t_zero = ascend::qwen4::MakeContigTensor({1}, ACL_INT64, zero_i64_dev_);
    auto t_ge = ascend::qwen4::MakeContigTensor({pairs}, ACL_BOOL, ge_p);
    auto t_lt = ascend::qwen4::MakeContigTensor({pairs}, ACL_BOOL, lt_p);
    auto t_mask = ascend::qwen4::MakeContigTensor({pairs}, ACL_BOOL, mask_p);
    auto t_mask2d = ascend::qwen4::MakeContigTensor({pairs, 1}, ACL_BOOL, mask_p);
    auto t_gath = ascend::qwen4::MakeContigTensor({pairs, head_dim}, out_adt, gath_p);

    for (int64_t s = 0; s < num_shards; ++s) {
      const Tensor& sh = shards[static_cast<size_t>(s)];
      const int64_t shard_rows = static_cast<int64_t>(sh.size(0));
      if (shard_rows <= 0) continue;
      const int64_t lo = (first_shard + s) * rows_per_shard;

      ascend::qwen4::RunAddsI64(t_ids_i64, -lo, t_loc, stream);
      ascend::qwen4::RunGeScalarI64(t_loc, 0, t_ge, stream);
      ascend::qwen4::RunLtScalarI64(t_loc, shard_rows, t_lt, stream);
      ascend::qwen4::RunLogicalAnd(t_ge, t_lt, t_mask, stream);
      ascend::qwen4::RunSWhere(t_mask, t_loc, t_zero, t_safe, stream);

      auto t_sh = ascend::qwen4::MakeContigTensor(
          {shard_rows, head_dim}, ascend::ToAclDtype(sh.dtype()),
          const_cast<void*>(sh.data()));
      ascend::qwen4::RunIndexSelect(t_sh, 0, t_safe, t_gath, stream);
      ascend::qwen4::RunSWhere(t_mask2d, t_gath, t_out, t_out, stream);
    }
  }

 private:
  void* zero_i64_dev_{nullptr};
};

}  // namespace infini::ops

#endif
