#ifndef INFINI_OPS_ASCEND_QWEN4_ACLNN_UTILS_H_
#define INFINI_OPS_ASCEND_QWEN4_ACLNN_UTILS_H_

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <stdexcept>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_abs.h"
#include "aclnnop/aclnn_add.h"
#include "aclnnop/aclnn_cast.h"
#if __has_include("aclnnop/aclnn_chunk_gated_delta_rule.h")
#include "aclnnop/aclnn_chunk_gated_delta_rule.h"
#endif
#include "aclnnop/aclnn_copy.h"
#include "aclnnop/aclnn_div.h"
#include "aclnnop/aclnn_exp.h"
#include "aclnnop/aclnn_fill_scalar.h"
#include "aclnnop/aclnn_gather.h"
#include "aclnnop/aclnn_ge_scalar.h"
#if __has_include("aclnnop/aclnn_grouped_matmul_v5.h")
#include "aclnnop/aclnn_grouped_matmul_v5.h"
#else
#include "aclnnop/aclnn_grouped_matmul_v4.h"
#endif
#include "aclnnop/aclnn_index_copy.h"
#include "aclnnop/aclnn_index_select.h"
#include "aclnnop/aclnn_logical_and.h"
#include "aclnnop/aclnn_lt_scalar.h"
#include "aclnnop/aclnn_matmul.h"
#include "aclnnop/aclnn_maximum.h"
#include "aclnnop/aclnn_mean.h"
#include "aclnnop/aclnn_moe_gating_top_k_softmax_v2.h"
#include "aclnnop/aclnn_moe_init_routing_v3.h"
#include "aclnnop/aclnn_moe_token_unpermute.h"
#include "aclnnop/aclnn_mul.h"
#include "aclnnop/aclnn_neg.h"
#include "aclnnop/aclnn_recurrent_gated_delta_rule.h"
#include "aclnnop/aclnn_reduce_sum.h"
#include "aclnnop/aclnn_rms_norm.h"
#include "aclnnop/aclnn_rsqrt.h"
#include "aclnnop/aclnn_s_where.h"
#include "aclnnop/aclnn_sigmoid.h"
#include "aclnnop/aclnn_sign.h"
#include "aclnnop/aclnn_silu.h"
#include "aclnnop/aclnn_softmax.h"
#include "aclnnop/aclnn_softplus.h"
#include "aclnnop/aclnn_sqrt.h"
#include "aclnnop/aclnn_sub.h"
#include "aclnnop/aclnn_swi_glu.h"
#include "aclnnop/aclnn_topk.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"

namespace infini::ops::ascend::qwen4 {

struct AclTensorGuard {
  aclTensor* ptr = nullptr;
  AclTensorGuard() = default;
  explicit AclTensorGuard(aclTensor* p) : ptr(p) {}
  ~AclTensorGuard() {
    if (ptr) aclDestroyTensor(ptr);
  }
  AclTensorGuard(const AclTensorGuard&) = delete;
  AclTensorGuard& operator=(const AclTensorGuard&) = delete;
  AclTensorGuard(AclTensorGuard&& o) noexcept : ptr(o.ptr) { o.ptr = nullptr; }
  AclTensorGuard& operator=(AclTensorGuard&& o) noexcept {
    if (this != &o) {
      if (ptr) aclDestroyTensor(ptr);
      ptr = o.ptr;
      o.ptr = nullptr;
    }
    return *this;
  }
  operator aclTensor*() const { return ptr; }
  aclTensor* release() {
    aclTensor* p = ptr;
    ptr = nullptr;
    return p;
  }
};

struct AclScalarGuard {
  aclScalar* ptr = nullptr;
  explicit AclScalarGuard(aclScalar* p) : ptr(p) {}
  ~AclScalarGuard() {
    if (ptr) aclDestroyScalar(ptr);
  }
  AclScalarGuard(const AclScalarGuard&) = delete;
  AclScalarGuard& operator=(const AclScalarGuard&) = delete;
  operator aclScalar*() const { return ptr; }
};

struct AclIntArrayGuard {
  aclIntArray* ptr = nullptr;
  explicit AclIntArrayGuard(aclIntArray* p) : ptr(p) {}
  ~AclIntArrayGuard() {
    if (ptr) aclDestroyIntArray(ptr);
  }
  AclIntArrayGuard(const AclIntArrayGuard&) = delete;
  AclIntArrayGuard& operator=(const AclIntArrayGuard&) = delete;
  operator aclIntArray*() const { return ptr; }
};

struct AclTensorListGuard {
  aclTensorList* ptr = nullptr;
  explicit AclTensorListGuard(aclTensorList* p) : ptr(p) {}
  ~AclTensorListGuard() {
    if (ptr) aclDestroyTensorList(ptr);
  }
  AclTensorListGuard(const AclTensorListGuard&) = delete;
  AclTensorListGuard& operator=(const AclTensorListGuard&) = delete;
  operator aclTensorList*() const { return ptr; }
};

inline size_t Align256(size_t n) { return (n + 255u) & ~static_cast<size_t>(255u); }

inline AclTensorGuard MakeContigTensor(const std::vector<int64_t>& shape,
                                       aclDataType dtype, void* data) {
  std::vector<int64_t> strides(shape.size(), 1);
  int64_t s = 1;
  for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
    strides[i] = s;
    s *= shape[i];
  }
  std::vector<int64_t> storage = {s};
  return AclTensorGuard(aclCreateTensor(
      shape.data(), static_cast<int64_t>(shape.size()), dtype, strides.data(),
      0, ACL_FORMAT_ND, storage.data(), 1, data));
}

inline AclTensorGuard MakeStridedTensor(const std::vector<int64_t>& shape,
                                        const std::vector<int64_t>& strides,
                                        aclDataType dtype, void* data,
                                        int64_t storage_offset = 0) {
  int64_t storage_elems = storage_offset + 1;
  for (size_t i = 0; i < shape.size(); ++i) {
    if (shape[i] == 0) {
      storage_elems = storage_offset;
      break;
    }
    if (shape[i] > 1 && strides[i] > 0) {
      storage_elems += (shape[i] - 1) * strides[i];
    }
  }
  std::vector<int64_t> storage = {storage_elems};
  return AclTensorGuard(aclCreateTensor(
      shape.data(), static_cast<int64_t>(shape.size()), dtype, strides.data(),
      storage_offset, ACL_FORMAT_ND, storage.data(), 1, data));
}

inline void RunCast(const aclTensor* src, aclDataType dst_dt, aclTensor* dst,
                    aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnCastGetWorkspaceSize(src, dst_dt, dst, &ws, &exec), "aclnnCast ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnCast(arena.buf, ws, exec, stream), "aclnnCast exec");
}

inline void RunCopy(aclTensor* dst, const aclTensor* src, aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnInplaceCopyGetWorkspaceSize(dst, src, &ws, &exec), "aclnnCopy ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnInplaceCopy(arena.buf, ws, exec, stream), "aclnnCopy exec");
}

inline void RunFillScalar(aclTensor* self, float val, aclrtStream stream) {
  AclScalarGuard sc(aclCreateScalar(&val, ACL_FLOAT));
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnInplaceFillScalarGetWorkspaceSize(self, sc, &ws, &exec), "aclnnFillScalar ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnInplaceFillScalar(arena.buf, ws, exec, stream), "aclnnFillScalar exec");
}

inline void RunFillScalarI32(aclTensor* self, int32_t val, aclrtStream stream) {
  AclScalarGuard sc(aclCreateScalar(&val, ACL_INT32));
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnInplaceFillScalarGetWorkspaceSize(self, sc, &ws, &exec), "aclnnFillScalarI32 ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnInplaceFillScalar(arena.buf, ws, exec, stream), "aclnnFillScalarI32 exec");
}

inline void RunGather(const aclTensor* self, int64_t dim,
                      const aclTensor* index, aclTensor* out,
                      aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnGatherGetWorkspaceSize(self, dim, index, out, &ws, &exec),
           "aclnnGather ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnGather(arena.buf, ws, exec, stream), "aclnnGather exec");
}

inline void RunIndexSelect(const aclTensor* self, int64_t dim,
                           const aclTensor* index, aclTensor* out,
                           aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnIndexSelectGetWorkspaceSize(self, dim, index, out, &ws, &exec),
           "aclnnIndexSelect ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnIndexSelect(arena.buf, ws, exec, stream), "aclnnIndexSelect exec");
}

inline void RunInplaceIndexCopy(aclTensor* self, int64_t dim,
                                const aclTensor* index, const aclTensor* src,
                                aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnInplaceIndexCopyGetWorkspaceSize(self, dim, index, src, &ws, &exec),
           "aclnnInplaceIndexCopy ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnInplaceIndexCopy(arena.buf, ws, exec, stream),
           "aclnnInplaceIndexCopy exec");
}

inline void RunMul(const aclTensor* a, const aclTensor* b, aclTensor* out,
                   aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnMulGetWorkspaceSize(a, b, out, &ws, &exec), "aclnnMul ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnMul(arena.buf, ws, exec, stream), "aclnnMul exec");
}

inline void RunMuls(const aclTensor* a, float scalar, aclTensor* out,
                    aclrtStream stream) {
  AclScalarGuard sc(aclCreateScalar(&scalar, ACL_FLOAT));
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnMulsGetWorkspaceSize(a, sc, out, &ws, &exec), "aclnnMuls ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnMuls(arena.buf, ws, exec, stream), "aclnnMuls exec");
}

inline void RunDiv(const aclTensor* a, const aclTensor* b, aclTensor* out,
                   aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnDivGetWorkspaceSize(a, b, out, &ws, &exec), "aclnnDiv ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnDiv(arena.buf, ws, exec, stream), "aclnnDiv exec");
}

inline void RunAdd(const aclTensor* a, const aclTensor* b, float alpha_val,
                   aclTensor* out, aclrtStream stream) {
  AclScalarGuard alpha(aclCreateScalar(&alpha_val, ACL_FLOAT));
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnAddGetWorkspaceSize(a, b, alpha, out, &ws, &exec), "aclnnAdd ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnAdd(arena.buf, ws, exec, stream), "aclnnAdd exec");
}

inline void RunAdds(const aclTensor* a, float other_val, float alpha_val,
                    aclTensor* out, aclrtStream stream) {
  AclScalarGuard other(aclCreateScalar(&other_val, ACL_FLOAT));
  AclScalarGuard alpha(aclCreateScalar(&alpha_val, ACL_FLOAT));
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnAddsGetWorkspaceSize(a, other, alpha, out, &ws, &exec), "aclnnAdds ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnAdds(arena.buf, ws, exec, stream), "aclnnAdds exec");
}

inline void RunAddsI64(const aclTensor* a, int64_t other_val, aclTensor* out,
                       aclrtStream stream) {
  int64_t alpha_val = 1;
  AclScalarGuard other(aclCreateScalar(&other_val, ACL_INT64));
  AclScalarGuard alpha(aclCreateScalar(&alpha_val, ACL_INT64));
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnAddsGetWorkspaceSize(a, other, alpha, out, &ws, &exec), "aclnnAddsI64 ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnAdds(arena.buf, ws, exec, stream), "aclnnAddsI64 exec");
}

inline void RunGeScalarI64(const aclTensor* a, int64_t val, aclTensor* out,
                           aclrtStream stream) {
  AclScalarGuard sc(aclCreateScalar(&val, ACL_INT64));
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnGeScalarGetWorkspaceSize(a, sc, out, &ws, &exec), "aclnnGeScalarI64 ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnGeScalar(arena.buf, ws, exec, stream), "aclnnGeScalarI64 exec");
}

inline void RunLtScalarI64(const aclTensor* a, int64_t val, aclTensor* out,
                           aclrtStream stream) {
  AclScalarGuard sc(aclCreateScalar(&val, ACL_INT64));
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnLtScalarGetWorkspaceSize(a, sc, out, &ws, &exec), "aclnnLtScalarI64 ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnLtScalar(arena.buf, ws, exec, stream), "aclnnLtScalarI64 exec");
}

inline void RunLogicalAnd(const aclTensor* a, const aclTensor* b,
                          aclTensor* out, aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnLogicalAndGetWorkspaceSize(a, b, out, &ws, &exec), "aclnnLogicalAnd ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnLogicalAnd(arena.buf, ws, exec, stream), "aclnnLogicalAnd exec");
}

inline void RunSub(const aclTensor* a, const aclTensor* b, float alpha_val,
                   aclTensor* out, aclrtStream stream) {
  AclScalarGuard alpha(aclCreateScalar(&alpha_val, ACL_FLOAT));
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnSubGetWorkspaceSize(a, b, alpha, out, &ws, &exec), "aclnnSub ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnSub(arena.buf, ws, exec, stream), "aclnnSub exec");
}

inline void RunSigmoid(const aclTensor* a, aclTensor* out, aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnSigmoidGetWorkspaceSize(a, out, &ws, &exec), "aclnnSigmoid ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnSigmoid(arena.buf, ws, exec, stream), "aclnnSigmoid exec");
}

inline void RunSilu(const aclTensor* a, aclTensor* out, aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnSiluGetWorkspaceSize(a, out, &ws, &exec), "aclnnSilu ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnSilu(arena.buf, ws, exec, stream), "aclnnSilu exec");
}

inline void RunExp(const aclTensor* a, aclTensor* out, aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnExpGetWorkspaceSize(a, out, &ws, &exec), "aclnnExp ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnExp(arena.buf, ws, exec, stream), "aclnnExp exec");
}

inline void RunNeg(const aclTensor* a, aclTensor* out, aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnNegGetWorkspaceSize(a, out, &ws, &exec), "aclnnNeg ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnNeg(arena.buf, ws, exec, stream), "aclnnNeg exec");
}

inline void RunRsqrt(const aclTensor* a, aclTensor* out, aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnRsqrtGetWorkspaceSize(a, out, &ws, &exec), "aclnnRsqrt ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnRsqrt(arena.buf, ws, exec, stream), "aclnnRsqrt exec");
}

inline void RunSoftplus(const aclTensor* a, float beta, float threshold,
                        aclTensor* out, aclrtStream stream) {
  AclScalarGuard b_sc(aclCreateScalar(&beta, ACL_FLOAT));
  AclScalarGuard t_sc(aclCreateScalar(&threshold, ACL_FLOAT));
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnSoftplusGetWorkspaceSize(a, b_sc, t_sc, out, &ws, &exec),
           "aclnnSoftplus ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnSoftplus(arena.buf, ws, exec, stream), "aclnnSoftplus exec");
}

inline void RunSoftmax(const aclTensor* a, int64_t dim, aclTensor* out,
                       aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnSoftmaxGetWorkspaceSize(a, dim, out, &ws, &exec), "aclnnSoftmax ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnSoftmax(arena.buf, ws, exec, stream), "aclnnSoftmax exec");
}

inline void RunTopk(const aclTensor* a, int64_t k, int64_t dim, bool largest,
                    bool sorted, aclTensor* vals, aclTensor* idx,
                    aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnTopkGetWorkspaceSize(a, k, dim, largest, sorted, vals, idx, &ws, &exec),
           "aclnnTopk ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnTopk(arena.buf, ws, exec, stream), "aclnnTopk exec");
}

inline void RunGeScalarI32(const aclTensor* a, int32_t val, aclTensor* out,
                           aclrtStream stream) {
  AclScalarGuard sc(aclCreateScalar(&val, ACL_INT32));
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnGeScalarGetWorkspaceSize(a, sc, out, &ws, &exec), "aclnnGeScalar ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnGeScalar(arena.buf, ws, exec, stream), "aclnnGeScalar exec");
}

inline void RunSWhere(const aclTensor* cond, const aclTensor* self,
                      const aclTensor* other, aclTensor* out,
                      aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnSWhereGetWorkspaceSize(cond, self, other, out, &ws, &exec),
           "aclnnSWhere ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnSWhere(arena.buf, ws, exec, stream), "aclnnSWhere exec");
}

inline void RunMean(const aclTensor* a, const std::vector<int64_t>& dims,
                    bool keep_dim, aclDataType dtype, aclTensor* out,
                    aclrtStream stream) {
  AclIntArrayGuard dim_arr(aclCreateIntArray(dims.data(), dims.size()));
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnMeanGetWorkspaceSize(a, dim_arr, keep_dim, dtype, out, &ws, &exec),
           "aclnnMean ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnMean(arena.buf, ws, exec, stream), "aclnnMean exec");
}

inline void RunReduceSum(const aclTensor* a, const std::vector<int64_t>& dims,
                         bool keep_dim, aclDataType dtype, aclTensor* out,
                         aclrtStream stream) {
  AclIntArrayGuard dim_arr(aclCreateIntArray(dims.data(), dims.size()));
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnReduceSumGetWorkspaceSize(a, dim_arr, keep_dim, dtype, out, &ws, &exec),
           "aclnnReduceSum ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnReduceSum(arena.buf, ws, exec, stream), "aclnnReduceSum exec");
}

inline void RunRmsNorm(const aclTensor* x, const aclTensor* gamma, double eps,
                       aclTensor* y, aclTensor* rstd, aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnRmsNormGetWorkspaceSize(x, gamma, eps, y, rstd, &ws, &exec),
           "aclnnRmsNorm ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnRmsNorm(arena.buf, ws, exec, stream), "aclnnRmsNorm exec");
}

inline void RunMatmul(const aclTensor* a, const aclTensor* b, aclTensor* out,
                      aclrtStream stream, int8_t cube_math_type = 1) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnMatmulGetWorkspaceSize(a, b, out, cube_math_type, &ws, &exec),
           "aclnnMatmul ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnMatmul(arena.buf, ws, exec, stream), "aclnnMatmul exec");
}

inline void RunSwiGlu(const aclTensor* a, int64_t dim, aclTensor* out,
                      aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnSwiGluGetWorkspaceSize(a, dim, out, &ws, &exec), "aclnnSwiGlu ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnSwiGlu(arena.buf, ws, exec, stream), "aclnnSwiGlu exec");
}

inline void RunMoeInitRoutingV3(
    const aclTensor* x, const aclTensor* expert_idx, int64_t active_num,
    int64_t expert_num, const std::vector<int64_t>& active_range,
    aclTensor* expanded_x, aclTensor* expanded_row_idx,
    aclTensor* expert_tokens_count, aclTensor* expanded_scale,
    aclrtStream stream) {
  AclIntArrayGuard range_arr(aclCreateIntArray(active_range.data(), active_range.size()));
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnMoeInitRoutingV3GetWorkspaceSize(
               x, expert_idx, nullptr, nullptr, active_num, -1, expert_num, 0, 1,
               true, -1, range_arr, 0, expanded_x, expanded_row_idx,
               expert_tokens_count, expanded_scale, &ws, &exec),
           "aclnnMoeInitRoutingV3 ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnMoeInitRoutingV3(arena.buf, ws, exec, stream),
           "aclnnMoeInitRoutingV3 exec");
}

inline void RunGroupedMatmul(AclTensorGuard x, AclTensorGuard w,
                               const aclTensor* group_list, AclTensorGuard out,
                               aclrtStream stream) {
  // aclDestroyTensorList also frees every aclTensor* inside it, so transfer
  // ownership out of AclTensorGuard via release() to avoid double-free.
  const aclTensor* x_arr[1] = {x.release()};
  const aclTensor* w_arr[1] = {w.release()};
  const aclTensor* o_arr[1] = {out.release()};
  AclTensorListGuard x_list(aclCreateTensorList(x_arr, 1));
  AclTensorListGuard w_list(aclCreateTensorList(w_arr, 1));
  AclTensorListGuard o_list(aclCreateTensorList(o_arr, 1));
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
#if __has_include("aclnnop/aclnn_grouped_matmul_v5.h")
  CheckAcl(aclnnGroupedMatmulV5GetWorkspaceSize(
               x_list, w_list, nullptr, nullptr, nullptr, nullptr, nullptr,
               nullptr, group_list, nullptr, nullptr, nullptr, 3, 0, 1, 0,
               nullptr, o_list, nullptr, nullptr, &ws, &exec),
           "aclnnGroupedMatmulV5 ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnGroupedMatmulV5(arena.buf, ws, exec, stream),
           "aclnnGroupedMatmulV5 exec");
#else
  CheckAcl(aclnnGroupedMatmulV4GetWorkspaceSize(
               x_list, w_list, nullptr, nullptr, nullptr, nullptr, nullptr,
               nullptr, group_list, nullptr, nullptr, nullptr, 3, 0, 1, 0,
               o_list, nullptr, nullptr, &ws, &exec),
           "aclnnGroupedMatmulV4 ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnGroupedMatmulV4(arena.buf, ws, exec, stream),
           "aclnnGroupedMatmulV4 exec");
#endif
}

inline void RunMoeTokenUnpermute(const aclTensor* permuted_tokens,
                                 const aclTensor* sorted_indices,
                                 const aclTensor* probs, aclTensor* out,
                                 aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnMoeTokenUnpermuteGetWorkspaceSize(
               permuted_tokens, sorted_indices, probs, false, nullptr, out, &ws,
               &exec),
           "aclnnMoeTokenUnpermute ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnMoeTokenUnpermute(arena.buf, ws, exec, stream),
           "aclnnMoeTokenUnpermute exec");
}


using FlaChunkRawFn = int (*) (
    void *q, void *k, void *v, void *g, void *beta, void *init, void *out,
    void *final_state, const int32_t *seq_lens, int64_t num_reqs,
    int64_t total_tokens, int64_t hk, int64_t dk, int64_t hv, int64_t dv,
    float scale, void *stream);

inline FlaChunkRawFn GetFlaChunkRaw() {
  static FlaChunkRawFn fn = [] {
    const char *path = std::getenv("INFINILM_FLA_BRIDGE");
    if (path == nullptr || *path == '\0') return static_cast<FlaChunkRawFn>(nullptr);
    void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) return static_cast<FlaChunkRawFn>(nullptr);
    return reinterpret_cast<FlaChunkRawFn>(dlsym(handle, "infinilm_fla_chunk_raw"));
  }();
  return fn;
}

inline void RunFlaChunkRaw(
    void *q, void *k, void *v, void *g, void *beta, void *init, void *out,
    void *final_state, const int32_t *seq_lens, int64_t num_reqs,
    int64_t total_tokens, int64_t hk, int64_t dk, int64_t hv, int64_t dv,
    float scale, void *stream) {
  auto fn = GetFlaChunkRaw();
  if (fn == nullptr) throw std::runtime_error("INFINILM_FLA_BRIDGE raw entry is unavailable");
  if (fn(q, k, v, g, beta, init, out, final_state, seq_lens, num_reqs,
         total_tokens, hk, dk, hv, dv, scale, stream) != 0) {
    throw std::runtime_error("FLA raw chunk bridge failed");
  }
}

using FlaChunkGatedDeltaRuleFn = int (*)(
    void *q, void *k, void *v, void *g, void *beta, void *init, void *out,
    void *final_state, const int32_t *seq_lens, int64_t num_reqs,
    int64_t total_tokens, int64_t hk, int64_t dk, int64_t hv, int64_t dv,
    float scale, void *stream);

inline FlaChunkGatedDeltaRuleFn GetFlaChunkGatedDeltaRule() {
  static FlaChunkGatedDeltaRuleFn fn = [] {
    const char *path = std::getenv("INFINILM_FLA_BRIDGE");
    if (path == nullptr || *path == '\0') {
      return static_cast<FlaChunkGatedDeltaRuleFn>(nullptr);
    }
    void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
      return static_cast<FlaChunkGatedDeltaRuleFn>(nullptr);
    }
    return reinterpret_cast<FlaChunkGatedDeltaRuleFn>(
        dlsym(handle, "infinilm_fla_chunk_test"));
  }();
  return fn;
}

inline void RunFlaChunkGatedDeltaRule(
    void *q, void *k, void *v, void *g, void *beta, void *init, void *out,
    void *final_state, const int32_t *seq_lens, int64_t num_reqs,
    int64_t total_tokens, int64_t hk, int64_t dk, int64_t hv, int64_t dv,
    float scale, void *stream) {
  auto fn = GetFlaChunkGatedDeltaRule();
  if (fn == nullptr) {
    throw std::runtime_error("INFINILM_FLA_BRIDGE is unavailable");
  }
  const int rc = fn(q, k, v, g, beta, init, out, final_state, seq_lens,
                    num_reqs, total_tokens, hk, dk, hv, dv, scale, stream);
  if (rc != 0) {
    throw std::runtime_error("FLA chunk gated delta rule bridge failed");
  }
}

#if __has_include("aclnnop/aclnn_chunk_gated_delta_rule.h")
inline void RunChunkGatedDeltaRule(
    const aclTensor* query, const aclTensor* key, const aclTensor* value,
    const aclTensor* beta, const aclTensor* initial_state,
    const aclTensor* actual_seq_lengths, const aclTensor* g_optional,
    float scale_value, const aclTensor* out, const aclTensor* final_state,
    aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnChunkGatedDeltaRuleGetWorkspaceSize(
               query, key, value, beta, initial_state, actual_seq_lengths,
               g_optional, scale_value, out, final_state, &ws, &exec),
           "aclnnChunkGatedDeltaRule ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnChunkGatedDeltaRule(arena.buf, ws, exec, stream),
           "aclnnChunkGatedDeltaRule exec");
}
#endif


using FlaRecurrentGatedDeltaRuleFn = int (*)(
    void *q, void *k, void *v, void *beta, void *state, void *state_indices,
    void *final_state_indices, void *g, void *out, int64_t pool, int64_t B, int64_t hk, int64_t hv, int64_t dk,
    int64_t dv, float scale, void *stream);

inline FlaRecurrentGatedDeltaRuleFn GetFlaRecurrentGatedDeltaRule() {
  static FlaRecurrentGatedDeltaRuleFn fn = [] {
    const char *path = std::getenv("INFINILM_FLA_BRIDGE");
    if (path == nullptr || *path == '\0') {
      return static_cast<FlaRecurrentGatedDeltaRuleFn>(nullptr);
    }
    void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
      return static_cast<FlaRecurrentGatedDeltaRuleFn>(nullptr);
    }
    return reinterpret_cast<FlaRecurrentGatedDeltaRuleFn>(
        dlsym(handle, "infinilm_fla_recurrent"));
  }();
  return fn;
}

inline void RunFlaRecurrentGatedDeltaRule(
    void *q, void *k, void *v, void *beta, void *state, void *state_indices,
    void *final_state_indices, void *g, void *out, int64_t pool, int64_t B, int64_t hk, int64_t hv,
    int64_t dk, int64_t dv, float scale, void *stream) {
  auto fn = GetFlaRecurrentGatedDeltaRule();
  if (fn == nullptr) {
    throw std::runtime_error("INFINILM_FLA_BRIDGE is unavailable");
  }
  const int rc = fn(q, k, v, beta, state, state_indices, final_state_indices, g, out, pool, B,
                    hk, hv, dk, dv, scale, stream);
  if (rc != 0) {
    throw std::runtime_error("FLA recurrent gated delta rule bridge failed");
  }
}

inline void RunRecurrentGatedDeltaRule(
    const aclTensor* query, const aclTensor* key, const aclTensor* value,
    const aclTensor* beta, aclTensor* state_ref,
    const aclTensor* actual_seq_lengths, const aclTensor* ssm_state_indices,
    const aclTensor* g, float scale_value, aclTensor* out, aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnRecurrentGatedDeltaRuleGetWorkspaceSize(
               query, key, value, beta, state_ref, actual_seq_lengths,
               ssm_state_indices, g, nullptr, nullptr, scale_value, out, &ws,
               &exec),
           "aclnnRecurrentGatedDeltaRule ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnRecurrentGatedDeltaRule(arena.buf, ws, exec, stream),
           "aclnnRecurrentGatedDeltaRule exec");
}

inline void RunMoeGatingTopKSoftmaxV2(const aclTensor* x, int64_t k,
                                      int64_t renorm, aclTensor* y_out,
                                      aclTensor* expert_idx_out,
                                      aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnMoeGatingTopKSoftmaxV2GetWorkspaceSize(
               x, nullptr, k, renorm, false, y_out, expert_idx_out, nullptr,
               &ws, &exec),
           "aclnnMoeGatingTopKSoftmaxV2 ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnMoeGatingTopKSoftmaxV2(arena.buf, ws, exec, stream),
           "aclnnMoeGatingTopKSoftmaxV2 exec");
}

inline void RunAbs(const aclTensor* a, aclTensor* out, aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnAbsGetWorkspaceSize(a, out, &ws, &exec), "aclnnAbs ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnAbs(arena.buf, ws, exec, stream), "aclnnAbs exec");
}

inline void RunSign(const aclTensor* a, aclTensor* out, aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnSignGetWorkspaceSize(a, out, &ws, &exec), "aclnnSign ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnSign(arena.buf, ws, exec, stream), "aclnnSign exec");
}

inline void RunSqrt(const aclTensor* a, aclTensor* out, aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnSqrtGetWorkspaceSize(a, out, &ws, &exec), "aclnnSqrt ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnSqrt(arena.buf, ws, exec, stream), "aclnnSqrt exec");
}

inline void RunMaximum(const aclTensor* a, const aclTensor* b, aclTensor* out,
                       aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  CheckAcl(aclnnMaximumGetWorkspaceSize(a, b, out, &ws, &exec), "aclnnMaximum ws");
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(aclnnMaximum(arena.buf, ws, exec, stream), "aclnnMaximum exec");
}

}  // namespace infini::ops::ascend::qwen4

#endif
