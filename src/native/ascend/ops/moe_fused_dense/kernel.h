#ifndef INFINI_OPS_ASCEND_MOE_FUSED_DENSE_KERNEL_H_
#define INFINI_OPS_ASCEND_MOE_FUSED_DENSE_KERNEL_H_

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#if __has_include("aclnnop/aclnn_inplace_index_add.h")
#define INFINI_OPS_HAS_INPLACE_INDEX_ADD 1
#else
#endif
#include "aclnnop/aclnn_embedding.h"
#include "aclnnop/aclnn_addmm.h"
#include "aclnnop/aclnn_sigmoid.h"
#include "aclnnop/aclnn_mul.h"
#include "aclnnop/aclnn_index_add.h"
#include "aclnnop/aclnn_zero.h"
#include "base/moe_fused_dense.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

namespace ascend_moe_fused_dense_detail {

// 一次性执行一个 aclnn 算子：新建 executor -> 取 workspace -> 下发。
// executor 交给 CANN 回收（与 copy/kernel.h 的做法一致，避免 repeatable 带来的 double-free）。
template <class GetWs, class Exec>
inline void RunAclnn(GetWs get_ws, Exec exec, aclrtStream stream, const char *name) {
  uint64_t ws = 0;
  aclOpExecutor *executor = nullptr;
  ascend::CheckAcl(get_ws(&ws, &executor), name);
  auto &arena = ascend::GetWorkspacePool().Ensure(stream, ws);
  ascend::CheckAcl(exec(arena.buf, ws, executor, stream), name);
}

inline uint16_t F32ToBf16(float f) {
  uint32_t x;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t r = (x + 0x7fffu + ((x >> 16) & 1u)) >> 16;
  return static_cast<uint16_t>(r);
}

inline uint16_t F32ToFp16(float f) {
  __fp16 h = static_cast<__fp16>(f);
  uint16_t out;
  std::memcpy(&out, &h, sizeof(out));
  return out;
}

class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  ~DeviceBuffer() { Release(); }
  void Ensure(size_t bytes) {
    if (bytes_ >= bytes && ptr_ != nullptr) return;
    Release();
    bytes_ = std::max<size_t>(bytes, 512);
    ascend::CheckAcl(aclrtMalloc(&ptr_, bytes_, ACL_MEM_MALLOC_NORMAL_ONLY),
                     "MoeFusedDense aclrtMalloc");
  }
  void *get() const { return ptr_; }
  void Release() {
    if (ptr_ != nullptr && ascend::IsAclRuntimeAlive()) {
      aclrtFree(ptr_);
    }
    ptr_ = nullptr;
    bytes_ = 0;
  }
 private:
  void *ptr_{nullptr};
  size_t bytes_{0};
};

}  // namespace ascend_moe_fused_dense_detail

// Ascend `MoeFusedDense`：参考 `Qwen3 patch/01` 中
// `src/infiniop/ops/moe_fused_dense/ascend/moe_fused_dense_ascend.cc` 的思路
// （gather -> 专家 GEMM -> SiLU(gate)*up -> 专家 GEMM -> 加权 index_add），
// 按重构后的 `Operator<Key, Device>` 结构重写。
// 实现为 host 编排的多个 aclnn 调用：D2H 读取 num_tokens_post_padded /
// sorted_token_ids / expert_ids / topk_weights，在主机上按专家分段，再对每个
// 专家用 aclnnGemm 等算子计算。需要主机同步，`capture_safe()` 返回 false，
// 由 InfiniLM 的 `RecordingPolicy::AllowHostReplay` 以 eager 方式回放。
template <>
class Operator<MoeFusedDense, Device::Type::kAscend> : public MoeFusedDense {
 public:
  Operator(Tensor output, const Tensor hidden, const Tensor w13, const Tensor w2,
           const Tensor weights, const Tensor ids, const Tensor sorted,
           const Tensor experts, const Tensor total, size_t block_size,
           const std::optional<Tensor> bias1, const std::optional<Tensor> bias2)
      : MoeFusedDense(output, hidden, w13, w2, weights, ids, sorted, experts,
                      total, block_size, bias1, bias2),
        hidden_cache_(hidden), output_cache_(output) {
    assert(!bias1.has_value() && !bias2.has_value() &&
           "Ascend `MoeFusedDense` provider does not support bias yet");
    assert((hidden.dtype() == DataType::kBFloat16 || hidden.dtype() == DataType::kFloat16) &&
           "Ascend `MoeFusedDense` supports bfloat16/float16");
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;
    hidden_cache_.release();
    output_cache_.release();
    for (auto *t : owned_tensors_) aclDestroyTensor(t);
    owned_tensors_.clear();
  }

  bool capture_safe() const override { return false; }

  void operator()(Tensor output, const Tensor hidden, const Tensor w13,
                  const Tensor w2, const Tensor weights, const Tensor ids,
                  const Tensor sorted, const Tensor experts, const Tensor total,
                  size_t block_size, const std::optional<Tensor> bias1,
                  const std::optional<Tensor> bias2) const override {
    Invocation(output, hidden, w13, w2, weights, ids, sorted, experts, total,
               block_size, bias1, bias2);
    auto stream = static_cast<aclrtStream>(stream_);
    using namespace ascend_moe_fused_dense_detail;

    const size_t N = hidden.size(0), H = hidden.size(1);
    const size_t E = w13.size(0), I = w2.size(2), K = ids.size(1);
    const size_t pairs = N * K;
    const size_t max_padded = sorted.numel(), max_blocks = experts.numel();
    const size_t elem = 2;
    const aclDataType adt = ascend::ToAclDtype(hidden.dtype());

    // 1) D2H 元数据
    int32_t n32 = 0;
    sorted_host_.resize(max_padded);
    experts_host_.resize(max_blocks);
    weights_host_.resize(pairs);
    ascend::CheckAcl(aclrtMemcpyAsync(&n32, sizeof(int32_t), total.data(), sizeof(int32_t),
                                      ACL_MEMCPY_DEVICE_TO_HOST, stream), "MoeFusedDense D2H total");
    ascend::CheckAcl(aclrtMemcpyAsync(sorted_host_.data(), max_padded * sizeof(int32_t), sorted.data(),
                                      max_padded * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST, stream), "MoeFusedDense D2H sorted");
    ascend::CheckAcl(aclrtMemcpyAsync(experts_host_.data(), max_blocks * sizeof(int32_t), experts.data(),
                                      max_blocks * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST, stream), "MoeFusedDense D2H experts");
    ascend::CheckAcl(aclrtMemcpyAsync(weights_host_.data(), pairs * sizeof(float), weights.data(),
                                      pairs * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST, stream), "MoeFusedDense D2H weights");
    ascend::CheckAcl(aclrtSynchronizeStream(stream), "MoeFusedDense sync");

    // 2) 输出清零
    aclTensor *t_out = output_cache_.get(output.data());
    RunAclnn([&](uint64_t *ws, aclOpExecutor **ex) { return aclnnInplaceZeroGetWorkspaceSize(t_out, ws, ex); },
             [&](void *w, uint64_t s, aclOpExecutor *ex, aclrtStream st) { return aclnnInplaceZero(w, s, ex, st); },
             stream, "MoeFusedDense zero");
    const size_t n = static_cast<size_t>(std::max<int32_t>(n32, 0));
    if (n == 0) return;

    // 3) 按专家分段（sorted 已按专家块连续排列）
    const size_t blk = block_size;
    const size_t nb = std::min((n + blk - 1) / blk, max_blocks);
    seg_begin_.assign(E + 1, 0);
    size_t acc = 0;
    for (size_t b = 0; b < nb; ++b) {
      const int32_t e = experts_host_[b];
      if (e < 0 || static_cast<size_t>(e) >= E) continue;
      acc += blk;
      seg_begin_[static_cast<size_t>(e) + 1] = acc;
    }
    for (size_t e = 0; e < E; ++e) seg_begin_[e + 1] = std::max(seg_begin_[e + 1], seg_begin_[e]);

    // 零 bias（Addmm 的 self），长度取 max(2I, H)
    const size_t max_n = std::max(2 * I, H);
    zero_buf_.Ensure(max_n * elem);
    {
      std::vector<uint8_t> z(max_n * elem, 0);
      ascend::CheckAcl(aclrtMemcpy(zero_buf_.get(), z.size(), z.data(), z.size(), ACL_MEMCPY_HOST_TO_DEVICE), "MoeFusedDense zero buf");
    }
    const float one_f = 1.0f, zero_f = 0.0f;
    aclScalar *alpha = aclCreateScalar(const_cast<float *>(&one_f), ACL_FLOAT);
    aclScalar *beta = aclCreateScalar(const_cast<float *>(&zero_f), ACL_FLOAT);

    // aclTensor 构造：shape + 可选 strides（为空表示连续）
    auto mk = [&](std::vector<int64_t> shape, aclDataType dt, void *p, std::vector<int64_t> strides = {}) {
      if (strides.empty()) {
        strides.assign(shape.size(), 1);
        for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) strides[i] = strides[i + 1] * shape[i + 1];
      }
      aclTensor *t = aclCreateTensor(shape.data(), shape.size(), dt, strides.data(), 0,
                                     ACL_FORMAT_ND, shape.data(), shape.size(), p);
      owned_tensors_.push_back(t);
      return t;
    };
    aclTensor *t_hidden = hidden_cache_.get(const_cast<void *>(hidden.data()));

    for (size_t e = 0; e < E; ++e) {
      const size_t r0 = seg_begin_[e], r1 = std::min(seg_begin_[e + 1], n);
      const size_t rows = r1 > r0 ? r1 - r0 : 0;
      if (rows == 0) continue;
      const int64_t R = static_cast<int64_t>(rows);

      token_idx_host_.resize(rows);
      row_w_host_.resize(rows);
      for (size_t r = 0; r < rows; ++r) {
        const int32_t pair = sorted_host_[r0 + r];
        if (pair >= 0 && static_cast<size_t>(pair) < pairs) {
          token_idx_host_[r] = static_cast<int32_t>(static_cast<size_t>(pair) / K);
          const float w = weights_host_[static_cast<size_t>(pair)];
          row_w_host_[r] = (hidden.dtype() == DataType::kBFloat16) ? F32ToBf16(w) : F32ToFp16(w);
        } else {
          token_idx_host_[r] = 0;
          row_w_host_[r] = 0;
        }
      }
      idx_buf_.Ensure(rows * sizeof(int32_t));
      w_buf_.Ensure(rows * elem);
      x_buf_.Ensure(rows * H * elem);
      g_buf_.Ensure(rows * I * elem);
      u_buf_.Ensure(rows * I * elem);
      s_buf_.Ensure(rows * I * elem);
      a_buf_.Ensure(rows * I * elem);
      y_buf_.Ensure(rows * H * elem);
      yw_buf_.Ensure(rows * H * elem);
      ascend::CheckAcl(aclrtMemcpyAsync(idx_buf_.get(), rows * sizeof(int32_t), token_idx_host_.data(),
                                        rows * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE, stream), "MoeFusedDense H2D idx");
      ascend::CheckAcl(aclrtMemcpyAsync(w_buf_.get(), rows * elem, row_w_host_.data(), rows * elem,
                                        ACL_MEMCPY_HOST_TO_DEVICE, stream), "MoeFusedDense H2D w");

      aclTensor *t_idx = mk({R}, ACL_INT32, idx_buf_.get());
      aclTensor *t_w = mk({R, 1}, adt, w_buf_.get());
      aclTensor *t_x = mk({R, static_cast<int64_t>(H)}, adt, x_buf_.get());
      aclTensor *t_g = mk({R, static_cast<int64_t>(I)}, adt, g_buf_.get());
      aclTensor *t_u = mk({R, static_cast<int64_t>(I)}, adt, u_buf_.get());
      aclTensor *t_s = mk({R, static_cast<int64_t>(I)}, adt, s_buf_.get());
      aclTensor *t_a = mk({R, static_cast<int64_t>(I)}, adt, a_buf_.get());
      aclTensor *t_y = mk({R, static_cast<int64_t>(H)}, adt, y_buf_.get());
      aclTensor *t_yw = mk({R, static_cast<int64_t>(H)}, adt, yw_buf_.get());
      // 权重 [N, K] 连续存储；Addmm 需要 mat2=[K, N]，用转置视图（strides 交换）
      uint8_t *w13_e = static_cast<uint8_t *>(const_cast<void *>(w13.data())) + e * 2 * I * H * elem;
      uint8_t *w2_e = static_cast<uint8_t *>(const_cast<void *>(w2.data())) + e * H * I * elem;
      aclTensor *t_wg = mk({static_cast<int64_t>(H), static_cast<int64_t>(I)}, adt, w13_e, {1, static_cast<int64_t>(H)});
      aclTensor *t_wu = mk({static_cast<int64_t>(H), static_cast<int64_t>(I)}, adt, w13_e + I * H * elem, {1, static_cast<int64_t>(H)});
      aclTensor *t_w2 = mk({static_cast<int64_t>(I), static_cast<int64_t>(H)}, adt, w2_e, {1, static_cast<int64_t>(I)});
      aclTensor *t_bias_i = mk({static_cast<int64_t>(I)}, adt, zero_buf_.get());
      aclTensor *t_bias_h = mk({static_cast<int64_t>(H)}, adt, zero_buf_.get());

      // X[r,:] = hidden[token_idx[r], :]（aclnnEmbedding 已在本仓昇腾后端验证）
      RunAclnn([&](uint64_t *ws, aclOpExecutor **ex) { return aclnnEmbeddingGetWorkspaceSize(t_hidden, t_idx, t_x, ws, ex); },
               [&](void *w, uint64_t sz, aclOpExecutor *ex, aclrtStream st) { return aclnnEmbedding(w, sz, ex, st); },
               stream, "MoeFusedDense embedding");
      auto addmm = [&](aclTensor *A, aclTensor *B, aclTensor *bias, aclTensor *Y, const char *name) {
        RunAclnn([&](uint64_t *ws, aclOpExecutor **ex) { return aclnnAddmmGetWorkspaceSize(bias, A, B, beta, alpha, Y, 0, ws, ex); },
                 [&](void *w, uint64_t sz, aclOpExecutor *ex, aclrtStream st) { return aclnnAddmm(w, sz, ex, st); },
                 stream, name);
      };
      addmm(t_x, t_wg, t_bias_i, t_g, "MoeFusedDense addmm gate");
      addmm(t_x, t_wu, t_bias_i, t_u, "MoeFusedDense addmm up");
      // silu(g) = g * sigmoid(g)
      RunAclnn([&](uint64_t *ws, aclOpExecutor **ex) { return aclnnSigmoidGetWorkspaceSize(t_g, t_s, ws, ex); },
               [&](void *w, uint64_t sz, aclOpExecutor *ex, aclrtStream st) { return aclnnSigmoid(w, sz, ex, st); },
               stream, "MoeFusedDense sigmoid");
      RunAclnn([&](uint64_t *ws, aclOpExecutor **ex) { return aclnnMulGetWorkspaceSize(t_g, t_s, t_s, ws, ex); },
               [&](void *w, uint64_t sz, aclOpExecutor *ex, aclrtStream st) { return aclnnMul(w, sz, ex, st); },
               stream, "MoeFusedDense mul silu");
      RunAclnn([&](uint64_t *ws, aclOpExecutor **ex) { return aclnnMulGetWorkspaceSize(t_s, t_u, t_a, ws, ex); },
               [&](void *w, uint64_t sz, aclOpExecutor *ex, aclrtStream st) { return aclnnMul(w, sz, ex, st); },
               stream, "MoeFusedDense mul act");
      addmm(t_a, t_w2, t_bias_h, t_y, "MoeFusedDense addmm down");
      // 按路由权重缩放（[R,H] * [R,1] 广播）
      RunAclnn([&](uint64_t *ws, aclOpExecutor **ex) { return aclnnMulGetWorkspaceSize(t_y, t_w, t_yw, ws, ex); },
               [&](void *w, uint64_t sz, aclOpExecutor *ex, aclrtStream st) { return aclnnMul(w, sz, ex, st); },
               stream, "MoeFusedDense mul weight");
      // output[token_idx[r], :] += yw[r, :]
      RunAclnn([&](uint64_t *ws, aclOpExecutor **ex) { return aclnnIndexAddGetWorkspaceSize(t_out, 0, t_idx, t_yw, alpha, t_out, ws, ex); },
               [&](void *w, uint64_t sz, aclOpExecutor *ex, aclrtStream st) { return aclnnIndexAdd(w, sz, ex, st); },
               stream, "MoeFusedDense index_add");
      for (auto *t : owned_tensors_) aclDestroyTensor(t);
      owned_tensors_.clear();
    }
    aclDestroyScalar(alpha);
    aclDestroyScalar(beta);
    ascend::CheckAcl(aclrtSynchronizeStream(stream), "MoeFusedDense tail sync");
  }

 private:
  mutable ascend::AclTensorCache hidden_cache_;
  mutable ascend::AclTensorCache output_cache_;
  mutable std::vector<aclTensor *> owned_tensors_;
  mutable ascend_moe_fused_dense_detail::DeviceBuffer idx_buf_, w_buf_, x_buf_, g_buf_, u_buf_, s_buf_, a_buf_, y_buf_, yw_buf_, zero_buf_;
  mutable std::vector<int32_t> sorted_host_, experts_host_, token_idx_host_;
  mutable std::vector<float> weights_host_;
  mutable std::vector<uint16_t> row_w_host_;
  mutable std::vector<size_t> seg_begin_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_MOE_FUSED_DENSE_KERNEL_H_
