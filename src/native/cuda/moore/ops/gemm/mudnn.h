#ifndef INFINI_OPS_MOORE_GEMM_MUDNN_H_
#define INFINI_OPS_MOORE_GEMM_MUDNN_H_

#include <mudnncxx/mudnn.h>
#include <musa_runtime_api.h>

#include <cstdint>
#include <optional>

#include "base/gemm.h"
#include "native/cuda/moore/mudnn_utils.h"
#include "native/cuda/moore/ops/gemm/gemm.h"
#include "native/cuda/moore/runtime_.h"
#include "tensor.h"

namespace infini::ops::moore {

class MuDnnGemmPlan {
 public:
  static bool Eligible(const Tensor& a, const Tensor& b, const Tensor& y,
                       bool has_c, float alpha, bool trans_a, bool trans_b) {
    if (has_c || alpha != 1.0F || trans_a || trans_b) return false;
    if (a.shape().size() != 2 || b.shape().size() != 2 || y.shape().size() != 2)
      return false;
    if (a.dtype() != DataType::kBFloat16 || b.dtype() != a.dtype() ||
        y.dtype() != a.dtype())
      return false;
    const auto m = y.size(-2), n = y.size(-1), k = a.size(-1);
    if (a.size(-2) != m || b.size(-2) != k || b.size(-1) != n ||
        a.stride(-1) != 1 || y.stride(-1) != 1)
      return false;
    if (!m || !n || !k || a.stride(-2) != k || y.stride(-2) != n) return false;
    return (b.stride(-1) == 1 && b.stride(-2) == n) ||
           (b.stride(-2) == 1 && b.stride(-1) == k);
  }

  explicit MuDnnGemmPlan(int device) : handle(device) {}

  void Initialize(const Tensor& av, const Tensor& bv, const Tensor& yv) {
    Check(handle.SetAllowTF32(false));
    Check(op.SetComputeMode(musa::dnn::MatMul::ComputeMode::TENSOR));
    const bool bt = bv.stride(-2) == 1;
    Check(op.SetTranspose(false, bt));
    Check(op.SetAlpha(1));
    Check(op.SetBeta(0));
    const int64_t m = yv.size(-2), n = yv.size(-1), k = av.size(-1);
    Check(a.SetType(musa::dnn::Tensor::Type::BFLOAT16));
    Check(a.SetNdInfo({m, k}));
    Check(a.SetAddr(av.data()));
    Check(b.SetType(musa::dnn::Tensor::Type::BFLOAT16));
    Check(b.SetNdInfo({bt ? n : k, bt ? k : n}));
    Check(b.SetAddr(bv.data()));
    Check(y.SetType(musa::dnn::Tensor::Type::BFLOAT16));
    Check(y.SetNdInfo({m, n}));
    Check(y.SetAddr(yv.data()));
    Check(op.GetWorkspaceSize(handle, bytes, y, a, b));
  }

  std::size_t workspace_size_in_bytes() const { return bytes; }

  bool HasWorkspace(void* workspace, std::size_t size) const {
    return !bytes || (workspace && size >= bytes);
  }

  void Run(const Tensor& av, const Tensor& bv, const Tensor& yv, void* stream,
           void* workspace) {
    Check(handle.SetStream(static_cast<musaStream_t>(stream)));
    Check(a.SetAddr(av.data()));
    Check(b.SetAddr(bv.data()));
    Check(y.SetAddr(yv.data()));
    Check(op.Run(handle, y, a, b, [this, workspace](std::size_t requested) {
      if (requested > bytes || (requested && !workspace))
        Fail("muDNN GEMM workspace size check", -1);
      return musa::dnn::MemoryHandler(workspace, [](void*) {});
    }));
  }

 private:
  static void Check(musa::dnn::Status status) {
    if (status != musa::dnn::Status::SUCCESS)
      Fail("muDNN GEMM", static_cast<int>(status));
  }

  musa::dnn::Handle handle;
  musa::dnn::MatMul op;
  musa::dnn::Tensor a, b, y;
  std::size_t bytes = 0;
};

}  // namespace infini::ops::moore

namespace infini::ops {

template <>
class Operator<Gemm, Device::Type::kMoore, 1> : public Gemm {
  using Plan = moore::MuDnnGemmPlan;

 public:
  static bool supports(const Tensor& a, const Tensor& b, const Tensor& y) {
    return Plan::Eligible(a, b, y, false, 1.0F, false, false);
  }

  static bool supports(const Tensor& a, const Tensor& b,
                       const std::optional<Tensor>& c,
                       std::optional<float> alpha, std::optional<float>,
                       std::optional<int> trans_a, std::optional<int> trans_b,
                       const Tensor& y) {
    return Plan::Eligible(a, b, y, c.has_value(), alpha.value_or(1.0F),
                          trans_a.value_or(0), trans_b.value_or(0));
  }

  Operator(const Tensor a, const Tensor b, const std::optional<Tensor> c,
           std::optional<float> alpha, std::optional<float> beta,
           std::optional<int> trans_a, std::optional<int> trans_b, Tensor y)
      : Gemm(a, b, c, alpha, beta, trans_a, trans_b, y),
        worker_(y.device().index()),
        plan_(y.device().index()) {
    worker_.Check(a, b, c, y);
    if (!supports(a, b, c, alpha, beta, trans_a, trans_b, y))
      moore::Fail("unsupported muDNN GEMM parameters", -1);
    plan_.Initialize(a, b, y);
  }

  Operator(const Tensor a, const Tensor b, Tensor y)
      : Operator(a, b, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                 std::nullopt, y) {}

  using Gemm::operator();

  bool capture_safe() const override { return worker_.Matches(); }

  std::size_t workspace_size_in_bytes() const override {
    return plan_.workspace_size_in_bytes();
  }

  void operator()(const Tensor a, const Tensor b, const std::optional<Tensor> c,
                  std::optional<float> alpha, std::optional<float>,
                  std::optional<int> trans_a, std::optional<int> trans_b,
                  Tensor y) const override {
    worker_.Check(a, b, c, y);
    if (!Plan::Eligible(a, b, y, c.has_value(), alpha.value_or(alpha_),
                        trans_a.value_or(trans_a_),
                        trans_b.value_or(trans_b_)) ||
        y.size(0) != m_ || y.size(1) != n_ || a.size(1) != k_ ||
        b.strides() != b_strides_)
      moore::Fail("muDNN GEMM plan mismatch", -1);
    if (plan_.HasWorkspace(workspace_, workspace_size_in_bytes_)) {
      plan_.Run(a, b, y, stream_, workspace_);
      return;
    }

    // Plain handles (including Python calls) do not lease workspace.
    // Graph owners must provide stable storage before capture.
    auto stream = static_cast<musaStream_t>(stream_);
    if (workspace_ || workspace_size_in_bytes_ || !moore::CanWarmup(stream))
      moore::Fail("insufficient muDNN GEMM workspace", -1);
    void* scratch = nullptr;
    // InfiniRT's Moore async allocation hooks are currently stubs.
    auto status = musaMallocAsync(&scratch, workspace_size_in_bytes(), stream);
    if (status != musaSuccess)
      moore::Fail("muDNN GEMM workspace allocation", static_cast<int>(status));
    plan_.Run(a, b, y, stream_, scratch);
    status = musaFreeAsync(scratch, stream);
    if (status != musaSuccess)
      moore::Fail("muDNN GEMM workspace release", static_cast<int>(status));
  }

 private:
  const moore::GemmWorker worker_;
  mutable Plan plan_;
};

}  // namespace infini::ops

#endif
