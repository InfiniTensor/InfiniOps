#ifndef INFINI_OPS_NVIDIA_GEMM_CUBLAS_H_
#define INFINI_OPS_NVIDIA_GEMM_CUBLAS_H_

#include <cstdlib>
#include <cublasLt.h>
#include "native/cuda/nvidia/blas.h"
#include "native/cuda/nvidia/ops/gemm/handle_owner.h"
#include "native/cuda/ops/gemm/blas.h"

namespace infini::ops {

template <>
class Operator<Gemm, Device::Type::kNvidia, 0>
    : public BlasGemm<Blas<Device::Type::kNvidia>> {
 public:
  template <typename... Tail>
  static bool supports(const Config& config, const Tensor a, const Tensor b,
                       const Tail&... tail) {
    static_assert(sizeof...(Tail) == 1 || sizeof...(Tail) == 6);
    const auto& y = std::get<sizeof...(Tail) - 1>(std::tie(tail...));
    return GemmConfig::SupportsMetadata(config, a, b, y);
  }

  Operator(const Tensor a, const Tensor b, const std::optional<Tensor> c,
           std::optional<float> alpha, std::optional<float> beta,
           std::optional<int> trans_a, std::optional<int> trans_b, Tensor y)
      : BlasGemm<Blas<Device::Type::kNvidia>>{a,    b,       c,       alpha,
                                              beta, trans_a, trans_b, y},
        handle_{NvidiaGemmHandle::Acquire(
            y.device().index(),
            static_cast<cublasMath_t>(
                CUBLAS_DEFAULT_MATH |
                CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION))} { prepare_projection(a, b, y); }

  Operator(const Tensor a, const Tensor b, Tensor y)
      : Operator{a,
                 b,
                 std::nullopt,
                 std::nullopt,
                 std::nullopt,
                 std::nullopt,
                 std::nullopt,
                 y} {}

  using Gemm::operator();

  void operator()(const Tensor a, const Tensor b, const std::optional<Tensor> c,
                  std::optional<float> alpha, std::optional<float> beta,
                  std::optional<int> ta, std::optional<int> tb,
                  Tensor y) const override {
    if (plan_ && !ta.value_or(trans_a_) && !tb.value_or(trans_b_) && !c &&
        !(reinterpret_cast<uintptr_t>(a.data()) % 256) &&
        !(reinterpret_cast<uintptr_t>(b.data()) % 256) &&
        !(reinterpret_cast<uintptr_t>(y.data()) % 256)) {
      const float scale = alpha.value_or(alpha_), zero = 0;
      const auto& p = *plan_;
      if (cublasLtMatmul(p.h, p.op, &scale, b.data(), p.w, a.data(), p.x,
                         &zero, y.data(), p.y, y.data(), p.y, &p.algo,
                         nullptr, 0, reinterpret_cast<cudaStream_t>(stream_)) ==
          CUBLAS_STATUS_SUCCESS) return;
    }
    BlasGemm<Blas<Device::Type::kNvidia>>::operator()(
        a, b, c, alpha, beta, ta, tb, y);
  }

 private:
  struct Plan {
    cublasLtHandle_t h{};
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t w{}, x{}, y{};
    cublasLtMatmulPreference_t pref{};
    cublasLtMatmulAlgo_t algo{};
    ~Plan() {
      if (pref) cublasLtMatmulPreferenceDestroy(pref);
      if (w) cublasLtMatrixLayoutDestroy(w);
      if (x) cublasLtMatrixLayoutDestroy(x);
      if (y) cublasLtMatrixLayoutDestroy(y);
      if (op) cublasLtMatmulDescDestroy(op);
      if (h) cublasLtDestroy(h);
    }
  };
  std::shared_ptr<Plan> plan_;

  void prepare_projection(Tensor a, Tensor b, Tensor y) {
    const char* enabled = std::getenv("INFINIOPS_ASR_LT");
    if (!enabled || *enabled != '1' || m_ < 768 || m_ > 4096 ||
        a.ndim() != 2 || b.ndim() != 2 || y.ndim() != 2 ||
        a.dtype() != DataType::kBFloat16 || b.dtype() != a.dtype() ||
        y.dtype() != a.dtype() || !a.IsContiguous() || !y.IsContiguous() ||
        b.stride(0) != 1 || b.stride(1) != k_ || trans_a_ || trans_b_ ||
        (k_ != 3584 && k_ != 18944 && k_ != 2048 && k_ != 6144) ||
        n_ > 37888 || n_ % 256) return;
    auto p = std::make_shared<Plan>();
    cublasOperation_t trans = CUBLAS_OP_T;
    if (cublasLtCreate(&p->h) ||
        cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F) ||
        cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSA,
                                        &trans, sizeof(trans)) ||
        cublasLtMatrixLayoutCreate(&p->w, CUDA_R_16BF, k_, n_, k_) ||
        cublasLtMatrixLayoutCreate(&p->x, CUDA_R_16BF, k_, m_, k_) ||
        cublasLtMatrixLayoutCreate(&p->y, CUDA_R_16BF, n_, m_, n_) ||
        cublasLtMatmulPreferenceCreate(&p->pref)) return;
    cublasLtMatmulHeuristicResult_t candidates[8]{};
    int count = 0;
    if (cublasLtMatmulAlgoGetHeuristic(p->h, p->op, p->w, p->x, p->y, p->y,
                                       p->pref, 8, candidates, &count)) return;
    // Offline SM80 sweep, no split-K workspace or reduced-precision reduction.
    const int choice = m_ > 2048 ? (k_ == 18944 || k_ == 6144 ? 3 : 2)
                       : k_ == 18944 ? 4 : n_ >= 12288 ? 2 : 3;
    if (count <= choice || candidates[choice].state ||
        candidates[choice].workspaceSize) return;
    p->algo = candidates[choice].algo;
    plan_ = std::move(p);
  }

 public:
  bool capture_safe() const override { return true; }

 protected:
  cublasHandle_t GetHandle() const override { return handle_->get(); }

 private:
  std::shared_ptr<NvidiaGemmHandle> handle_;
};

}  // namespace infini::ops

#endif
