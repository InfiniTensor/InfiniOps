#ifndef INFINI_OPS_MOORE_GEMM_MUBLAS_H_
#define INFINI_OPS_MOORE_GEMM_MUBLAS_H_

#include <infini/rt/device_guard.h>

#include <map>
#include <memory>
#include <type_traits>

#include "native/cuda/moore/blas.h"
#include "native/cuda/moore/ops/gemm/gemm.h"
#include "native/cuda/ops/gemm/blas.h"

namespace infini::ops {

template <>
class Operator<Gemm, Device::Type::kMoore, 0>
    : public BlasGemm<Blas<Device::Type::kMoore>> {
  using Base = BlasGemm<Blas<Device::Type::kMoore>>;
  using Backend = Blas<Device::Type::kMoore>;
  using HandleType = std::remove_pointer_t<mublasHandle_t>;

 public:
  Operator(const Tensor a, const Tensor b, const std::optional<Tensor> c,
           std::optional<float> alpha, std::optional<float> beta,
           std::optional<int> trans_a, std::optional<int> trans_b, Tensor y)
      : Base(a, b, c, alpha, beta, trans_a, trans_b, y),
        worker_(y.device().index()) {
    worker_.Check(a, b, c, y);
    handle_ = AcquireHandle(y.device().index());
  }

  Operator(const Tensor a, const Tensor b, Tensor y)
      : Operator(a, b, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                 std::nullopt, y) {}

  using Base::operator();

  bool capture_safe() const override { return handle_ && worker_.Matches(); }

  void operator()(const Tensor a, const Tensor b, const std::optional<Tensor> c,
                  std::optional<float> alpha, std::optional<float> beta,
                  std::optional<int> trans_a, std::optional<int> trans_b,
                  Tensor y) const override {
    worker_.Check(a, b, c, y);
    Base::operator()(a, b, c, alpha, beta, trans_a, trans_b, y);
  }

 protected:
  const void* GetAlphaPtr(const float& alpha, DataType dtype) const override {
    if (BlasUtils<Device::Type::kMoore>::GetComputeType(dtype) ==
        MUBLAS_COMPUTE_16F) {
      alpha_fp16_ = Float16::FromFloat(alpha);
      return &alpha_fp16_;
    }

    return &alpha;
  }

  const void* GetBetaPtr(const float& beta, DataType dtype) const override {
    if (BlasUtils<Device::Type::kMoore>::GetComputeType(dtype) ==
        MUBLAS_COMPUTE_16F) {
      beta_fp16_ = Float16::FromFloat(beta);
      return &beta_fp16_;
    }

    return &beta;
  }

 private:
  // Share only within a worker and device. Prepared operators own the handle.
  static std::shared_ptr<HandleType> AcquireHandle(int device) {
    static thread_local std::map<int, std::weak_ptr<HandleType>> handles;
    auto& entry = handles[device];
    if (auto handle = entry.lock()) return handle;
    mublasHandle_t raw{};
    const auto status = Backend::BlasCreate(&raw);
    if (status != 0 || !raw)
      moore::Fail("muBLAS handle creation", static_cast<int>(status));
    std::shared_ptr<HandleType> handle(raw, [device](mublasHandle_t h) {
      infini::rt::DeviceGuard guard(Device::Type::kMoore, device);
      if (!guard.active() || Backend::BlasDestroy(h) != 0)
        std::fputs("InfiniOps: failed to release muBLAS handle\n", stderr);
    });
    entry = handle;
    return handle;
  }

  mublasHandle_t GetHandle() const override { return handle_.get(); }

  const moore::GemmWorker worker_;
  std::shared_ptr<HandleType> handle_;
  mutable Float16 alpha_fp16_{};
  mutable Float16 beta_fp16_{};
};

}  // namespace infini::ops

#endif
