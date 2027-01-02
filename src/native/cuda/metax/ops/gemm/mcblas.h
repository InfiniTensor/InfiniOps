#ifndef INFINI_OPS_METAX_GEMM_MCBLAS_H_
#define INFINI_OPS_METAX_GEMM_MCBLAS_H_

#include <cassert>
#include <cstddef>
#include <memory>

#include "native/cuda/metax/blas.h"
#include "native/cuda/ops/gemm/blas.h"

namespace infini::ops {

// Per-thread mcBLAS handle lease with persistent 32 MiB workspace bound once
// in constructor so mcStreamBeginCapture / mcGraph replay never rebinds.
class MetaxGemmHandle {
 public:
  static constexpr std::size_t kDefaultWorkspaceBytes = 32U * 1024U * 1024U;

  static std::shared_ptr<MetaxGemmHandle> Acquire() {
    static thread_local std::weak_ptr<MetaxGemmHandle> weak_owner;
    if (auto owner = weak_owner.lock()) {
      return owner;
    }
    auto owner = std::shared_ptr<MetaxGemmHandle>(new MetaxGemmHandle());
    weak_owner = owner;
    return owner;
  }

  ~MetaxGemmHandle() noexcept {
    if (handle_ != nullptr) {
      mcblasDestroy(handle_);
      handle_ = nullptr;
    }
    if (workspace_ != nullptr) {
      mcFree(workspace_);
      workspace_ = nullptr;
    }
  }

  mcblasHandle_t get() const noexcept { return handle_; }

 private:
  MetaxGemmHandle() {
    const auto status = mcblasCreate(&handle_);
    assert(status == 0 && handle_ != nullptr && "mcblasCreate failed");
    if (mcMalloc(&workspace_, kDefaultWorkspaceBytes) == mcSuccess &&
        workspace_ != nullptr) {
      if (mcblasSetWorkspace(handle_, workspace_, kDefaultWorkspaceBytes) !=
          0) {
        mcFree(workspace_);
        workspace_ = nullptr;
      }
    }
  }

  mcblasHandle_t handle_{nullptr};
  void* workspace_{nullptr};
};

template <>
class Operator<Gemm, Device::Type::kMetax>
    : public BlasGemm<Blas<Device::Type::kMetax>> {
 public:
  Operator(const Tensor a, const Tensor b, const std::optional<Tensor> c,
           std::optional<float> alpha, std::optional<float> beta,
           std::optional<int> trans_a, std::optional<int> trans_b, Tensor y)
      : BlasGemm<Blas<Device::Type::kMetax>>{a,    b,       c,       alpha,
                                             beta, trans_a, trans_b, y},
        handle_{MetaxGemmHandle::Acquire()} {}

  Operator(const Tensor a, const Tensor b, Tensor y)
      : Operator{a,
                 b,
                 std::nullopt,
                 std::nullopt,
                 std::nullopt,
                 std::nullopt,
                 std::nullopt,
                 y} {}

  bool capture_safe() const override { return true; }

 protected:
  mcblasHandle_t GetHandle() const override { return handle_->get(); }

 private:
  std::shared_ptr<MetaxGemmHandle> handle_;
};

}  // namespace infini::ops

#endif
