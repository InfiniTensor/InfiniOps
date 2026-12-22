#ifndef INFINI_OPS_HYGON_GEMM_CUBLAS_H_
#define INFINI_OPS_HYGON_GEMM_CUBLAS_H_

#include <cstdint>
#include <cstdlib>
#include <limits>

#include "decode_blas_plan.h"
#include "dsv4_stable_gate.cuh"
#include "native/cuda/hygon/blas.h"
#include "native/cuda/ops/gemm/blas.h"
#include "small_blas_plan.h"

namespace infini::ops {

template <>
class Operator<Gemm, Device::Type::kHygon>
    : public BlasGemm<Blas<Device::Type::kHygon>> {
 public:
  using Base = BlasGemm<Blas<Device::Type::kHygon>>;
  Operator(Tensor a, Tensor b, const std::optional<Tensor> c,
           std::optional<float> alpha, std::optional<float> beta,
           std::optional<int> trans_a, std::optional<int> trans_b, Tensor y)
      : Base(a, b, c, alpha, beta, trans_a, trans_b, y),
        small_plan_(a, b, y),
        decode_plan_(a, b, y) {
    // Make runs before stream capture; initialize the rank's BLAS handle here.
    (void)this->GetHandle();
  }
  Operator(Tensor a, Tensor b, Tensor y)
      : Operator(a, b, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                 std::nullopt, y) {}
  bool capture_safe() const override { return true; }
  using Base::operator();

  void operator()(Tensor a, Tensor b, const std::optional<Tensor> c,
                  std::optional<float> alpha, std::optional<float> beta,
                  std::optional<int> trans_a, std::optional<int> trans_b,
                  Tensor y) const override {
    const char* mode = std::getenv("INFINIOPS_DSV4_STABLE_GATE");
    const bool plain_projection =
        !c && !trans_a.value_or(trans_a_) && !trans_b.value_or(trans_b_);
    if (mode && mode[0] == '1' && mode[1] == '\0' && plain_projection &&
        projection_layout(a, b, y, hygon_stable_gate::kN) &&
        y.size(0) >= 1024 && y.size(0) <= std::numeric_limits<int>::max()) {
      using namespace hygon_stable_gate;
      const auto rows = y.size(0);
      const dim3 tiles((rows + kTile - 1) / kTile, kN / kTile);
      project<><<<tiles, kWave, 0, static_cast<cudaStream_t>(stream_)>>>(
          static_cast<const __nv_bfloat16*>(a.data()),
          static_cast<const __nv_bfloat16*>(b.data()),
          static_cast<float*>(y.data()), rows, alpha.value_or(alpha_));
      if (cudaGetLastError() != cudaSuccess)
        throw std::runtime_error(
            "launching Hygon DeepSeek V4 stable MoE gate failed");
      return;
    }
    if (plain_projection && y.ndim() == 2 && y.size(0) >= 24 &&
        y.size(0) <= 32 && wide_projection_enabled(y.size(1)) &&
        projection_layout(a, b, y, y.size(1))) {
      using namespace hygon_stable_gate;
      const auto columns = y.size(1);
      const bool pair_rows = columns >= 1024;
      const auto kernel = columns == 256    ? project<256>
                          : columns == 512  ? project<512>
                          : columns == 1024 ? project<1024, 2>
                                            : project<2048, 2>;
      const auto rows = y.size(0);
      const auto row_tile = pair_rows ? 2 * kTile : kTile;
      const dim3 tiles((rows + row_tile - 1) / row_tile, columns / kTile);
      kernel<<<tiles, kWave, 0, static_cast<cudaStream_t>(stream_)>>>(
          static_cast<const __nv_bfloat16*>(a.data()),
          static_cast<const __nv_bfloat16*>(b.data()),
          static_cast<float*>(y.data()), rows, alpha.value_or(alpha_));
      if (cudaGetLastError() != cudaSuccess)
        throw std::runtime_error(
            "launching Hygon DeepSeek V4 wide BF16 projection failed");
      return;
    }
    if (plain_projection && alpha.value_or(alpha_) == 1.0f &&
        decode_plan_.run(a, b, y, stream_))
      return;
    if (!c && !trans_a.value_or(trans_a_) && !trans_b.value_or(trans_b_) &&
        alpha.value_or(alpha_) == 1.0f && small_plan_.run(a, b, y, stream_))
      return;
    Base::operator()(a, b, c, alpha, beta, trans_a, trans_b, y);
  }

 private:
  hygon_small_plan::Plan small_plan_;
  hygon_decode_plan::Plan decode_plan_;
  static bool overlaps(const void* lhs, size_t lhs_bytes, const void* rhs,
                       size_t rhs_bytes) {
    const auto first = reinterpret_cast<uintptr_t>(lhs);
    const auto second = reinterpret_cast<uintptr_t>(rhs);
    return first <= second ? second - first < lhs_bytes
                           : first - second < rhs_bytes;
  }

  static bool wide_projection_enabled(size_t columns) {
    const auto enabled = [](const char* name) {
      const char* mode = std::getenv(name);
      return mode && mode[0] == '1' && mode[1] == '\0';
    };
    static const bool gate = enabled("INFINIOPS_DSV4_WIDE_MOE_GATE");
    static const bool compressor =
        enabled("INFINIOPS_DSV4_WIDE_COMPRESSOR_GEMM");
    return columns == 256 ? gate
                          : compressor && (columns == 512 || columns == 1024 ||
                                           columns == 2048);
  }

  static bool projection_layout(const Tensor& a, const Tensor& b,
                                const Tensor& y, size_t cols) {
    if (a.ndim() != 2 || b.ndim() != 2 || y.ndim() != 2 ||
        a.dtype() != DataType::kBFloat16 || b.dtype() != DataType::kBFloat16 ||
        y.dtype() != DataType::kFloat32 || a.size(1) != hygon_stable_gate::kK ||
        b.size(0) != hygon_stable_gate::kK || b.size(1) != cols ||
        a.size(0) != y.size(0) || y.size(1) != cols ||
        a.stride(0) != hygon_stable_gate::kK || a.stride(1) != 1 ||
        b.stride(0) != 1 || b.stride(1) != hygon_stable_gate::kK ||
        y.stride(0) != cols || y.stride(1) != 1) {
      return false;
    }
    const auto output_bytes = y.numel() * sizeof(float);
    return !overlaps(y.data(), output_bytes, a.data(),
                     a.numel() * sizeof(uint16_t)) &&
           !overlaps(y.data(), output_bytes, b.data(),
                     b.numel() * sizeof(uint16_t));
  }
};

}  // namespace infini::ops

#endif
