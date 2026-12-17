#ifndef INFINI_OPS_HYGON_FUSED_ADD_RMS_NORM_KERNEL_H_
#define INFINI_OPS_HYGON_FUSED_ADD_RMS_NORM_KERNEL_H_

#include <cstdint>
#include <type_traits>

#include "native/cuda/hygon/ops/fused_add_rms_norm/kernel.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "native/cuda/ops/fused_add_rms_norm/kernel.h"

namespace infini::ops {

namespace hygon_fused_rms_detail {

template <int threads>
void Launch(Pack* x, int64_t xs, Pack* r, int64_t rs, const Pack* w, int n,
            size_t rows, float eps, cudaStream_t stream) {
  auto launch = [&](auto tag) {
    constexpr int packs = decltype(tag)::value;
    if (n == threads * packs) {
      FusedAddRmsNormVec<threads, packs, true>
          <<<rows, threads, 0, stream>>>(x, xs, r, rs, w, n, eps);
    } else {
      FusedAddRmsNormVec<threads, packs, false>
          <<<rows, threads, 0, stream>>>(x, xs, r, rs, w, n, eps);
    }
  };
  if (n <= threads)
    launch(std::integral_constant<int, 1>{});
  else if (n <= threads * 2)
    launch(std::integral_constant<int, 2>{});
  else if (n <= threads * 4)
    launch(std::integral_constant<int, 4>{});
  else
    launch(std::integral_constant<int, 8>{});
}

}  // namespace hygon_fused_rms_detail

template <>
class Operator<FusedAddRmsNorm, Device::Type::kHygon>
    : public CudaFusedAddRmsNorm<Runtime<Device::Type::kHygon>> {
 public:
  bool capture_safe() const override { return true; }

  using Base = CudaFusedAddRmsNorm<Runtime<Device::Type::kHygon>>;
  using Base::Base;

  void operator()(Tensor input, Tensor residual,
                  const std::optional<Tensor> weight,
                  float eps) const override {
    using namespace hygon_fused_rms_detail;
    if (!num_tokens_) return;
    const bool large_batch = num_tokens_ >= 2048;
    if (input.dtype() == DataType::kBFloat16 && dim_ % 8 == 0 &&
        dim_ >= (large_batch ? 256 : 512) && dim_ <= 32768) {
      auto x = static_cast<Pack*>(input.data());
      auto r = static_cast<Pack*>(residual.data());
      auto w = weight ? static_cast<const Pack*>(weight->data()) : nullptr;
      const auto xs = input.stride(-2), rs = residual.stride(-2);
      const auto addresses = reinterpret_cast<uintptr_t>(x) |
                             reinterpret_cast<uintptr_t>(r) |
                             reinterpret_cast<uintptr_t>(w);
      if (addresses % alignof(Pack) == 0 && xs % 8 == 0 && rs % 8 == 0) {
        auto stream = static_cast<cudaStream_t>(stream_);
        const int n = static_cast<int>(dim_ / 8);
        // Fit short rows in one vector per thread. For large batches a
        // narrower block can amortize the row reduction over several packs.
        if ((!large_batch && n <= 128) || (large_batch && dim_ == 4096)) {
          Launch<128>(x, xs / 8, r, rs / 8, w, n, num_tokens_, epsilon_,
                      stream);
          return;
        }
        const int max_threads = QueryMaxThreadsPerBlock();
        if (max_threads >= 256 &&
            (n <= 256 || (large_batch && n > 1024 && n <= 2048))) {
          Launch<256>(x, xs / 8, r, rs / 8, w, n, num_tokens_, epsilon_,
                      stream);
          return;
        }
        if (max_threads >= 512) {
          Launch<512>(x, xs / 8, r, rs / 8, w, n, num_tokens_, epsilon_,
                      stream);
          return;
        }
      }
    }
    Base::operator()(input, residual, weight, eps);
  }
};

}  // namespace infini::ops

#endif
