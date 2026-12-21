#pragma once
#include "base/moe_fused_dense.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/hygon/blas.h"
#include "native/cuda/hygon/ops/moe_fused_dense/routed.cuh"
#ifdef WITH_HYGON_TRITON_MOE
#include "triton/hygon/driver.h"
#endif

namespace infini::ops {
class HygonRoutedMoe : public MoeFusedDense {
  using RT = Runtime<Device::Type::kHygon>;
  static size_t aligned(size_t n) { return (n + 255) & ~size_t(255); }
  // Sparse decode batches should pay for routes, not previously allocated
  // prefill capacity. Use individual GEMVs until tiles are sufficiently full.
  bool use_routes() const {
    const size_t pairs = metadata_[5].numel();
    return pairs <= 65535 && (pairs + 3) / 4 <= metadata_[2].size(0);
  }
  size_t batch_count() const {
    // Storage may still be sized for an earlier, much larger prefill.
    const size_t pairs = metadata_[5].numel(), e = metadata_[2].size(0);
    return (pairs + std::min(pairs, e) * (block_size_ - 1)) / block_size_;
  }
#ifdef WITH_HYGON_TRITON_MOE
  bool use_grouped() const {
    return metadata_[1].dtype() == DataType::kBFloat16 && !bias1_ && !bias2_ &&
           (block_size_ == 16 || block_size_ == 32 || block_size_ == 64) &&
           metadata_[1].size(1) % 64 == 0 && metadata_[3].size(2) % 32 == 0 &&
           batch_count() <= 65535;
  }
#endif
  static void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("Hygon MoE batched GEMM failed: " +
                               std::to_string(status));
  }
  struct Handle {
    cublasHandle_t handle;
    Handle() { check(cublasCreate(&handle)); }
    ~Handle() { cublasDestroy(handle); }
  };

 protected:
  mutable CudaDeviceBuffer<RT> fallback_;

  bool has_fast_route() const {
    if (use_routes()) return true;
#ifdef WITH_HYGON_TRITON_MOE
    return use_grouped();
#else
    return false;
#endif
  }

 public:
  using MoeFusedDense::MoeFusedDense;
  bool capture_safe() const override {
    if (use_routes()) return true;
#ifdef WITH_HYGON_TRITON_MOE
    // The eager warmup must have loaded this tile on the owner device
    // and thread. Never load HIP modules or create BLAS handles in capture.
    return use_grouped() && hygon_moe::RoutedGemmReady(block_size_);
#else
    return false;
#endif
  }

  size_t workspace_size_in_bytes() const override {
    const size_t pairs = metadata_[5].numel(), h = metadata_[1].size(1),
                 d = metadata_[3].size(2);
    if (use_routes())
      return aligned(pairs * sizeof(int)) + aligned(pairs * d * 2) +
             aligned(pairs * h * 2);
    const size_t blocks = batch_count(), rows = blocks * block_size_;
#ifdef WITH_HYGON_TRITON_MOE
    if (use_grouped())
      return aligned(pairs * d * 4) + aligned(pairs * d * 2) +
             aligned(pairs * h * 2);
#endif
    return aligned(blocks * 6 * sizeof(void*)) + aligned(pairs * sizeof(int)) +
           2 * aligned(rows * h * 2) + aligned(rows * d * 4) +
           aligned(rows * d * 2);
  }
  void operator()(Tensor out, const Tensor x, const Tensor w13, const Tensor w2,
                  const Tensor weights, const Tensor ids, const Tensor sorted,
                  const Tensor experts, const Tensor total, size_t tile,
                  const std::optional<Tensor> bias1,
                  const std::optional<Tensor> bias2) const override {
    Invocation(out, x, w13, w2, weights, ids, sorted, experts, total, tile,
               bias1, bias2);
    const int t = x.size(0), h = x.size(1), d = w2.size(2), k = ids.size(1);
    const auto needed = workspace_size_in_bytes();
    auto* p = workspace_ && workspace_size_in_bytes_ >= needed
                  ? static_cast<std::byte*>(workspace_)
                  : fallback_.Allocate(needed);
    auto take = [&](size_t n) {
      auto* addr = p;
      p += aligned(n);
      return addr;
    };
    auto stream = static_cast<cudaStream_t>(stream_);
    const dim3 combine_grid(t, std::min(65535, 1 + (h - 1) / 256));
    auto ex = static_cast<const int*>(experts.data()),
         ct = static_cast<const int*>(total.data());
    if (use_routes()) {
      const size_t rows = ids.numel();
      auto route_expert = reinterpret_cast<int*>(take(rows * sizeof(int)));
      auto run_direct = [&](auto sample) {
        using T = decltype(sample);
        auto act = reinterpret_cast<T*>(take(rows * d * sizeof(T)));
        auto down = reinterpret_cast<T*>(take(rows * h * sizeof(T)));
        if (cudaMemsetAsync(route_expert, 0xff, rows * sizeof(int), stream) !=
            cudaSuccess)
          throw std::runtime_error("Hygon MoE route initialization failed");
        hygon_moe::MapRoutes<<<(sorted.numel() + 255) / 256, 256, 0, stream>>>(
            static_cast<const int*>(sorted.data()), ex, ct, sorted.numel(),
            experts.numel(), tile, rows, w13.size(0), route_expert);
        // The native 16-row kernel rounds the activation, not its inputs.
        const bool round_gate = tile != 16 || bias1 || bias2;
        hygon_moe::RouteMatvec<T, true>
            <<<dim3((d + 7) / 8, rows), 256, 0, stream>>>(
                static_cast<const T*>(x.data()),
                static_cast<const T*>(w13.data()),
                bias1 ? static_cast<const T*>(bias1->data()) : nullptr,
                route_expert, k, h, d, act, round_gate);
        hygon_moe::RouteMatvec<T, false>
            <<<dim3((h + 15) / 16, rows), 256, 0, stream>>>(
                act, static_cast<const T*>(w2.data()),
                bias2 ? static_cast<const T*>(bias2->data()) : nullptr,
                route_expert, 1, d, h, down, true);
        hygon_moe::Combine<<<combine_grid, 256, 0, stream>>>(
            static_cast<T*>(out.data()), down, static_cast<const T*>(nullptr),
            static_cast<const float*>(weights.data()), nullptr, route_expert, k,
            h, 1);
        if (cudaGetLastError() != cudaSuccess)
          throw std::runtime_error("Hygon MoE sparse decode launch failed");
        return;
      };
      if (x.dtype() == DataType::kBFloat16)
        run_direct(__nv_bfloat16{});
      else
        run_direct(half{});
      return;
    }
    const size_t blocks = batch_count(), rows = blocks * tile;
#ifdef WITH_HYGON_TRITON_MOE
    if (use_grouped()) {
      using T = __nv_bfloat16;
      const int pairs = ids.numel();
      auto* gate = reinterpret_cast<T*>(take(size_t(pairs) * d * 4));
      auto* act = reinterpret_cast<T*>(take(size_t(pairs) * d * 2));
      auto* down = reinterpret_cast<T*>(take(size_t(pairs) * h * 2));
      auto gemm = [&](const void* input, const void* w, T* output, int divisor,
                      int n, int inner) {
        hygon_moe::RoutedGemm(
            input, w, output, static_cast<const int*>(sorted.data()), ex, ct,
            pairs, w13.size(0), divisor, n, inner, tile, blocks, stream);
      };
      gemm(x.data(), w13.data(), gate, k, 2 * d, h);
      hygon_moe::Activate<T><<<pairs, 256, 0, stream>>>(
          gate, nullptr, act, d, tile, ex, ct, experts.numel(), w13.size(0));
      // A dropped or nonlocal route has no down projection.
      if (cudaMemsetAsync(down, 0, size_t(pairs) * h * 2, stream) !=
          cudaSuccess)
        throw std::runtime_error("Hygon MoE down initialization failed");
      gemm(act, w2.data(), down, 1, h, d);
      hygon_moe::Combine<T><<<combine_grid, 256, 0, stream>>>(
          static_cast<T*>(out.data()), down, nullptr,
          static_cast<const float*>(weights.data()), nullptr, ex, k, h, tile);
      if (cudaGetLastError() != cudaSuccess)
        throw std::runtime_error("Hygon grouped MoE launch failed");
      return;
    }
#endif
    auto ptrs = reinterpret_cast<void**>(take(blocks * 6 * sizeof(void*)));
    auto inv = reinterpret_cast<int*>(take(ids.numel() * sizeof(int)));
    if (cudaMemsetAsync(inv, 0xff, ids.numel() * sizeof(int), stream) !=
        cudaSuccess)
      throw std::runtime_error("Hygon MoE inverse-map initialization failed");
    thread_local Handle blas;
    check(cublasSetStream(blas.handle, stream));
    const auto dtype =
        x.dtype() == DataType::kBFloat16 ? CUDA_R_16BF : CUDA_R_16F;
    auto gemm = [&](int offset, int n, int inner) {
      float one = 1.f, zero = 0.f;
      check(cublasGemmBatchedEx(
          blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, n, tile, inner, &one,
          ptrs + offset * blocks, dtype, inner, ptrs + (offset + 1) * blocks,
          dtype, inner, &zero, ptrs + (offset + 2) * blocks, dtype, n, blocks,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    };
    auto run = [&](auto sample) {
      using T = decltype(sample);
      auto packed = reinterpret_cast<T*>(take(rows * h * sizeof(T)));
      auto gate = reinterpret_cast<T*>(take(rows * 2 * d * sizeof(T)));
      auto act = reinterpret_cast<T*>(take(rows * d * sizeof(T)));
      auto down = reinterpret_cast<T*>(take(rows * h * sizeof(T)));
      hygon_moe::Prepare<<<rows, 256, 0, stream>>>(
          static_cast<const T*>(x.data()), static_cast<const T*>(w13.data()),
          static_cast<const T*>(w2.data()),
          static_cast<const int*>(sorted.data()), ex, ct, ids.numel(), k, h, d,
          w13.size(0), tile, sorted.numel(), experts.numel(), inv, packed, gate,
          act, down, ptrs, blocks);
      gemm(0, 2 * d, h);
      hygon_moe::Activate<<<rows, 256, 0, stream>>>(
          gate, bias1 ? static_cast<const T*>(bias1->data()) : nullptr, act, d,
          tile, ex, ct, experts.numel(), w13.size(0));
      gemm(3, h, d);
      hygon_moe::Combine<<<combine_grid, 256, 0, stream>>>(
          static_cast<T*>(out.data()), down,
          bias2 ? static_cast<const T*>(bias2->data()) : nullptr,
          static_cast<const float*>(weights.data()), inv, ex, k, h, tile);
      if (cudaGetLastError() != cudaSuccess)
        throw std::runtime_error("Hygon MoE kernel launch failed");
    };
    if (x.dtype() == DataType::kBFloat16)
      run(__nv_bfloat16{});
    else
      run(half{});
  }
};
}  // namespace infini::ops
