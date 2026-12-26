#include <infini/ops/contracts/rms_norm_residual_fp32.h>
#include "../../cuda/plan_metadata.h"
#include <cuda_runtime.h>
#include <residual.cuh>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace {
using namespace infini::ops;
using Op = contracts::RmsNormResidualFp32;
using BF = __nv_bfloat16;
constexpr auto device = Device::Type::kNvidia;

void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// The public rule validates layouts, storage spans and disjoint writes.
// FlashInfer uses uint32 row products and keeps a full FP32 row in shared memory.
template<bool Separate>
Support supports(const Context &ctx, const Op::Args &a, const Op::Attrs &) {
  const auto stream = static_cast<cudaStream_t>(ctx.stream);
  int ordinal = -1;
  if (ctx.device.type() != device || !stream || stream == cudaStreamLegacy ||
      stream == cudaStreamPerThread || !nvidia::PlanMetadata::accepts(stream) ||
      cudaGetDevice(&ordinal) != cudaSuccess || ordinal != ctx.device.index())
    return Support::No("FlashInfer needs an explicit stream on the active NVIDIA device");
  const auto type = a.input.dtype();
  const bool mixed = Separate && type == DataType::kBFloat16;
  if (a.post_residual || a.weight.dtype() != type ||
      (a.residual.dtype() != type && !(mixed && a.residual.dtype() == DataType::kFloat32)) ||
      (a.residual_out.dtype() != type && !mixed))
    return Support::No("unsupported FlashInfer residual or weight storage");
  if (a.input.size(1) > 8192 || a.input.size(0) > INT32_MAX || a.input.numel() > UINT32_MAX)
    return Support::No("FlashInfer row or index bound exceeded");
  return Support::Yes();
}

template<class T> T *ptr(const Tensor &t) {
  return static_cast<T *>(const_cast<void *>(t.data()));
}

template<bool Separate>
struct FlashResidual final : sdk::Implementation<Op> {
  nvidia::PlanMetadata owner;
  Support binding_support(const Context &ctx) const override {
    if (!owner.compatible(static_cast<cudaStream_t>(ctx.stream)))
      return Support::No("FlashInfer plan belongs to another CUDA context");
    return Support::Yes();
  }
  bool capture_safe() const override { return true; }

  template<unsigned V, class T, class R, class S>
  static void submit(cudaStream_t stream, const Args &a, float eps) {
    const uint32_t width = a.input.size(1);
    const unsigned warps = std::min(32u, (width / V + 31u) / 32u);
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(a.input.size(0));
    config.blockDim = dim3(32, warps);
    const auto padding = (warps + 3u) / 4u * 4u;
    // The eight-lane specialization covers every permitted width in one
    // round. Only the warp reduction then needs shared memory.
    constexpr bool keep_registers = Separate && V == 8;
    config.dynamicSmemBytes = (padding + (keep_registers ? 0u : width)) * sizeof(float);
    config.stream = stream;
    auto *y = ptr<T>(a.out);
    auto *saved = ptr<S>(a.residual_out);
    auto *w = ptr<T>(a.weight);
    if constexpr (Separate) {
      check(cudaLaunchKernelEx(&config, flashinfer::norm::InfiniOutFusedAddRMSNormKernel<V, T, R, S>,
          ptr<T>(a.input), ptr<R>(a.residual), y, saved, w, width, width, width, 0.f, eps));
    } else {
      // The stock ABI is destructive. Copy only into the two disjoint
      // outputs, never into input storage, even for identical read views.
      const auto bytes = a.input.numel() * sizeof(T);
      check(cudaMemcpyAsync(y, a.input.data(), bytes, cudaMemcpyDeviceToDevice, stream));
      check(cudaMemcpyAsync(saved, a.residual.data(), bytes, cudaMemcpyDeviceToDevice, stream));
      check(cudaLaunchKernelEx(&config, flashinfer::norm::FusedAddRMSNormKernel<V, T>,
          y, saved, w, width, width, width, 0.f, eps));
    }
  }

  template<class T, class R = T, class S = T>
  static void run(cudaStream_t stream, const Args &a, float eps) {
    // Re-evaluate alignment after every rebind, including the weight.
    constexpr unsigned lanes = 16 / sizeof(T);
    uintptr_t addresses = 0;
    for (const auto *t : {&a.input, &a.residual, &a.weight, &a.out, &a.residual_out})
      addresses |= reinterpret_cast<uintptr_t>(t->data());
    if (addresses % 16 || a.input.size(1) % lanes)
      submit<1, T, R, S>(stream, a, eps);
    else
      submit<lanes, T, R, S>(stream, a, eps);
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.input.size(0)) return;
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    const auto eps = static_cast<float>(v.eps);
    nvidia::PlanMetadata::check_launch();
    if (a.input.dtype() == DataType::kFloat32) return run<float>(stream, a, eps);
    if (a.input.dtype() == DataType::kFloat16) return run<half>(stream, a, eps);
    if constexpr (Separate) {
      if (a.residual.dtype() == DataType::kFloat32) {
        if (a.residual_out.dtype() == DataType::kFloat32)
          return run<BF, float, float>(stream, a, eps);
        return run<BF, float>(stream, a, eps);
      }
      if (a.residual_out.dtype() == DataType::kFloat32)
        return run<BF, BF, float>(stream, a, eps);
    }
    run<BF>(stream, a, eps);
  }
};

struct nvidia_flashinfer_rms_norm_residual_fp32 {
  static void publish(sdk::Registry &registry);
};

void nvidia_flashinfer_rms_norm_residual_fp32::publish(sdk::Registry &registry) {
  registry.add_variant<Op>({"nvidia.flashinfer.rms_norm_residual_fp32", Op::hash, supports<false>,
    [](const Context &, const Op::Args &, const Op::Attrs &) {
      return std::make_unique<FlashResidual<false>>();
    }, device});
  registry.add_variant<Op>({"nvidia.flashinfer.rms_norm_residual_fp32.out", Op::hash, supports<true>,
    [](const Context &, const Op::Args &, const Op::Attrs &) {
      return std::make_unique<FlashResidual<true>>();
    }, device});
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_flashinfer_rms_norm_residual_fp32)
