#include <infini/ops/contracts/gelu_backward.h>
#include "../../cuda/common/checked_context.cuh"

#include <cub/device/device_transform.cuh>
#include <cub/version.cuh>
#include <cuda/std/tuple>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <memory>
#include <stdexcept>

static_assert(CUB_VERSION == 200802, "GeluBackward was qualified with CUB 2.8.2");

namespace {
using namespace infini::ops;
using Op = contracts::GeluBackward;

// Preserve the FP32 expression order in common/cuda_style/gelu/backward.cuh.
// In particular a finite BF16 can overflow its FP32 square. ATen 2.11 tanh
// produces NaN for that case, whereas the contract needs a saturated result.
template <typename T, bool Tanh>
struct Derivative {
  __device__ T operator()(T grad, T input) const {
    const float x = float(input);
    float derivative;
    if constexpr (Tanh) {
      constexpr float scale = 0.7978845608028654f, k = 0.044715f;
      const float x2 = x * x;
      const float t = tanhf(scale * (x + k * x * x2));
      derivative = 0.5f * (1.0f + t);
      if (!(isfinite(x) && isinf(x2)))
        derivative += 0.5f * x * (1.0f - t * t) * scale * (1.0f + 3.0f * k * x2);
    } else {
      constexpr float inv_sqrt_2 = 0.7071067811865475f;
      constexpr float inv_sqrt_2pi = 0.3989422804014327f;
      derivative = 0.5f * (1.0f + erff(x * inv_sqrt_2)) +
                   x * expf(-0.5f * x * x) * inv_sqrt_2pi;
    }
    return T(float(grad) * derivative);
  }
};

template <typename T, bool Tanh>
void transform(const Op::Args &a, cudaStream_t stream) {
  const auto inputs = ::cuda::std::make_tuple(static_cast<const T *>(a.grad_output.data()),
                                            static_cast<const T *>(a.input.data()));
  auto *dst = static_cast<T *>(const_cast<void *>(a.grad_input.data()));
  const auto rc = cub::DeviceTransform::Transform(
      inputs, dst, static_cast<int>(a.input.numel()), Derivative<T, Tanh>{}, stream);
  if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

struct Plan final : sdk::Implementation<Op> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (!a.input.IsContiguous() || !a.grad_output.IsContiguous() ||
        !a.grad_input.IsContiguous() || a.input.numel() > INT32_MAX)
      return Support::No("CUB GeluBackward requires contiguous tensors and int32 indexing");
    CUcontext owner = nullptr;
    return nvidia::checked_context(ctx, owner);
  }

  void execute(const Context &ctx, const Args &a, const Attrs &attrs) override {
    if (!a.input.numel()) return;
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    const auto run = [&](auto value) {
      using T = decltype(value);
      if (attrs.tanh_approximation) transform<T, true>(a, stream);
      else transform<T, false>(a, stream);
    };
    switch (a.input.dtype()) {
    case DataType::kBFloat16: return run(__nv_bfloat16{});
    case DataType::kFloat16: return run(__half{});
    case DataType::kFloat32: return run(float{});
    default: throw std::invalid_argument("unsupported GeluBackward dtype");
    }
  }
};

struct nvidia_cub_gelu_backward {
  static void publish(sdk::Registry &);
};

void nvidia_cub_gelu_backward::publish(sdk::Registry &registry) {
  registry.add_variant<Op>({"nvidia.cub.gelu_backward", Op::hash, Plan::supports,
      [](const Context &, const Op::Args &, const Op::Attrs &) {
        return std::make_unique<Plan>();
      }, Device::Type::kNvidia});
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cub_gelu_backward)
