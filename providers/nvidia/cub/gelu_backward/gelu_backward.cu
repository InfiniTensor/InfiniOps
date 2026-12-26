#ifdef INFINIOPS_NVIDIA_CUB_GELU_BACKWARD_ONLINE
#include <infini/ops/online.h>
#endif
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

// One aligned group per CUB item. Fall back to the scalar traversal for
// tails and for sliced views whose rebound address is not pack-aligned.
constexpr int lanes = 4;
struct alignas(lanes * sizeof(__nv_bfloat16)) Pack {
  __nv_bfloat16 values[lanes];
};

template <bool Tanh>
struct PackedDerivative {
  __device__ Pack operator()(Pack g, Pack x) const {
    Pack out;
#pragma unroll
    for (int i = 0; i < lanes; ++i)
      out.values[i] = Derivative<__nv_bfloat16, Tanh>{}(g.values[i], x.values[i]);
    return out;
  }
};

template <bool Tanh>
void packed(const Op::Args &a, cudaStream_t stream) {
  const auto inputs = ::cuda::std::make_tuple(static_cast<const Pack *>(a.grad_output.data()),
                                              static_cast<const Pack *>(a.input.data()));
  auto *dst = static_cast<Pack *>(const_cast<void *>(a.grad_input.data()));
  const auto rc = cub::DeviceTransform::Transform(
      inputs, dst, static_cast<int>(a.input.numel() / lanes), PackedDerivative<Tanh>{}, stream);
  if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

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
    case DataType::kBFloat16: {
      const auto aligned = [](const Tensor &t) {
        return reinterpret_cast<std::uintptr_t>(t.data()) % alignof(Pack) == 0;
      };
      if (a.input.numel() % lanes || !aligned(a.input) || !aligned(a.grad_output) ||
          !aligned(a.grad_input))
        return run(__nv_bfloat16{});
      if (attrs.tanh_approximation) return packed<true>(a, stream);
      return packed<false>(a, stream);
    }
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
  constexpr auto device = Device::Type::kNvidia;
  sdk::Provider<Op> candidate{"nvidia.cub.gelu_backward", Op::hash, Plan::supports,
      [](const Context &, const Op::Args &, const Op::Attrs &) {
        return std::make_unique<Plan>();
      }, device};
#ifdef INFINIOPS_NVIDIA_CUB_GELU_BACKWARD_ONLINE
  registry.add_challenger<Op>(std::move(candidate),
      [](const sdk::Registry &r, const Context &ctx, const Op::Args &a, const Op::Attrs &v,
         const std::vector<std::string> &ids) {
        // Restrict measurement to the qualified BF16 pair.
        static const std::string base = std::string("nvidia.cuda.gelu_backward:") + Op::hash;
        return a.input.dtype() == DataType::kBFloat16 && r.has_default(Op::key, device) &&
               r.default_id<Op>(device) == base && sdk::online::dispatch<Op>(r, ctx, a, v, ids);
      });
#else
  registry.add_variant<Op>(std::move(candidate));
#endif
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cub_gelu_backward)
