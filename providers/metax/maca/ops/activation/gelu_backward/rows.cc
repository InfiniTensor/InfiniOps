#include <infini/ops/contracts/gelu_backward.h>
#include <infini/ops/source_provider.h>
#include "../../../common/primary_handle.h"
#include "../../../stream_context.h"
#include "../../../training_backend.h"

#include <cstdint>

namespace {
using namespace infini::ops;
using Backend = metax_training::Backend;
using BF16 = Backend::BFloat16;

// Keep the FP32 operation order of cuda_style/gelu/backward.cuh, including
// its distinction between finite overflow in x*x and non-finite input.
template<bool Approximate>
__device__ float derivative(float x) {
  if constexpr (Approximate) {
    constexpr float c = 0.7978845608028654f;
    constexpr float k = 0.044715f;
    const float x2 = x * x;
    const float t = tanhf(c * (x + k * x * x2));
    if (isfinite(x) && isinf(x2)) return 0.5f * (1.0f + t);
    return 0.5f * (1.0f + t) +
           0.5f * x * (1.0f - t * t) * c * (1.0f + 3.0f * k * x2);
  } else {
    return 0.5f * (1.0f + erff(x * 0.7071067811865475f)) +
           x * expf(-0.5f * x * x) * 0.3989422804014327f;
  }
}

template<int N> struct alignas(N * sizeof(BF16)) Pack {
  BF16 v[N];
};

template<bool Approximate, int N>
__global__ void backward(const Pack<N> *grad, const Pack<N> *input, Pack<N> *out,
                         size_t grad_pitch, size_t input_pitch, unsigned width) {
  const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= width) return;
  const size_t row = blockIdx.y;
  const auto x = input[row * input_pitch + col];
  const auto g = grad[row * grad_pitch + col];
  Pack<N> result;
#pragma unroll
  for (int i = 0; i < N; ++i)
    result.v[i] = BF16(float(g.v[i]) * derivative<Approximate>(float(x.v[i])));
  out[row * width + col] = result;
}

struct Rows final : sdk::Implementation<contracts::GeluBackward> {
  const metax::ContextIdentity owner = metax::current_context();

  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    const auto &x = a.input;
    const auto &g = a.grad_output;
    if (x.dtype() != DataType::kBFloat16 || !a.grad_input.IsContiguous() ||
        (x.ndim() != 2 && !(x.ndim() == 3 && x.size(0) == 1)))
      return Support::No("GeluBackward rows requires BF16 matrices and dense output");
    const auto d = x.ndim() - 2;
    const auto width = x.size(d + 1);
    if (x.size(d) < 2 || x.size(d) > 65535 || !width || width > (1u << 20) ||
        x.stride(d + 1) != 1 || g.stride(d + 1) != 1 ||
        x.stride(d) < long(width) || g.stride(d) < long(width) ||
        (x.stride(d) == long(width) && g.stride(d) == long(width)))
      return Support::No("GeluBackward rows requires at least one pitched input");
    if (!metax::owns_stream(ctx) || !metax::current_context().context)
      return Support::No("GeluBackward rows requires an active MetaX stream");
    return Support::Yes();
  }

  Support binding_support(const Context &) const override {
    return owner.context && owner == metax::current_context()
               ? Support::Yes() : Support::No("GeluBackward rows changed MetaX context");
  }

  template<int N, bool Approximate>
  static void launch(const Args &a, mcStream_t stream, size_t d) {
    const unsigned width = a.input.size(d + 1) / N;
    // Small blocks reduce the partial last block for packed rows (e.g. 538
    // packs for 4304 columns). Keep larger blocks for scalar memory traffic.
    constexpr unsigned threads = N == 1 ? 256 : 64;
    const dim3 grid((width + threads - 1) / threads, a.input.size(d));
    backward<Approximate, N><<<grid, threads, 0, stream>>>(
        static_cast<const Pack<N> *>(a.grad_output.data()),
        static_cast<const Pack<N> *>(a.input.data()),
        static_cast<Pack<N> *>(const_cast<void *>(a.grad_input.data())),
        a.grad_output.stride(d) / N, a.input.stride(d) / N, width);
  }

  void execute(const Context &ctx, const Args &a, const Attrs &attrs) override {
    const auto d = a.input.ndim() - 2;
    const auto stream = static_cast<mcStream_t>(ctx.stream);
    // Offsets can change when rebinding. Every row must stay aligned.
    const auto bits = reinterpret_cast<std::uintptr_t>(a.input.data()) |
                      reinterpret_cast<std::uintptr_t>(a.grad_output.data()) |
                      reinterpret_cast<std::uintptr_t>(a.grad_input.data());
    const auto pitch = a.input.stride(d) | a.grad_output.stride(d) | a.input.size(d + 1);
    const bool packed = !(bits % alignof(Pack<8>)) && !(pitch % 8);
    Backend::check_launch();
    if (attrs.tanh_approximation) {
      if (packed) launch<8, true>(a, stream, d);
      else launch<1, true>(a, stream, d);
    } else {
      if (packed) launch<8, false>(a, stream, d);
      else launch<1, false>(a, stream, d);
    }
    Backend::check_launch();
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, Rows)
