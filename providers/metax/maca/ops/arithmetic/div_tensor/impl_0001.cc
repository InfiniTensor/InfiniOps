#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/div_tensor.h>
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>
#include "../../../common/primary_handle.h"
#include <algorithm>
#include <cstdint>
#include <limits>

namespace {
using namespace infini::ops;
using Op = contracts::DivTensor;
constexpr auto device = Device::Type::kMetax;

constexpr unsigned threads = 256;

unsigned blocks_for(std::size_t count) {
  return static_cast<unsigned>(std::min<std::size_t>(1 + (count - 1) / threads, 65535));
}

// Read the divisor on the caller's stream. Keep true FP32 division for
// non-powers of two, subnormals, signed zeros and non-finite values.
template <bool Scalar, unsigned Width>
__global__ void divide_flat(const float *input, const float *other, float *out, std::size_t groups) {
  constexpr auto bytes = Width * sizeof(float);
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < groups; i += std::size_t(gridDim.x) * blockDim.x) {
    // Either equal-shaped operand may also be the destination.
    alignas(bytes) float x[Width], y[Width];
    __builtin_memcpy(x, __builtin_assume_aligned(input + Width * i, bytes), bytes);
    if constexpr (Scalar)
      y[0] = other[0];
    else
      __builtin_memcpy(y, __builtin_assume_aligned(other + Width * i, bytes), bytes);
#pragma unroll
    for (unsigned j = 0; j < Width; ++j)
      x[j] /= y[Scalar ? 0 : j];
    __builtin_memcpy(__builtin_assume_aligned(out + Width * i, bytes), x, bytes);
  }
}

template <bool Scalar>
void launch_flat(const float *input, const float *other, float *out, std::size_t n, mcStream_t stream) {
  // Addresses can change between calls using the same prepared plan.
  const auto addresses = reinterpret_cast<std::uintptr_t>(input) | reinterpret_cast<std::uintptr_t>(out) |
                         (Scalar ? 0 : reinterpret_cast<std::uintptr_t>(other));
  if (n % 4 == 0 && addresses % 16 == 0)
    divide_flat<Scalar, 4><<<blocks_for(n / 4), threads, 0, stream>>>(input, other, out, n / 4);
  else
    divide_flat<Scalar, 1><<<blocks_for(n), threads, 0, stream>>>(input, other, out, n);
}

void check_launch() {
  const auto status = mcPeekAtLastError();
  if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
}

struct Geometry {
  std::size_t shape[4], input_stride[4], other_stride[4];
};

__global__ void kernel(const float *input, const float *other, float *out, std::size_t n, Geometry g) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += std::size_t(gridDim.x) * blockDim.x) {
    auto rem = i;
    std::size_t a = 0, b = 0;
    for (int j = 3; j >= 0; --j) {
      auto coord = rem % g.shape[j];
      rem /= g.shape[j];
      a += coord * g.input_stride[j];
      b += coord * g.other_stride[j];
    }
    out[i] = input[a] / other[b];
  }
}

struct Impl final : sdk::Implementation<Op> {
  const metax::ContextIdentity owner = metax::current_context();

  Support binding_support(const Context &) const override {
    if (!owner.context || !(owner == metax::current_context()))
      return Support::No("MetaX DivTensor requires its preparing context");
    return Support::Yes();
  }

  static std::string provider_id() { return std::string("metax.maca.div_tensor:").append(Op::hash); }

  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    int current = -1;
    mcCtx_t active{};
    if (ctx.device.type() != device || a.input.dtype() != DataType::kFloat32 || a.out.ndim() > 4 ||
        !a.input.IsContiguous() || !a.other.IsContiguous() || !a.out.IsContiguous() ||
        a.out.numel() > std::numeric_limits<std::ptrdiff_t>::max() / sizeof(float) ||
        mcGetDevice(&current) != mcSuccess || current != ctx.device.index() ||
        mcCtxGetCurrent(&active) != mcSuccess || !active)
      return Support::No("MetaX DivTensor requires contiguous FP32 operands, broadcast rank <=4 and active device");
    if (ctx.stream) {
      mcCtx_t owner{};
      if (mcStreamGetCtx(static_cast<mcStream_t>(ctx.stream), &owner) != mcSuccess || owner != active)
        return Support::No("MetaX DivTensor requires a stream on the active context");
    }
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    const auto n = a.out.numel();
    if (!n) return;
    auto *input = static_cast<const float *>(a.input.data());
    auto *other = static_cast<const float *>(a.other.data());
    auto *out = static_cast<float *>(const_cast<void *>(a.out.data()));
    const auto stream = static_cast<mcStream_t>(ctx.stream);

    // For a validated nonempty broadcast, equal element counts exclude
    // expansion. Singleton leading dimensions do not change flat offsets.
    check_launch();
    if (a.input.numel() == n && a.other.numel() == 1)
      launch_flat<true>(input, other, out, n, stream);
    else if (a.input.numel() == n && a.other.numel() == n)
      launch_flat<false>(input, other, out, n, stream);
    else
      launch_broadcast(a, input, other, out, n, stream);
    check_launch();
  }

  static void launch_broadcast(const Args &a, const float *input, const float *other,
                               float *out, std::size_t n, mcStream_t stream) {
    Geometry g{{1, 1, 1, 1}, {0, 0, 0, 0}, {0, 0, 0, 0}};
    auto rank = a.out.ndim();
    for (std::size_t i = 0; i < rank; ++i) {
      auto j = 4 - rank + i;
      g.shape[j] = a.out.size(i);
      auto ip = rank - a.input.ndim(), op = rank - a.other.ndim();
      if (i >= ip && a.input.size(i - ip) != 1) g.input_stride[j] = a.input.stride(i - ip);
      if (i >= op && a.other.size(i - op) != 1) g.other_stride[j] = a.other.stride(i - op);
    }
    kernel<<<blocks_for(n), threads, 0, stream>>>(input, other, out, n, g);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Impl)
