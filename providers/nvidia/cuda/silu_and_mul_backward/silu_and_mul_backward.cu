#include "../common/active_stream.h"
#include <infini/ops/contracts/silu_and_mul_backward.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace {
using namespace infini::ops;
using Op = contracts::SiluAndMulBackward;
using Index = std::size_t;
constexpr unsigned threads = 256;

struct Rows {
  Index count, width, dy_stride, x_stride, dx_stride;
};

// As in gated_activation, use typed vectors only when every row is aligned.
template<class T, int N> struct alignas(sizeof(T) * N) Pack {
  T data[N];
};

template<class T, int N>
__global__ void packed_silu_grad(const T *dy, const T *x, T *dx, Rows shape) {
  using V = Pack<T, N>;
  using Real = std::conditional_t<std::is_same_v<T, double>, double, float>;
  const Index col = (Index(blockIdx.x) * blockDim.x + threadIdx.x) * N;
  if (col >= shape.width) return;
  for (Index row = blockIdx.y; row < shape.count; row += gridDim.y) {
    const auto *input = x + row * shape.x_stride + col;
    auto *out = dx + row * shape.dx_stride + col;
    const V gate = *reinterpret_cast<const V *>(input);
    const V value = *reinterpret_cast<const V *>(input + shape.width);
    const V grad = *reinterpret_cast<const V *>(dy + row * shape.dy_stride + col);
    V dg, dv;
#pragma unroll
    for (int j = 0; j < N; ++j) {
      const Real g = Real(gate.data[j]), v = Real(value.data[j]), d = Real(grad.data[j]);
      // Same derivative as cuda/silu_backward. Keep both products in
      // compute precision until writing the two packed halves.
      const Real s = Real(1) / (Real(1) + exp(-g));
      dg.data[j] = T(d * v * s * (Real(1) + g * (Real(1) - s)));
      dv.data[j] = T(d * g * s);
    }
    *reinterpret_cast<V *>(out) = dg;
    *reinterpret_cast<V *>(out + shape.width) = dv;
  }
}

Index pitch(const Tensor &t) {
  return t.ndim() == 2 ? Index(t.stride(0)) : t.size(-1);
}

struct PackedGrad final : sdk::Implementation<Op> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (!nvidia::owns_stream(ctx))
      return Support::No("packed SiLU backward needs an explicit stream on the current device");
    if (!a.grad_output.numel()) return Support::Yes();
    for (const auto *t : {&a.grad_output, &a.input, &a.grad_input}) {
      if (!t->IsContiguous() && !(t->ndim() == 2 && t->stride(1) == 1))
        return Support::No("packed SiLU backward needs dense tensors or unit-column matrices");
    }
    if (a.grad_output.size(-1) > Index(threads) * 0x7fffffffU)
      return Support::No("packed SiLU backward row exceeds the CUDA grid limit");
    return Support::Yes();
  }

  explicit PackedGrad(const Args &a) {
    if (!a.grad_output.numel()) return;
    const auto width = a.grad_output.size(-1);
    rows = {a.grad_output.numel() / width, width, pitch(a.grad_output), pitch(a.input),
            pitch(a.grad_input)};
  }

  template<class T, int N>
  void launch(cudaStream_t stream, const Args &a) const {
    const dim3 grid(unsigned(1 + (rows.width - 1) / (threads * N)),
                    unsigned(std::min<Index>(65535, rows.count)));
    packed_silu_grad<T, N><<<grid, threads, 0, stream>>>(
        static_cast<const T *>(a.grad_output.data()), static_cast<const T *>(a.input.data()),
        static_cast<T *>(const_cast<void *>(a.grad_input.data())), rows);
  }

  template<class T>
  void submit(cudaStream_t stream, const Args &a) const {
    constexpr int lanes = sizeof(T) == 8 ? 2 : 4;
    // Original metadata survives plan reuse, but offsets may change.
    bool packed = (rows.width | rows.dy_stride | rows.x_stride | rows.dx_stride) % lanes == 0;
    for (const auto *t : {&a.grad_output, &a.input, &a.grad_input})
      packed &= reinterpret_cast<std::uintptr_t>(t->data()) % alignof(Pack<T, lanes>) == 0;
    if (packed) launch<T, lanes>(stream, a);
    else launch<T, 1>(stream, a);
  }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!rows.count) return;
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    switch (a.input.dtype()) {
    case DataType::kFloat16: submit<__half>(stream, a); break;
    case DataType::kBFloat16: submit<__nv_bfloat16>(stream, a); break;
    case DataType::kFloat32: submit<float>(stream, a); break;
    case DataType::kFloat64: submit<double>(stream, a); break;
    default: throw std::invalid_argument("unsupported packed SiLU backward dtype");
    }
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }

  Rows rows{};
};

struct nvidia_cuda_silu_and_mul_backward {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_silu_and_mul_backward::publish(sdk::Registry &registry) {
  registry.add<Op>({"nvidia.cuda.silu_and_mul_backward", Op::hash, PackedGrad::supports,
      [](const Context &, const Op::Args &a, const Op::Attrs &) {
        return std::make_unique<PackedGrad>(a);
      }, Device::Type::kNvidia});
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_silu_and_mul_backward)
