#include <infini/ops/contracts/gated_activation.h>
#include <infini/ops/contracts/gated_activation_backward.h>
#include "../common/primary_handle.h"
#include "../stream_context.h"
#include "../training_backend.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <type_traits>

namespace {
using namespace infini::ops;
using Backend = metax_training::Backend;
using BF16 = Backend::BFloat16;
using Forward = contracts::GatedActivation;
using Backward = contracts::GatedActivationBackward;

template<int N> struct alignas(N * sizeof(BF16)) Pack {
  BF16 values[N];
};

template<class T> struct Matrix {
  T *data;
  size_t pitch, step;

  __device__ T &at(size_t row, size_t col) const {
    return data[row * pitch + col * step];
  }
};

template<int N, bool Write = false>
auto view(const Tensor &t) {
  using T = std::conditional_t<Write, Pack<N>, const Pack<N>>;
  return Matrix<T>{static_cast<T *>(const_cast<void *>(t.data())),
                   size_t(t.stride(0)) / N, N == 1 ? size_t(t.stride(1)) : 1};
}

// Match the standalone MACA operators' FP32 expression order. In particular,
// SiLU forward uses the rounded reciprocal, backward uses the expf sigmoid.
template<bool Gelu, bool Grad>
__device__ void evaluate(float x, float up, float dy, BF16 &out, BF16 &dup) {
  float activated, dx;
  float da;
  if constexpr (Grad) da = float(__float2bfloat16_rn(dy * up));
  if constexpr (Gelu) {
    constexpr float k = 0.7978845608028654f, c = 0.044715f;
    // Backward consumes the standalone derivative's argument. For BF16
    // inputs its rounded activation agrees with the forward expression.
    const float x2 = x * x;
    const float t = tanhf(k * (x + (Grad ? c * x * x2 : c * x * x * x)));
    activated = 0.5f * x * (1.0f + t);
    if constexpr (Grad) {
      // A finite input may overflow its square after tanh has saturated.
      const float slope = isfinite(x) && isinf(x2) ? 0.5f * (1.0f + t)
          : 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * k * (1.0f + 3.0f * c * x2);
      dx = da * slope;
    }
  } else {
    activated = __fmul_rn(x, __frcp_rn(__fadd_rn(1.0f, __expf(-x))));
    if constexpr (Grad) {
      const float s = 1.0f / (1.0f + expf(-x));
      dx = da * s * (1.0f + x * (1.0f - s));
    }
  }
  const float a = float(__float2bfloat16_rn(activated));
  if constexpr (Grad) {
    out = __float2bfloat16_rn(dx);
    dup = __float2bfloat16_rn(dy * a);
  } else {
    out = __float2bfloat16_rn(a * up);
  }
}

// A full tile of dense SiLU packs needs neither row pitches nor a tail.
template<bool Grad>
__global__ void dense_silu(const Pack<8> *gate, const Pack<8> *up, const Pack<8> *dy,
                           Pack<8> *out, Pack<8> *dup) {
  const unsigned pack = blockIdx.x * blockDim.x + threadIdx.x;
  const auto x = gate[pack], u = up[pack];
  Pack<8> d, y, du;
  if constexpr (Grad) d = dy[pack];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    evaluate<false, Grad>(float(x.values[i]), float(u.values[i]),
                          Grad ? float(d.values[i]) : 0.f, y.values[i], du.values[i]);
  out[pack] = y;
  if constexpr (Grad) dup[pack] = du;
}

// Group short aligned rows in a block. Collapse odd-width dense matrices into
// one logical row so a non-multiple of eight costs at most seven scalar lanes.
template<bool Gelu, bool Grad, bool GroupRows = false>
__global__ void packed_gate(Matrix<const Pack<8>> gate, Matrix<const Pack<8>> up,
                            Matrix<const Pack<8>> dy, Matrix<Pack<8>> out,
                            Matrix<Pack<8>> dup, unsigned width, unsigned rows) {
  const unsigned pack = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned row = GroupRows ? blockIdx.y * blockDim.y + threadIdx.y : blockIdx.y;
  if (GroupRows && row >= rows) return;
  // Only the single flattened row can have a tail.
  if (!GroupRows && pack >= width / 8) {
    const unsigned i = pack - width / 8;
    if (i >= width % 8) return;
    const unsigned col = width - width % 8 + i;
    BF16 y, du;
    evaluate<Gelu, Grad>(float(reinterpret_cast<const BF16 *>(gate.data)[col]),
                         float(reinterpret_cast<const BF16 *>(up.data)[col]),
                         Grad ? float(reinterpret_cast<const BF16 *>(dy.data)[col]) : 0.f, y, du);
    reinterpret_cast<BF16 *>(out.data)[col] = y;
    if constexpr (Grad) reinterpret_cast<BF16 *>(dup.data)[col] = du;
    return;
  }
  const auto x = gate.data[row * gate.pitch + pack];
  const auto u = up.data[row * up.pitch + pack];
  Pack<8> d, y, du;
  if constexpr (Grad) d = dy.data[row * dy.pitch + pack];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    evaluate<Gelu, Grad>(float(x.values[i]), float(u.values[i]),
                         Grad ? float(d.values[i]) : 0.f, y.values[i], du.values[i]);
  out.data[row * out.pitch + pack] = y;
  if constexpr (Grad) dup.data[row * dup.pitch + pack] = du;
}

// Row slices may begin at different BF16 offsets. Keep each wave's
// accesses contiguous without assuming any common alignment or row pitch.
template<bool Gelu, bool Grad>
__global__ void sliced_gate(Matrix<const Pack<1>> gate, Matrix<const Pack<1>> up,
                            Matrix<const Pack<1>> dy, Matrix<Pack<1>> out,
                            Matrix<Pack<1>> dup, unsigned width) {
  const unsigned row = blockIdx.y;
  const auto *g = gate.data + row * gate.pitch;
  const auto *u = up.data + row * up.pitch;
  auto *y = out.data + row * out.pitch;
#pragma unroll
  for (unsigned i = 0; i < 2; ++i) {
    const unsigned col = (2 * blockIdx.x + i) * blockDim.x + threadIdx.x;
    if (col >= width) continue;
    BF16 value, du;
    evaluate<Gelu, Grad>(float(g[col].values[0]), float(u[col].values[0]),
                         Grad ? float(dy.data[row * dy.pitch + col].values[0]) : 0.f, value, du);
    y[col].values[0] = value;
    if constexpr (Grad) dup.data[row * dup.pitch + col].values[0] = du;
  }
}

template<bool Gelu, bool Grad>
__global__ void strided_gate(Matrix<const Pack<1>> gate, Matrix<const Pack<1>> up,
                             Matrix<const Pack<1>> dy, Matrix<Pack<1>> out,
                             Matrix<Pack<1>> dup, size_t rows, size_t width) {
  for (size_t col = blockIdx.x * blockDim.x + threadIdx.x; col < width;
       col += size_t(gridDim.x) * blockDim.x) {
    for (size_t row = blockIdx.y; row < rows; row += gridDim.y) {
      BF16 y, du;
      evaluate<Gelu, Grad>(float(gate.at(row, col).values[0]), float(up.at(row, col).values[0]),
                           Grad ? float(dy.at(row, col).values[0]) : 0.f, y, du);
      out.at(row, col).values[0] = y;
      if constexpr (Grad) dup.at(row, col).values[0] = du;
    }
  }
}

template<class Op> struct Gate final : sdk::Implementation<Op> {
  using Args = typename Op::Args;
  using Attrs = typename Op::Attrs;
  static constexpr bool grad = std::is_same_v<Op, Backward>;
  const metax::ContextIdentity owner = metax::current_context();

  static Support supports(const Context &ctx, const Args &, const Attrs &) {
    // The shared v1 contract checks mode, matrix layouts, spans and aliases.
    // Capability queries can use null placeholders for future gradients.
    if (!metax::owns_stream(ctx) || !metax::current_context().context)
      return Support::No("gated activation requires a stream in the active MetaX context");
    return Support::Yes();
  }

  Support binding_support(const Context &) const override {
    return owner.context && owner == metax::current_context()
        ? Support::Yes() : Support::No("gated activation changed MetaX context");
  }

  template<bool Gelu, int N>
  static void launch(const Args &a, mcStream_t stream, size_t rows, size_t width,
                     bool unit_stride) {
    Matrix<const Pack<N>> dy{};
    Matrix<Pack<N>> out{}, dup{};
    if constexpr (grad) {
      dy = view<N>(a.dy);
      out = view<N, true>(a.dgate);
      dup = view<N, true>(a.dup);
    } else {
      out = view<N, true>(a.y);
    }
    if constexpr (N == 8) {
      constexpr unsigned threads = 128;
      if (width <= 512 && rows > 1) {
        // Packed, unflattened rows have exactly width/8 active threads.
        const unsigned per_block = threads / (width / 8);
        const dim3 block(width / 8, per_block);
        const dim3 grid(1, (rows + per_block - 1) / per_block);
        packed_gate<Gelu, grad, true><<<grid, block, 0, stream>>>(
            view<N>(a.gate), view<N>(a.up), dy, out, dup, width, rows);
        return;
      }
      const dim3 grid((width / 8 + width % 8 + threads - 1) / threads, rows);
      packed_gate<Gelu, grad><<<grid, threads, 0, stream>>>(
          view<N>(a.gate), view<N>(a.up), dy, out, dup, width, rows);
    } else if (unit_stride && rows <= 65535 && width <= UINT32_MAX) {
      const dim3 grid((width + 255) / 256, rows);
      sliced_gate<Gelu, grad><<<grid, 128, 0, stream>>>(
          view<N>(a.gate), view<N>(a.up), dy, out, dup, width);
    } else {
      const dim3 grid(std::min<size_t>(65535, 1 + (width - 1) / 256),
                      std::min<size_t>(65535, rows));
      strided_gate<Gelu, grad><<<grid, 256, 0, stream>>>(
          view<N>(a.gate), view<N>(a.up), dy, out, dup, rows, width);
    }
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    // Rebinding can shift any slice independently, including one gradient.
    size_t rows = a.gate.size(0), width = a.gate.size(1);
    bool dense = a.gate.numel() <= UINT32_MAX;
    bool packed = true, unit_stride = true;
    Op::visit_tensors(a, [&](const char *, const Tensor &t, const char *) {
      unit_stride = unit_stride && t.stride(1) == 1;
      dense = dense && t.IsContiguous();
      packed = packed && reinterpret_cast<std::uintptr_t>(t.data()) % alignof(Pack<8>) == 0;
      if (width % 8 == 0) packed = packed && unit_stride && t.stride(0) % 8 == 0;
    });
    if (width % 8 && dense && packed) {
      width = a.gate.numel();
      rows = 1;
    } else {
      packed = packed && width % 8 == 0 && rows <= 65535 && width <= UINT32_MAX;
    }
    const auto stream = static_cast<mcStream_t>(ctx.stream);
    Backend::check_launch();
    constexpr unsigned threads = 256;
    constexpr unsigned tile = 8 * threads;
    // Narrow forward rows can favor the original 128-thread blocks.
    if (!v.act && dense && packed && width % tile == 0 && (grad || width >= 4 * tile)) {
      const unsigned blocks = a.gate.numel() / tile;
      if constexpr (grad)
        dense_silu<true><<<blocks, threads, 0, stream>>>(
            view<8>(a.gate).data, view<8>(a.up).data, view<8>(a.dy).data,
            view<8, true>(a.dgate).data, view<8, true>(a.dup).data);
      else
        dense_silu<false><<<blocks, threads, 0, stream>>>(
            view<8>(a.gate).data, view<8>(a.up).data, nullptr, view<8, true>(a.y).data, nullptr);
    } else if (v.act) {
      if (packed) launch<true, 8>(a, stream, rows, width, unit_stride);
      else launch<true, 1>(a, stream, rows, width, unit_stride);
    } else {
      if (packed) launch<false, 8>(a, stream, rows, width, unit_stride);
      else launch<false, 1>(a, stream, rows, width, unit_stride);
    }
    Backend::check_launch();
  }
};

// This package is explicitly selected as a pair. No existing activation,
// multiply, or packed-projection contract is replaced.
template<class Op>
void add_gate(sdk::Registry &registry, const char *id) {
  registry.add_primary<Op>({id, Op::hash, Gate<Op>::supports,
      [](const Context &, const typename Op::Args &, const typename Op::Attrs &) {
        return std::make_unique<Gate<Op>>();
      }, Backend::device});
}

struct metax_maca_gated_activation final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_gated_activation::publish(sdk::Registry &registry) {
  add_gate<Forward>(registry, "metax.maca.gated_activation");
  add_gate<Backward>(registry, "metax.maca.gated_activation_backward");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_gated_activation)
