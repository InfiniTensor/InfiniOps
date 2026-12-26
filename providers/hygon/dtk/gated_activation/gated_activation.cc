#include "factors.cuh"
#include "../training_backend.h"
#include "../../../common/workspace.h"
#include <infini/ops/contracts/gated_activation.h>
#include <infini/ops/contracts/gated_activation_backward.h>
#include <cstdint>
#include <type_traits>

extern "C" int hipStreamGetDevice(void *, int *);

namespace {
using namespace infini::ops;
using namespace gate_math;
using Backend = hygon_training::Backend;
using BF = Backend::BFloat16;
using Forward = contracts::GatedActivation;
using Backward = contracts::GatedActivationBackward;

#ifdef INFINIOPS_HYGON_GATE_FIXED_FACTORS
// Read-only module data has no stream-specific initialization or lifetime.
#include <infiniops_hygon_gate_table.inc>
constexpr bool fixed_factors = true;
#else
constexpr bool fixed_factors = false;
#endif

template<unsigned N> struct alignas(N * sizeof(BF)) Pack {
  BF lane[N];
};

struct Matrix {
  BF *base{};
  std::size_t pitch{}, step{};
  Matrix() = default;
  explicit Matrix(const Tensor &t) : base(static_cast<BF *>(const_cast<void *>(t.data()))),
      pitch(t.stride(0)), step(t.stride(1)) {}

  template<unsigned N>
  __device__ Pack<N> &at(unsigned row, unsigned col) const {
    if constexpr (N > 1)
      return reinterpret_cast<Pack<N> *>(base + row * pitch)[col];
    else
      return *reinterpret_cast<Pack<N> *>(base + row * pitch + col * step);
  }
};

template<bool Gelu, bool Grad>
__device__ BF evaluate(float2 f, float x, float up, float d, BF &du) {
  const float staged = float(BF(Gelu ? (0.5f * x) * f.x : __fmul_rn(x, f.x)));
  if constexpr (!Grad) return BF(staged * up);
  du = BF(d * staged);
  const float da = float(BF(d * up));
  if constexpr (Gelu) return BF(da * f.y);
  // Preserve standalone SiLU backward's intermediate FP32 product.
  // Contracting the addition into an FMA can change subnormal BF16 gradients.
  // DTK can fuse even __fmul_rn followed by __fadd_rn. A register
  // constraint keeps the rounded product live without spilling to memory.
  float product = x * (1.f - f.y);
  asm volatile("" : "+v"(product));
  return BF(da * f.y * (1.f + product));
}

template<bool Gelu, bool Grad, unsigned N>
__global__ void gated(Matrix gate, Matrix up, Matrix dy, Matrix out, Matrix dup, unsigned width) {
  const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= width) return;
  const unsigned row = blockIdx.y;
  const auto g = gate.at<N>(row, col), u = up.at<N>(row, col);
  Pack<N> d, y, du;
  if constexpr (Grad) d = dy.at<N>(row, col);
#pragma unroll
  for (unsigned i = 0; i < N; ++i) {
    const float x = float(g.lane[i]);
    const float v = float(u.lane[i]);
    const float grad = Grad ? float(d.lane[i]) : 0.f;
    y.lane[i] = evaluate<Gelu, Grad>(factors<Gelu, Grad>(x), x, v, grad, du.lane[i]);
  }
  out.at<N>(row, col) = y;
  if constexpr (Grad) dup.at<N>(row, col) = du;
}

// |x| <= 2^-26 has the same FP32 factors as the endpoint. At the
// upper endpoints tanh or sigmoid has saturated for all finite inputs.
// Every NaN and infinity retains a separate index, including its sign.
template<bool Gelu> __device__ unsigned key(BF x) {
  std::uint16_t bits;
  __builtin_memcpy(&bits, &x, sizeof(bits));
  const unsigned mag = bits & 0x7fff;
  const unsigned slot = mag >= inf ? per_sign<Gelu> - 128 + mag - inf :
      min(max(mag, tiny), limit<Gelu>) - tiny;
  return (bits >> 15) * per_sign<Gelu> + slot;
}

template<bool Gelu, bool Grad, unsigned N>
__global__ void apply(const Pack<N> *gate, const Pack<N> *up, const Pack<N> *dy,
                      Pack<N> *out, Pack<N> *dup, const Entry<Grad> *table, unsigned packs) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= packs) return;
  const auto g = gate[i], u = up[i];
  Pack<N> d, y, du;
  if constexpr (Grad) d = dy[i];
#pragma unroll
  for (unsigned j = 0; j < N; ++j) {
    const auto index = key<Gelu>(g.lane[j]);
    float2 f;
#ifdef INFINIOPS_HYGON_GATE_FIXED_FACTORS
    const uint2 words = Gelu ? gelu_factors[index] : silu_factors[index];
    __builtin_memcpy(&f, &words, sizeof(f));
#else
    if constexpr (Grad) f = table[index];
    else f = {table[index], 0.f};
#endif
    y.lane[j] = evaluate<Gelu, Grad>(f, float(g.lane[j]), float(u.lane[j]),
                                     Grad ? float(d.lane[j]) : 0.f, du.lane[j]);
  }
  out[i] = y;
  if constexpr (Grad) dup[i] = du;
}

template<class C> struct Plan final : sdk::Implementation<C> {
  using Args = typename C::Args;
  using Attrs = typename C::Attrs;
  static constexpr bool grad = std::is_same_v<C, Backward>;

  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    int owner = -1;
    if (ctx.device.type() != Backend::device || !Backend::current(ctx) ||
        (ctx.stream && (hipStreamGetDevice(ctx.stream, &owner) != 0 || owner != ctx.device.index())))
      return Support::No("DTK gated activation requires a stream on the current Hygon device");
    if (a.gate.size(0) > 65535 || a.gate.size(1) > 0x7fffffff)
      return Support::No("DTK gated activation exceeds row grid limits");
    return Support::Yes();
  }

  template<unsigned N>
  static void launch(const Args &a, bool gelu, cudaStream_t stream) {
    Matrix dy, out, dup;
    if constexpr (grad) {
      dy = Matrix(a.dy);
      out = Matrix(a.dgate);
      dup = Matrix(a.dup);
    } else {
      out = Matrix(a.y);
    }
    constexpr unsigned threads = 256;
    const unsigned width = a.gate.size(1) / N;
    const dim3 grid((width + threads - 1) / threads, a.gate.size(0));
    if (gelu)
      gated<true, grad, N><<<grid, threads, 0, stream>>>(Matrix(a.gate), Matrix(a.up), dy, out, dup, width);
    else
      gated<false, grad, N><<<grid, threads, 0, stream>>>(Matrix(a.gate), Matrix(a.up), dy, out, dup, width);
    Backend::check_launch();
  }

  std::size_t bytes;
  bool contiguous;
  Plan(const Args &a, const Attrs &v) {
    bool linear = a.gate.numel() >= 131072 && a.gate.numel() <= 0x7fffffff && a.gate.numel() % 4 == 0;
    C::visit_tensors(a, [&](const char *, const Tensor &t, std::string_view) {
      linear = linear && t.IsContiguous();
    });
    contiguous = linear;
    bytes = (linear && !fixed_factors) ? 2 * (v.act ? per_sign<true> : per_sign<false>) * sizeof(Entry<grad>) : 0;
  }
  std::size_t workspace_size_in_bytes() const override { return bytes; }

  template<bool Gelu>
  static void dense(const Args &a, cudaStream_t stream, void *workspace) {
    constexpr unsigned entries = 2 * per_sign<Gelu>;
    constexpr unsigned n = 4;
    using P = Pack<n>;
    Matrix dy, out, dup;
    if constexpr (grad) {
      dy = Matrix(a.dy);
      out = Matrix(a.dgate);
      dup = Matrix(a.dup);
    } else {
      out = Matrix(a.y);
    }
    auto *table = static_cast<Entry<grad> *>(workspace);
    if constexpr (!fixed_factors) {
      tabulate<Gelu, grad><<<entries / threads, threads, 0, stream>>>(table);
      Backend::check_launch();
    }
    const unsigned packs = a.gate.numel() / n;
    apply<Gelu, grad, n><<<(packs + threads - 1) / threads, threads, 0, stream>>>(
        reinterpret_cast<const P *>(a.gate.data()),
        reinterpret_cast<const P *>(a.up.data()),
        grad ? reinterpret_cast<const P *>(dy.base) : nullptr,
        reinterpret_cast<P *>(out.base),
        grad ? reinterpret_cast<P *>(dup.base) : nullptr, table, packs);
    Backend::check_launch();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    // Retained plans can rebind all five views to new storage.
    bool packed = a.gate.size(1) % 4 == 0;
    bool linear = contiguous;
    C::visit_tensors(a, [&](const char *, const Tensor &t, std::string_view) {
      linear = linear && reinterpret_cast<std::uintptr_t>(t.data()) % 8 == 0;
      packed = packed && t.stride(1) == 1 && t.stride(0) % 4 == 0 &&
               reinterpret_cast<std::uintptr_t>(t.data()) % alignof(Pack<4>) == 0;
    });
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    if (linear) {
      // Validate the live lease before the table builder writes its first byte.
      if constexpr (grad)
        provider_detail::check_workspace(ctx, bytes, alignof(Entry<grad>),
                                         {&a.dy, &a.gate, &a.up, &a.dgate, &a.dup});
      else
        provider_detail::check_workspace(ctx, bytes, alignof(Entry<grad>),
                                         {&a.gate, &a.up, &a.y});
      if (v.act == 1) dense<true>(a, stream, ctx.workspace);
      else dense<false>(a, stream, ctx.workspace);
    } else if (packed) {
      launch<4>(a, v.act == 1, stream);
    } else {
      launch<1>(a, v.act == 1, stream);
    }
  }
};

template<class C> void install(sdk::Registry &registry, const char *id) {
  registry.add_primary<C>({id, C::hash, Plan<C>::supports,
      [](const Context &, const typename C::Args &a, const typename C::Attrs &v) {
        return std::make_unique<Plan<C>>(a, v);
      }, Backend::device});
}

struct hygon_dtk_gated_activation {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_gated_activation::publish(sdk::Registry &registry) {
  install<Forward>(registry, "hygon.dtk.gated_activation");
  install<Backward>(registry, "hygon.dtk.gated_activation_backward");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_gated_activation)
