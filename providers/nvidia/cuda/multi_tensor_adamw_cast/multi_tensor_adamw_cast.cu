#include <infini/ops/contracts/multi_tensor_adamw_cast.h>
#include "../common/checked_context.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <climits>
#include <cmath>

namespace {
using namespace infini::ops;
using Adam = contracts::MultiTensorAdamwCast;
using Bits = std::uint16_t;
constexpr unsigned capacity = 64, threads = 256, tile = threads * 4;
constexpr unsigned chunk = 16 * tile;

struct Shard {
  const Bits *grad;
  float *master, *m, *v;
  std::int64_t *step;
  Bits *param;
  unsigned n;
  bool packed;
};

struct Batch {
  Shard shards[capacity];
  unsigned offsets[capacity + 1];
};

struct Scalars {
  double lr, beta1, beta2;
  float decay, weight, beta, alpha, eps;
};
static_assert(sizeof(Batch) + sizeof(Scalars) + 8 <= 4096);

struct Bias {
  float rate, divisor;
};

// Match the scalar FP64 bias factors used by non-capturable AdamW.
// The eager DivScalar provider rounds the divisor to FP32 before
// dividing. Reciprocal multiplication can change BF16 writeback.
__device__ Bias bias(const Scalars &c, std::int64_t step) {
  const double t = static_cast<double>(step);
  return {float(-c.lr / (1.0 - pow(c.beta1, t))),
          float(sqrt(1.0 - pow(c.beta2, t)))};
}

// Preserve the individual FP32 rounding sites of mul_, lerp_, mul_,
// addcmul_, sqrt, scalar division, add_ and addcdiv_ in the eager chain.
__device__ Bits update(Bits grad, float &w, float &m, float &v, Bias b, const Scalars &c) {
  const float g = __uint_as_float(unsigned(grad) << 16);
  const float decayed = __fmul_rn(w, c.decay);
  const float delta = __fsub_rn(g, m);
  m = c.weight < .5f ? __fmaf_rn(c.weight, delta, m)
                     : __fmaf_rn(-delta, __fsub_rn(1.f, c.weight), g);
  const float previous = __fmul_rn(v, c.beta);
  v = c.alpha == 1.f ? __fmaf_rn(g, g, previous)
                     : __fmaf_rn(c.alpha, __fmul_rn(g, g), previous);
  const float denom = __fadd_rn(__fdiv_rn(__fsqrt_rn(v), b.divisor), c.eps);
  w = __fmaf_rn(b.rate, __fdiv_rn(m, denom), decayed);
  return __bfloat16_as_ushort(__float2bfloat16_rn(w));
}

// Use explicit vector transactions after the per-shard alignment check.
// Plain memcpy from a typed, naturally aligned pointer becomes byte loads.
__device__ void load4(float (&x)[4], const float *p) {
  asm("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(x[0]), "=f"(x[1]), "=f"(x[2]), "=f"(x[3])
      : "l"(__cvta_generic_to_global(p)) : "memory");
}

__device__ void store4(float *p, const float (&x)[4]) {
  asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};" :
               : "l"(__cvta_generic_to_global(p)), "f"(x[0]), "f"(x[1]), "f"(x[2]), "f"(x[3])
               : "memory");
}

__device__ void process(Shard s, unsigned base, Bias b, const Scalars &c) {
  const unsigned left = s.n - base;
  const unsigned i = base + 4 * threadIdx.x;
  if (s.packed && left >= tile) {
    float w[4], m[4], v[4];
    unsigned long long g, p = 0;
    asm("ld.global.b64 %0, [%1];" : "=l"(g) : "l"(__cvta_generic_to_global(s.grad + i)) : "memory");
    load4(w, s.master + i);
    load4(m, s.m + i);
    load4(v, s.v + i);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const Bits out = update(Bits(g >> (16 * k)), w[k], m[k], v[k], b, c);
      p |= static_cast<unsigned long long>(out) << (16 * k);
    }
    store4(s.master + i, w);
    store4(s.m + i, m);
    store4(s.v + i, v);
    asm volatile("st.global.b64 [%0], %1;" :
                 : "l"(__cvta_generic_to_global(s.param + i)), "l"(p) : "memory");
  } else {
#pragma unroll
    for (unsigned k = 0; k < 4; ++k) {
      const unsigned j = base + threadIdx.x + k * threads;
      if (j < s.n)
        s.param[j] = update(s.grad[j], s.master[j], s.m[j], s.v[j], b, c);
    }
  }
}

__global__ void advance(Batch batch, unsigned count) {
  if (threadIdx.x < count) ++*batch.shards[threadIdx.x].step;
}

template<bool SingleBlock, unsigned span = chunk>
__global__ void adam(Batch batch, unsigned count, Scalars c) {
  unsigned lo = 0;
  if constexpr (SingleBlock) {
    lo = blockIdx.x;
  } else {
    unsigned hi = count;
    while (lo + 1 < hi) {
      const unsigned mid = (lo + hi) / 2;
      if (batch.offsets[mid] <= blockIdx.x) lo = mid;
      else hi = mid;
    }
  }
  const Shard s = batch.shards[lo];
  __shared__ Bias b;
  if (!threadIdx.x) {
    if constexpr (SingleBlock) ++*s.step;
    b = bias(c, *s.step);
  }
  __syncthreads();
  // Amortize FP64 bias correction and the prefix search over adjacent tiles.
  const unsigned start = SingleBlock ? 0 : (blockIdx.x - batch.offsets[lo]) * span;
  for (unsigned base = start; base < s.n && base < start + span; base += tile)
    process(s, base, b, c);
}

void check() {
  const auto status = cudaPeekAtLastError();
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T>
T *ptr(const Tensor &t) { return static_cast<T *>(const_cast<void *>(t.data())); }

std::uintptr_t addr(const Tensor &t) { return reinterpret_cast<std::uintptr_t>(t.data()); }

class Plan final : public sdk::Implementation<Adam> {
  CUcontext owner_{};
  unsigned long long id_{};

public:
  explicit Plan(const Context &ctx) {
    if (!nvidia::checked_context(ctx, owner_, &id_))
      throw std::invalid_argument("AdamW context changed during preparation");
  }
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    CUcontext current{};
    if (!ctx.stream) return Support::No("AdamW needs an explicit stream");
    auto valid = nvidia::checked_context(ctx, current);
    if (!valid) return valid;
    // A valid FP64 beta may round to 1.f. As in eager AdamW, compute
    // its complement and bias correction before narrowing separately.
    if (!std::isfinite(float(v.lr / (1. - v.beta1))))
      return Support::No("AdamW coefficients exceed the FP32 scalar range");
    for (const auto &g : a.grad)
      if (g.numel() > INT_MAX) return Support::No("oversized AdamW shard");
    return Support::Yes();
  }
  Support binding_support(const Context &ctx) const override {
    CUcontext current{};
    unsigned long long id{};
    auto valid = nvidia::checked_context(ctx, current, &id);
    if (!valid) return valid;
    return current == owner_ && id == id_ ? Support::Yes() : Support::No("AdamW context changed");
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    const Scalars c{v.lr, v.beta1, v.beta2, float(1. - v.lr * v.wd), float(1. - v.beta1),
                    float(v.beta2), float(1. - v.beta2), float(v.eps)};
    check();
    for (std::size_t j = 0; j < a.grad.size();) {
      Batch batch{};
      unsigned count = 0;
      for (; j < a.grad.size() && count < capacity; ++j, ++count) {
        const auto n = unsigned(a.grad[j].numel());
        const bool packed = !((addr(a.grad[j]) | addr(a.param[j])) & 7) &&
                            !((addr(a.master[j]) | addr(a.m[j]) | addr(a.v[j])) & 15);
        batch.shards[count] = {ptr<const Bits>(a.grad[j]), ptr<float>(a.master[j]),
                               ptr<float>(a.m[j]), ptr<float>(a.v[j]), ptr<std::int64_t>(a.step[j]),
                               ptr<Bits>(a.param[j]), n, packed};
        batch.offsets[count + 1] = batch.offsets[count] + (n + chunk - 1) / chunk;
      }
      const unsigned blocks = batch.offsets[count];
      if (blocks == count) {
        adam<true><<<count, threads, 0, stream>>>(batch, count, c);
      } else {
        // No inter-block races or host step reads. Stream order publishes
        // each counter to every tile. Never retry after either submission.
        advance<<<1, capacity, 0, stream>>>(batch, count);
        check();
        // A small packet of long shards otherwise leaves most SMs idle.
        // Split it into full vector tiles, retaining the same step per shard.
        if (blocks < 128) {
          for (unsigned i = 0; i < count; ++i)
            batch.offsets[i + 1] = batch.offsets[i] + (batch.shards[i].n + tile - 1) / tile;
          adam<false, tile><<<batch.offsets[count], threads, 0, stream>>>(batch, count, c);
        } else {
          adam<false><<<blocks, threads, 0, stream>>>(batch, count, c);
        }
      }
      check();
    }
  }
};

struct NvidiaAdamW {
  static void publish(sdk::Registry &r);
};
void NvidiaAdamW::publish(sdk::Registry &r) {
  constexpr auto id = "nvidia.cuda.multi_tensor_adamw_cast";
  constexpr auto device = Device::Type::kNvidia;
  r.add<Adam>({id, Adam::hash, Plan::supports,
               [](const Context &ctx, const auto &, const auto &) { return std::make_unique<Plan>(ctx); },
               device});
  // Only selected builds include this package. No native profile is changed.
  r.set_default<Adam>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, NvidiaAdamW)
