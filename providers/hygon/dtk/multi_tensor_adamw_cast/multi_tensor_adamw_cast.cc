#include <infini/ops/contracts/multi_tensor_adamw_cast.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

extern "C" int hipStreamGetDevice(void *, int *);

namespace {
using namespace infini::ops;
using Adam = contracts::MultiTensorAdamwCast;
using Bits = std::uint16_t;
constexpr auto device = Device::Type::kHygon;
constexpr unsigned threads = 256, width = 4, tile = threads * width;

struct Shard {
  const Bits *grad;
  float *master, *m, *v;
  std::int64_t *step;
  Bits *param;
  unsigned n;
  bool packed;
};

template<unsigned capacity>
struct Batch {
  Shard shards[capacity];
  unsigned offsets[capacity + 1];
};

struct Coefficients {
  double lr, beta1, beta2;
  float decay, alpha, weight, eps;
};
// Both launch signatures fit the DTK parameter segment, including the
// count and any alignment before the coefficients. One lane per counter.
static_assert(sizeof(Batch<64>) + sizeof(Coefficients) + 8 <= 4096);

// Use the same DTK conversions as the native Cast provider. In
// particular its canonical BF16 NaN is 0x7fff, including for negative NaNs.
__device__ Bits narrow(float x) {
  const auto rounded = __float2bfloat16_rn(x);
  Bits bits;
  static_assert(sizeof(bits) == sizeof(rounded));
  __builtin_memcpy(&bits, &rounded, sizeof(bits));
  return bits;
}

__device__ float widen(Bits bits) {
  __nv_bfloat16 x;
  __builtin_memcpy(&x, &bits, sizeof(bits));
  return __bfloat162float(x);
}

struct Bias {
  float rate, divisor;
};

__device__ Bias correction(const Coefficients &c, std::int64_t step) {
  // The unfused optimizer evaluates the scalar corrections in double and
  // passes their FP32 values to DivScalar and AddcdivScalar respectively.
  const double t = double(step);
  return {float(-c.lr / (1. - pow(c.beta1, t))), float(sqrt(1. - pow(c.beta2, t)))};
}

__device__ void update(Bits grad, float &w, float &m, float &v, Bits &param,
                       const Coefficients &c, Bias bias) {
  // Preserve the boundaries of DTK MulScalar, LerpScalar, AddcmulScalar,
  // Sqrt, DivScalar, AddScalar and AddcdivScalar. Do not fold the decay.
#pragma clang fp contract(off)
  const float g = widen(grad);
  const float delta = __fsub_rn(g, m);
  // Native lerp subtracts (1-alpha)*delta. Preserve the negative zero
  // multiplier when alpha rounds to one, including beta1 == 0.
  m = c.alpha < .5f ? fmaf(c.alpha, delta, m) : fmaf(-(1.f - c.alpha), delta, g);
  const float scaled = __fmul_rn(float(c.beta2), v);
  v = c.weight == 1.f ? fmaf(g, g, scaled) : fmaf(c.weight, __fmul_rn(g, g), scaled);
  const float denom = sqrtf(v) / bias.divisor + c.eps;
  w = fmaf(bias.rate, m / denom, __fmul_rn(w, c.decay));
  param = narrow(w);
}

// A short shard has one owning block. Long shards share a counter across
// tiles, so advance it exactly once in a preceding launch on the same stream.
template<unsigned capacity>
__global__ void advance_steps(Batch<capacity> batch, unsigned count) {
  if (threadIdx.x < count) ++*batch.shards[threadIdx.x].step;
}

template<bool Short, unsigned capacity>
__global__ void update_tiles(Batch<capacity> batch, unsigned count, Coefficients c) {
  unsigned slot = blockIdx.x;
  if constexpr (!Short) {
    slot = 0;
    while (slot + 1 < count) {
      const unsigned mid = (slot + count) / 2;
      if (batch.offsets[mid] <= blockIdx.x) slot = mid;
      else count = mid;
    }
  }
  const auto s = batch.shards[slot];
  // One lane evaluates both double powers. Only the eight bytes of
  // correction factors cross lanes, with no device workspace to rebind.
  __shared__ Bias bias;
  if (!threadIdx.x) {
    if constexpr (Short) ++*s.step;
    bias = correction(c, *s.step);
  }
  __syncthreads();
  const unsigned base = Short ? 0 : (blockIdx.x - batch.offsets[slot]) * tile;
  if (s.packed && base + tile <= s.n) {
    const unsigned i = base + width * threadIdx.x;
    alignas(16) float w[width], m[width], v[width];
    alignas(8) Bits grad[width], param[width];
    __builtin_memcpy(w, s.master + i, sizeof(w));
    __builtin_memcpy(m, s.m + i, sizeof(m));
    __builtin_memcpy(v, s.v + i, sizeof(v));
    __builtin_memcpy(grad, s.grad + i, sizeof(grad));
#pragma unroll
    for (unsigned k = 0; k < width; ++k) update(grad[k], w[k], m[k], v[k], param[k], c, bias);
    __builtin_memcpy(s.master + i, w, sizeof(w));
    __builtin_memcpy(s.m + i, m, sizeof(m));
    __builtin_memcpy(s.v + i, v, sizeof(v));
    __builtin_memcpy(s.param + i, param, sizeof(param));
  } else {
#pragma unroll
    for (unsigned k = 0; k < width; ++k) {
      const unsigned i = base + threadIdx.x + k * threads;
      if (i < s.n) update(s.grad[i], s.master[i], s.m[i], s.v[i], s.param[i], c, bias);
    }
  }
}

void checked(cudaError_t rc) {
  if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

template<class T>
T *out(const Tensor &t) {
  return static_cast<T *>(const_cast<void *>(t.data()));
}

struct AdamW final : sdk::Implementation<Adam> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    int current = -1, owner = -1;
    if (ctx.device.type() != device || !ctx.stream || cudaGetDevice(&current) != cudaSuccess ||
        current != ctx.device.index() || hipStreamGetDevice(ctx.stream, &owner) || owner != current)
      return Support::No("AdamW requires an explicit stream on the active Hygon device");
    if (float(v.beta1) >= 1 || float(v.beta2) >= 1 ||
        !std::isfinite(float(v.lr / (1. - v.beta1))) || (v.lr && !float(v.lr)))
      return Support::No("AdamW requires representable FP32 coefficients");
    for (const auto &g : a.grad)
      if (g.numel() > INT_MAX) return Support::No("AdamW shard exceeds DTK tile range");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    const Coefficients c{v.lr, v.beta1, v.beta2, float(1. - v.lr * v.wd),
                         float(1. - v.beta1), float(1. - v.beta2), float(v.eps)};
    checked(cudaPeekAtLastError());
    for (std::size_t j = 0; j < a.grad.size();) {
#ifdef INFINIOPS_HYGON_ADAMW_WIDE_BATCH
      // Keep the smaller kernel argument for short lists and remainders.
      if (a.grad.size() - j > 32) {
        j = launch<64>(a, j, c, stream);
        continue;
      }
#endif
      j = launch<32>(a, j, c, stream);
    }
  }

private:
  template<unsigned capacity>
  static std::size_t launch(const Args &a, std::size_t j, const Coefficients &c, cudaStream_t stream) {
    static_assert(capacity <= 64);
    Batch<capacity> b{};
    unsigned count = 0;
    // Re-evaluate packing per live shard, including after a plan rebind.
    for (; count < capacity && j < a.grad.size(); ++count, ++j) {
      const auto n = unsigned(a.grad[j].numel());
      const unsigned tiles = (n + tile - 1) / tile;
      // DTK represents the grid size in work-items as uint32_t.
      // A single INT_MAX-element shard always fits an empty batch.
      if (b.offsets[count] > UINT_MAX / threads - tiles) break;
      auto &s = b.shards[count];
      s = {static_cast<const Bits *>(a.grad[j].data()), out<float>(a.master[j]),
           out<float>(a.m[j]), out<float>(a.v[j]), out<std::int64_t>(a.step[j]),
           out<Bits>(a.param[j]), n, false};
      auto addr = [](const void *p) { return reinterpret_cast<std::uintptr_t>(p); };
      s.packed = !((addr(s.grad) | addr(s.param)) & 7) &&
                 !((addr(s.master) | addr(s.m) | addr(s.v)) & 15);
      b.offsets[count + 1] = b.offsets[count] + tiles;
    }
    const auto blocks = b.offsets[count];
    if (blocks == count) {
      update_tiles<true><<<count, threads, 0, stream>>>(b, count, c);
    } else {
      advance_steps<<<1, 64, 0, stream>>>(b, count);
      checked(cudaPeekAtLastError());
      update_tiles<false><<<blocks, threads, 0, stream>>>(b, count, c);
    }
    checked(cudaPeekAtLastError());
    return j;
  }
};

struct hygon_dtk_multi_tensor_adamw_cast {
  static void publish(sdk::Registry &r);
};

void hygon_dtk_multi_tensor_adamw_cast::publish(sdk::Registry &r) {
  const auto id = std::string("hygon.dtk.multi_tensor_adamw_cast:") + Adam::hash;
  r.add<Adam>({id, Adam::hash, AdamW::supports,
               [](const Context &, const auto &, const auto &) { return std::make_unique<AdamW>(); },
               device});
  r.set_default<Adam>(device, id);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_multi_tensor_adamw_cast)
