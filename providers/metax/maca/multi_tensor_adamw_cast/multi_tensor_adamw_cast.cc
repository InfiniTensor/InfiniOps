#include <infini/ops/contracts/multi_tensor_adamw_cast.h>
#include "../common/primary_handle.h"
#include "../stream_context.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>

namespace {
using namespace infini::ops;
using Adam = contracts::MultiTensorAdamwCast;
using Bits = std::uint16_t;
constexpr unsigned threads = 256, tile = 4 * threads;
constexpr unsigned short_limit = 4096;
constexpr unsigned grouped_limit = 16384;
static_assert(grouped_limit <= std::numeric_limits<std::uint16_t>::max());

struct Buffers {
  const Bits *grad;
  float *master, *m, *v;
  std::int64_t *step;
  Bits *param;
};

struct Shard : Buffers {
  unsigned n;
  bool packed;
  unsigned char shift;
};

template<bool Grouped>
struct Batch {
  static constexpr unsigned capacity = Grouped ? 64 : 32;
  Shard shards[capacity];
  unsigned offsets[capacity + 1];
  __device__ Shard get(unsigned i) const { return shards[i]; }
};

// Short shards need neither a block lookup table nor a step workspace.
// Use the freed argument space for more independent counters.
struct ShortList {
  static constexpr unsigned capacity = 76;
  Buffers buffers[capacity];
  std::uint16_t lengths[capacity];
  bool packed[capacity];

  void set(unsigned i, Shard s) {
    buffers[i] = s;
    lengths[i] = static_cast<std::uint16_t>(s.n);
    packed[i] = s.packed;
  }

  __device__ Shard get(unsigned i) const {
    return {buffers[i], lengths[i], packed[i], 0};
  }
};

struct Coefficients {
  double lr, decay, beta1, beta2, eps;
  float a, b;
  bool wide, precise_first;
};

struct Bias {
  float rate, scale;
  double correction;
};

static_assert(sizeof(Batch<true>) + sizeof(Coefficients) + sizeof(Bias *) + 16 < 4096);
static_assert(sizeof(ShortList) + sizeof(Coefficients) < 4096);
static_assert(sizeof(Bias) == 16);

// Match the non-capturable optimizer's scalar calculations. Only the
// per-element arithmetic is FP32. The counters never leave the device.
__device__ Bias bias(Coefficients c, std::int64_t step) {
  const double first = 1. - pow(c.beta1, double(step));
  const double second = 1. - pow(c.beta2, double(step));
  return {float(c.lr / first), float(sqrt(second)), first};
}

__device__ Bits narrow(float x) {
  const unsigned u = __float_as_uint(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  return Bits((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

// Keep the separate FP32 decay, lerp, mul, addcmul, sqrt, div, add and
// addcdiv rounding points of the MACA pointwise chain.
__device__ void update(float g, float &w, float &m, float &v, Coefficients c, Bias h) {
  const float decayed = __fmul_rn(float(c.decay), w);
  const float delta = g - m;
  // Subtracting the rounded interpolation weight from one can discard
  // most or all of a small beta1. Round the original coefficient once.
  float first = c.a < .5f ? fmaf(c.a, delta, m) : fmaf(-delta, float(c.beta1), g);
  const float scaled = __fmul_rn(float(c.beta2), v);
  float second = c.b == 1.f ? fmaf(g, g, scaled) : fmaf(c.b, g * g, scaled);
  const float divisor = sqrtf(second) / h.scale + float(c.eps);
  float value = fmaf(-h.rate, first / divisor, decayed);

  // Recover exceptional intermediates before narrowing. A scaled square
  // can fit even if g*g overflows. A subnormal moment may still produce
  // a normal update, or cancel a large decayed weight.
  if (c.wide || c.precise_first || !isfinite(delta) || !isfinite(second) || !isfinite(value) ||
      (second < 0x1p-126f && (g != 0 || (v != 0 && c.beta2 != 0))) ||
      (fabsf(first) < 0x1p-126f && (g != 0 || (m != 0 && c.beta1 != 0)))) {
    const double x = c.beta1 * m + (1. - c.beta1) * g;
    const double y = c.beta2 * v + (1. - c.beta2) * g * g;
    // An exceptional master must not change the rounding of finite moments.
    const bool recover_m = c.wide || c.precise_first || !isfinite(delta) || fabsf(first) < 0x1p-126f;
    const bool recover_v = c.wide || !isfinite(second) || second < 0x1p-126f;
    if (recover_m) first = float(x);
    if (recover_v) second = float(y);
    const double numerator = c.lr * (recover_m ? x : first) / h.correction;
    const double denominator = recover_v ? sqrt(y) / h.scale + c.eps : divisor;
    value = float(c.decay * w - numerator / denominator);
  }
  m = first;
  v = second;
  w = value;
}

template<bool Packed>
__device__ void process(Shard s, unsigned start, Coefficients c, Bias h) {
  if (start >= s.n) return;
  alignas(16) float w[4], m[4], v[4];
  alignas(8) Bits g[4], p[4];
  if constexpr (Packed) {
    __builtin_memcpy(w, __builtin_assume_aligned(s.master + start, 16), sizeof(w));
    __builtin_memcpy(m, __builtin_assume_aligned(s.m + start, 16), sizeof(m));
    __builtin_memcpy(v, __builtin_assume_aligned(s.v + start, 16), sizeof(v));
    __builtin_memcpy(g, __builtin_assume_aligned(s.grad + start, 8), sizeof(g));
  }
#pragma unroll 4
  for (unsigned i = 0; i < 4; ++i) {
    const unsigned j = start + i * blockDim.x;
    if constexpr (!Packed) {
      if (j >= s.n) break;
      w[i] = s.master[j];
      m[i] = s.m[j];
      v[i] = s.v[j];
      g[i] = s.grad[j];
    }
    update(__uint_as_float(unsigned(g[i]) << 16), w[i], m[i], v[i], c, h);
    p[i] = narrow(w[i]);
    if constexpr (!Packed) {
      s.master[j] = w[i];
      s.m[j] = m[i];
      s.v[j] = v[i];
      s.param[j] = p[i];
    }
  }
  if constexpr (Packed) {
    __builtin_memcpy(__builtin_assume_aligned(s.master + start, 16), w, sizeof(w));
    __builtin_memcpy(__builtin_assume_aligned(s.m + start, 16), m, sizeof(m));
    __builtin_memcpy(__builtin_assume_aligned(s.v + start, 16), v, sizeof(v));
    __builtin_memcpy(__builtin_assume_aligned(s.param + start, 8), p, sizeof(p));
  }
}

// One block per short shard can publish the new step internally.
template<bool Grouped, class List>
__global__ void update_short(List batch, Coefficients c) {
  const auto s = batch.get(blockIdx.x);
  __shared__ Bias h;
  if (!threadIdx.x) h = bias(c, ++*s.step);
  __syncthreads();
  if constexpr (Grouped) {
    const bool packed = s.packed && s.n % 4 == 0;
    for (unsigned i = 0; i < s.n; i += blockDim.x * 4) {
      if (packed)
        process<true>(s, i + threadIdx.x * 4, c, h);
      else
        process<false>(s, i + threadIdx.x, c, h);
    }
  } else {
    process<false>(s, threadIdx.x, c, h);
  }
}

template<bool Grouped>
__global__ void advance_steps(Batch<Grouped> batch, unsigned count, Coefficients c, Bias *table) {
  if (threadIdx.x < count)
    table[threadIdx.x] = bias(c, ++*batch.shards[threadIdx.x].step);
}

template<bool Shifted, bool Grouped>
__global__ void update_tiles(Batch<Grouped> batch, unsigned count, Coefficients c, const Bias *table) {
  unsigned lo = 0, hi = count;
  while (lo + 1 < hi) {
    const unsigned mid = (lo + hi) / 2;
    if (batch.offsets[mid] <= blockIdx.x) lo = mid;
    else hi = mid;
  }
  auto s = batch.shards[lo];
  unsigned base = (blockIdx.x - batch.offsets[lo]) * tile;
  const Bias h = table[lo];
  // The first block stops at the next tile boundary in the backing
  // storage. All subsequent full tiles then start on a four-element
  // boundary in every list. Never read before a rebound view.
  if constexpr (Shifted) {
    if (s.shift && base == 0) {
      s.n = tile - s.shift;
      s.packed = false;
    } else {
      base -= s.shift;
    }
  }
  if (s.packed && (s.n - base >= tile || (s.n - base) % 4 == 0))
    process<true>(s, base + threadIdx.x * 4, c, h);
  else
    process<false>(s, base + threadIdx.x, c, h);
}

void check_launch() {
  const auto status = mcPeekAtLastError();
  if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
}

template<class T>
T *out(const Tensor &t) {
  return static_cast<T *>(const_cast<void *>(t.data()));
}

template<bool Grouped>
class Plan final : public sdk::Implementation<Adam> {
  const metax::ContextIdentity owner_ = metax::current_context();
  const std::size_t bytes_;
  using Group = Batch<Grouped>;

  static unsigned block_size(unsigned longest) {
    return longest <= 256 ? 64 : longest <= 1024 ? 256 : 1024;
  }

  // Amortize repeated passes in one block per shard only when the
  // original schedule would split the group into multiple launches.
  static unsigned short_capacity(std::size_t count) {
    return Grouped && count > Batch<false>::capacity ? grouped_limit : short_limit;
  }

  // Only batches with a multi-block shard need a correction table. The same
  // workspace can be reused by consecutive batches on the submission stream.
  static std::size_t scratch(const Args &a) {
    const auto limit = short_capacity(a.grad.size());
    for (const auto &g : a.grad)
      if (g.numel() > limit)
        return std::min<std::size_t>(a.grad.size(), Group::capacity) * sizeof(Bias);
    return 0;
  }

  static Shard bind(const Args &a, std::size_t j) {
    const unsigned n = static_cast<unsigned>(a.grad[j].numel());
    Shard s{{static_cast<const Bits *>(a.grad[j].data()), out<float>(a.master[j]),
             out<float>(a.m[j]), out<float>(a.v[j]), out<std::int64_t>(a.step[j]),
             out<Bits>(a.param[j])}, n, false, 0};
    auto addr = [](const void *p) { return reinterpret_cast<std::uintptr_t>(p); };
    s.packed = !((addr(s.grad) | addr(s.param)) & 7) &&
               !((addr(s.m) | addr(s.v) | addr(s.master)) & 15);
    return s;
  }

 public:
  explicit Plan(const Args &a) : bytes_(scratch(a)) {}
  std::size_t workspace_size_in_bytes() const override { return bytes_; }

  Support binding_support(const Context &) const override {
    return owner_.context && owner_ == metax::current_context()
               ? Support::Yes() : Support::No("AdamW requires the preparation context");
  }

  static Support accepts(const Context &ctx, const Args &a, const Attrs &v) {
    if (!metax::owns_stream(ctx) || !metax::current_context().context)
      return Support::No("AdamW requires an explicit stream in the current MACA context");
    if (float(v.beta1) >= 1 || float(v.beta2) >= 1)
      return Support::No("AdamW requires representable FP32 betas");
    for (const auto &g : a.grad)
      if (g.numel() > INT_MAX) return Support::No("AdamW shard exceeds the indexing limit");
    if (ctx.workspace) {
      const auto bytes = scratch(a);
      if (!bytes) return Support::Yes();
      const auto base = reinterpret_cast<std::uintptr_t>(ctx.workspace);
      if (base % alignof(Bias) || base > std::numeric_limits<std::uintptr_t>::max() - bytes)
        return Support::No("invalid AdamW workspace address");
      bool overlap = false;
      Adam::visit_tensors(a, [&](auto, const Tensor &t, auto) {
        const auto p = reinterpret_cast<std::uintptr_t>(t.data());
        if (p && p < base + bytes && base < p + t.numel() * t.element_size()) overlap = true;
      });
      if (overlap) return Support::No("AdamW workspace overlaps tensor storage");
    }
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const auto stream = static_cast<mcStream_t>(ctx.stream);
    const Coefficients c{v.lr, 1. - v.lr * v.wd, v.beta1, v.beta2, v.eps,
                         float(1. - v.beta1), float(1. - v.beta2),
                         (v.beta1 > 0 && v.beta1 < 0x1p-126) ||
                         (v.beta2 > 0 && v.beta2 < 0x1p-126) ||
                         (v.lr > 0 && v.lr < 0x1p-126) || v.eps < 0x1p-126,
                         // Near unity the rounded rate can lose the entire
                         // first-step correction. Keep it through division.
                         v.beta1 > 0 && v.beta1 < std::numeric_limits<float>::epsilon()};
    check_launch();
    if constexpr (Grouped) {
      if (!bytes_ && a.grad.size() > Batch<false>::capacity) {
        for (std::size_t j = 0; j < a.grad.size();) {
          ShortList list{};
          unsigned count = 0, longest = 0;
          for (; count < ShortList::capacity && j < a.grad.size(); ++j, ++count) {
            const auto s = bind(a, j);
            list.set(count, s);
            longest = std::max(longest, s.n);
          }
          const unsigned block = block_size(longest);
          update_short<true><<<count, block, 0, stream>>>(list, c);
          check_launch();
        }
        return;
      }
    }
    for (std::size_t j = 0; j < a.grad.size();) {
      Group batch{};
      unsigned count = 0, longest = 0;
      bool shifted = false;
      for (; j < a.grad.size() && count < Group::capacity; ++count, ++j) {
        auto &s = batch.shards[count];
        s = bind(a, j);
        const unsigned n = s.n;
        // Only peel when enough full tiles amortize the extra boundary
        // block. Mixed element sizes must agree in elements, not bytes.
        if (!s.packed && n >= 32768) {
          auto addr = [](const void *p) { return reinterpret_cast<std::uintptr_t>(p); };
          const auto residue = addr(s.master) / sizeof(float) % 4;
          if (addr(s.m) / sizeof(float) % 4 == residue &&
              addr(s.v) / sizeof(float) % 4 == residue &&
              addr(s.grad) / sizeof(Bits) % 4 == residue &&
              addr(s.param) / sizeof(Bits) % 4 == residue) {
            s.shift = static_cast<unsigned char>(residue);
            s.packed = true;
            shifted = true;
          }
        }
        longest = std::max(longest, n);
        batch.offsets[count + 1] = batch.offsets[count] + (n + s.shift + tile - 1) / tile;
      }
      if (longest <= short_capacity(count)) {
        const unsigned block = block_size(longest);
        update_short<Grouped><<<count, block, 0, stream>>>(batch, c);
      } else {
        // Stream ordering publishes each independent step to every tile.
        // Failures after submission must propagate without fallback or retry.
        auto *table = static_cast<Bias *>(ctx.workspace);
        advance_steps<Grouped><<<1, 64, 0, stream>>>(batch, count, c, table);
        check_launch();
        if (shifted)
          update_tiles<true, Grouped><<<batch.offsets[count], threads, 0, stream>>>(batch, count, c, table);
        else
          update_tiles<false, Grouped><<<batch.offsets[count], threads, 0, stream>>>(batch, count, c, table);
      }
      check_launch();
    }
  }
};

struct metax_maca_multi_tensor_adamw_cast {
  static void publish(sdk::Registry &registry);
};

void metax_maca_multi_tensor_adamw_cast::publish(sdk::Registry &registry) {
  constexpr auto device = Device::Type::kMetax;
  const auto id = std::string("metax.maca.multi_tensor_adamw_cast:") + Adam::hash;
  registry.add<Adam>({id, Adam::hash, Plan<false>::accepts,
                      [](const Context &, const Adam::Args &a, const Adam::Attrs &) {
                        return std::make_unique<Plan<false>>(a);
                      }, device});
  // Only the original implementation participates in default inference.
  // A deployment may opt into larger batches using the device policy.
  // Both paths share update(), including recovery before narrowing.
  const auto grouped = std::string("metax.maca.multi_tensor_adamw_cast.grouped:") + Adam::hash;
  registry.add_variant<Adam>({grouped, Adam::hash, Plan<true>::accepts,
                              [](const Context &, const Adam::Args &a, const Adam::Attrs &) {
                                return std::make_unique<Plan<true>>(a);
                              }, device});
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_multi_tensor_adamw_cast)
