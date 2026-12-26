#pragma once

#include <cfloat>
#include <cstring>

#if defined(__CUDA_ARCH__) && !defined(__gfx936__)
#error "Tiled packed attention requires the DTK gfx936 device frontend"
#endif

extern "C" int hipStreamGetDevice(void *, int *);

namespace {
namespace tiled {
using Pack = short __attribute__((ext_vector_type(4)));
using Acc = float __attribute__((ext_vector_type(4)));
constexpr int width = 72;
constexpr int packs = width / 4;
constexpr int fragments = (width + 15) / 16;

// Preserve the native default stream for the fallback domains. The
// tiled path requires a non-null stream, including on every rebind.
inline bool valid_stream(const Context &ctx) {
  int owner = -1;
  return !ctx.stream || (hipStreamGetDevice(ctx.stream, &owner) == 0 &&
                         owner == ctx.device.index());
}

// Only one packed sequence. By the prefix contract its offsets must be
// [0, total] on every rebind. Never stage or inspect device data on the host.
template<class C>
bool domain(const Context &ctx, const typename C::Args &a, const typename C::Attrs &v) {
  const auto n = a.q.size(0);
  if (ctx.device.type() != Device::Type::kHygon || !ctx.stream ||
      a.q.dtype() != DataType::kBFloat16 || a.q.size(2) != width ||
      a.q.size(1) > 64 || n <= 256 || n > 8192 || a.k.shape() != a.q.shape() ||
      a.cu_seqlens_q.size(0) != 2 || v.max_seqlen_q != std::int64_t(n) ||
      v.max_seqlen_k != std::int64_t(n) || v.causal ||
      v.window_size[0] != -1 || v.window_size[1] != -1 ||
      (v.softmax_scale && (std::abs(*v.softmax_scale) > FLT_MAX ||
                           (*v.softmax_scale && !float(*v.softmax_scale))))) return false;
  bool valid = true;
  C::visit_tensors(a, [&](const char *, const Tensor &t, std::string_view) {
    const auto alignment = t.dtype() == DataType::kBFloat16 ? alignof(Pack) : alignof(float);
    valid = valid && t.device() == ctx.device && t.IsContiguous() &&
            reinterpret_cast<std::uintptr_t>(t.data()) % alignment == 0;
  });
  cudaDeviceProp prop{};
  if (!valid || !current(ctx.device.index()) ||
      cudaGetDeviceProperties(&prop, ctx.device.index()) != cudaSuccess || prop.warpSize != 64)
    return false;
  const auto *arch = std::strstr(prop.name, "gfx936");
  return arch && (arch[6] == ':' || arch[6] == '\0');
}

struct Shape {
  int n, heads;
  float scale;
  __device__ int offset(int row) const { return (row * heads + blockIdx.y) * packs; }
  __device__ int stat(int row) const { return blockIdx.y * n + row; }
};

template<class Attrs>
Shape shape(const Tensor &q, const Attrs &v) {
  return {int(q.size(0)), int(q.size(1)), float(v.softmax_scale.value_or(1. / std::sqrt(double(width))))};
}

struct Row {
  Pack data[fragments];
  __device__ void load(const Pack *x, int g) {
#pragma unroll
    for (int i = 0; i < fragments; ++i)
      data[i] = i * 4 + g < packs ? x[i * 4 + g] : Pack{};
  }
  __device__ Acc dot(const Row &other) const {
    Acc result{};
#ifdef __gfx936__
#pragma unroll
    for (int i = 0; i < fragments; ++i)
      result = __builtin_amdgcn_mmac_f32_16x16x16bf16(data[i], other.data[i], result);
#endif
    return result;
  }
};

// The horizontal MMAC index stays on the resident row, both for QK and
// for PV. The four 16-lane groups partition the reduction dimension.
// No intermediate probability is rounded to BF16.
struct Output {
  Acc data[fragments];
  __device__ void rescale(float factor) {
#pragma unroll
    for (int c = 0; c < fragments; ++c) data[c] *= factor;
  }
  __device__ void add(float p, const Pack *x, int l) {
#ifdef __gfx936__
    const Pack v = x[l];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      float val = __uint_as_float(unsigned(static_cast<unsigned short>(v[c])) << 16);
      data[c] = __builtin_amdgcn_mmac_f32_16x16x4f32(p, val, data[c]);
    }
    // Duplicate the last eight channels into the unused half fragment.
    const auto *tail = reinterpret_cast<const BFloat *>(x + 16);
    data[4] = __builtin_amdgcn_mmac_f32_16x16x4f32(p, float(tail[l % 8]), data[4]);
#endif
  }
  __device__ void store(Pack *dst, int g, float divisor) const {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      Pack pack;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const auto bf = __float2bfloat16_rn(data[c][i] / divisor);
        short bits;
        __builtin_memcpy(&bits, &bf, 2);
        pack[c] = bits;
      }
      dst[g + i * 4] = pack;
      if (i < 2)
        reinterpret_cast<BFloat *>(dst + 16)[g + i * 4] = __float2bfloat16_rn(data[4][i] / divisor);
    }
  }
};

// One extra four-element pack separates consecutive rows in LDS.
struct SharedRow { Pack x[packs + 1]; };

template<int N, int W, bool Tail>
struct Transfer {
  static constexpr int threads = W * 64;
  static constexpr int items = (N * packs + threads - 1) / threads;
  Pack values[items];
  __device__ void fetch(const Pack *src, Shape s, int base) {
#pragma unroll
    for (int i = 0; i < items; ++i) {
      int j = threadIdx.x + i * threads;
      int row = base + j / packs;
      values[i] = j < N * packs && (!Tail || row < s.n)
          ? src[s.offset(row) + j % packs] : Pack{};
    }
  }
  __device__ void commit(SharedRow *dst) {
#pragma unroll
    for (int i = 0; i < items; ++i) {
      int j = threadIdx.x + i * threads;
      if (j < N * packs) dst[j / packs].x[j % packs] = values[i];
    }
  }
};

template<int R, int T, int W, bool Tail>
__global__ void forward(const Pack *q, const Pack *k, const Pack *v, Pack *out, float *lse, Shape s) {
  constexpr int tile = T * 16;
  const int l = threadIdx.x % 16, g = threadIdx.x % 64 / 16;
  const int first = (blockIdx.x * W + threadIdx.x / 64) * (16 * R) + l;
  __shared__ SharedRow sk[tile], sv[tile];
  Row query[R];
  Output result[R]{};
  float peak[R], total[R]{};
  Transfer<tile, W, Tail> keys, values;
  keys.fetch(k, s, 0);
  values.fetch(v, s, 0);
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int row = first + r * 16;
    query[r].load(q + s.offset(Tail && row >= s.n ? 0 : row), g);
    peak[r] = -FLT_MAX;
  }
  for (int base = 0; base < s.n; base += tile) {
    __syncthreads();
    keys.commit(sk);
    values.commit(sv);
    __syncthreads();
    if (base + tile < s.n) {
      keys.fetch(k, s, base + tile);
      values.fetch(v, s, base + tile);
    }
    Acc weights[R][T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
      Row key;
      key.load(sk[t * 16 + l].x, g);
#pragma unroll
      for (int r = 0; r < R; ++r)
        weights[r][t] = query[r].dot(key) * s.scale;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float high = peak[r];
#pragma unroll
      for (int t = 0; t < T; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (Tail && base + t * 16 + g + 4 * i >= s.n) weights[r][t][i] = -INFINITY;
          high = fmaxf(high, weights[r][t][i]);
        }
      high = fmaxf(high, __shfl_xor(high, 16, 64));
      high = fmaxf(high, __shfl_xor(high, 32, 64));
      // Keep the shift finite, not the score. A +inf score contributes
      // +inf to the denominator and LSE, while inf / inf remains NaN.
      // Actual NaN scores still propagate through exp and the row sum.
      high = fminf(high, FLT_MAX);
      float factor = expf(peak[r] - high);
      peak[r] = high;
      result[r].rescale(factor);
      float sum = 0.f;
#pragma unroll
      for (int t = 0; t < T; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float p = expf(weights[r][t][i] - high);
          weights[r][t][i] = p;
          sum += p;
        }
      sum += __shfl_xor(sum, 16, 64);
      sum += __shfl_xor(sum, 32, 64);
      total[r] = total[r] * factor + sum;
    }
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int r = 0; r < R; ++r)
          result[r].add(weights[r][t][i], sv[t * 16 + g + 4 * i].x, l);
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int row = first + r * 16;
    if (!Tail || row < s.n) {
      result[r].store(out + s.offset(row), g, total[r]);
      if (lse && !g) lse[s.stat(row)] = peak[r] + logf(total[r]);
    }
  }
}

inline const Pack *read_pack(const Tensor &x) { return static_cast<const Pack *>(x.data()); }
inline Pack *write_pack(const Tensor &x) { return const_cast<Pack *>(read_pack(x)); }

} // namespace tiled
} // namespace
