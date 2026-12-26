#include <infini/ops/contracts/qk_rms_rope.h>
#include <infini/ops/contracts/qk_rms_rope_backward.h>
#include "../common/direct_stream.h"
#include "../../../common/workspace.h"

#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace {
using namespace infini::ops;
using Fwd = contracts::QkRmsRope;
using Bwd = contracts::QkRmsRopeBackward;
using BF = __nv_bfloat16;

struct Side {
  const BF *x, *w, *grad;
  BF *out, *dw;
  float *r, *partial;
  int64_t xs, xh, gs, gh, os, oh;
  int heads, rows, parts;
};

struct Tables {
  const BF *cos, *sin;
  // Preselected views can have independent padding or a broadcast token axis.
  int64_t cos_stride, sin_stride;
  int width, rotary;
  float eps;
  bool offset;
};

__device__ __forceinline__ float round_bf(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float affine(float u, float w, bool offset) {
  return round_bf(offset ? u * (1.f + w) : round_bf(u) * w);
}

// One warp owns one full head. For D=256 each lane handles four adjacent
// columns from each half. Accumulate corresponding columns before the warp
// tree so the FP32 dot has the same grouping as a vectorized row reduction.
__device__ __forceinline__ float row_mean(const float (&v)[8], int width) {
  float sum = v[0] + v[4];
#pragma unroll
  for (int j = 1; j < 4; ++j) sum += v[j] + v[j + 4];
#pragma unroll
  for (int delta = 16; delta; delta >>= 1)
    sum += __shfl_xor_sync(0xffffffffu, sum, delta);
  return __fdiv_rn(sum, float(width));
}

struct alignas(8) Four { BF x[4]; };

template<bool Packed>
__device__ __forceinline__ void load(const BF *p, int d, float (&v)[8]) {
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int base = 4 * int(threadIdx.x) + i * 128;
    if constexpr (Packed) {
      const Four pack = *reinterpret_cast<const Four *>(p + base);
#pragma unroll
      for (int j = 0; j < 4; ++j) v[4 * i + j] = __bfloat162float(pack.x[j]);
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j)
        v[4 * i + j] = base + j < d ? __bfloat162float(p[base + j]) : 0.f;
    }
  }
}

// Full rotation pairs registers. R=64 pairs lanes eight apart. Other even
// widths, including partial packets, take the scalar path without padding.
template<bool Backward, int R>
__device__ __forceinline__ void rotate(const Tables &t, int token, const Side &s,
                                       const BF *src, float inv, const float (&a)[8],
                                       float (&out)[8]) {
  const int r = R ? R : t.rotary;
  const BF *cos = t.cos + token * t.cos_stride;
  const BF *sin = t.sin + token * t.sin_stride;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int col = 4 * int(threadIdx.x) + (j & 3) + (j / 4) * 128;
    float other;
    if constexpr (R == 256) other = a[j ^ 4];
    if constexpr (R == 64) other = __shfl_xor_sync(0xffffffffu, a[j], 8);
    out[j] = a[j];
    if (col < r) {
      const bool left = col < r / 2;
      const int partner = col + (left ? r / 2 : -r / 2);
      if constexpr (!R) {
        other = __bfloat162float(src[partner]);
        if constexpr (!Backward)
          other = affine(other * inv, __bfloat162float(s.w[partner]), t.offset);
      }
      // Sine belongs to the source column of the adjoint. Neither product
      // may be contracted with the sum, even for a repeated phase table.
      const float p = round_bf(a[j] * __bfloat162float(cos[col]));
      const float q = round_bf(other * __bfloat162float(sin[Backward ? partner : col]));
      out[j] = round_bf(left == Backward ? p + q : p - q);
    }
  }
}

template<bool Backward, int R>
__global__ void qk_rows(const __grid_constant__ Side q, const __grid_constant__ Side k, Tables t, int qwarps) {
  const int warp = int(blockIdx.x) * blockDim.y + threadIdx.y;
  const Side &s = warp < qwarps ? q : k;
  const int stripe = warp < qwarps ? warp : warp - qwarps;
  const int step = s.parts ? 16 * s.parts : s.rows;
  if (stripe >= step) return;
  // Four warps work on the four FP32 accumulators for one reduction lane.
  const int start = s.parts ? stripe / 4 + (stripe & 3) * 4 * s.parts : stripe;

  float weight[8], acc[8] = {};
  load<R != 0>(s.w, t.width, weight);
  // With weight gradients each warp keeps a short FP32 stripe in registers.
  // Without them the kernel touches each row once and needs no workspace.
  for (int row = start; row < s.rows; row += step) {
    const int token = row / s.heads;
    const int head = row - token * s.heads;
    const BF *x = s.x + token * s.xs + head * s.xh;
    BF *dst = s.out + token * s.os + head * s.oh;
    float u[8], p[8], dot[8], y[8];
    load<R != 0>(x, t.width, u);
    if constexpr (Backward) {
      const BF *g = s.grad + token * s.gs + head * s.gh;
      const float r = s.r[row];
      float go[8], dy[8];
      load<R != 0>(g, t.width, go);
      rotate<true, R>(t, token, s, g, r, go, dy);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        u[j] *= r;
        p[j] = t.offset ? dy[j] * (1.f + weight[j]) : round_bf(dy[j] * weight[j]);
        dot[j] = __fmul_rn(p[j], u[j]);
        if (s.parts) acc[j] += __fmul_rn(dy[j], t.offset ? u[j] : round_bf(u[j]));
        if constexpr (!R) {
          const int col = 4 * int(threadIdx.x) + (j & 3) + (j / 4) * 128;
          if (col >= t.width) dot[j] = 0.f;
        }
      }
      const float mean = row_mean(dot, t.width);
#pragma unroll
      for (int j = 0; j < 8; ++j) y[j] = r * (p[j] - __fmul_rn(u[j], mean));
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) dot[j] = __fmul_rn(u[j], u[j]);
      const float r = rsqrtf(row_mean(dot, t.width) + t.eps);
      if (!threadIdx.x) s.r[row] = r;
#pragma unroll
      for (int j = 0; j < 8; ++j) p[j] = affine(u[j] * r, weight[j], t.offset);
      rotate<false, R>(t, token, s, x, r, p, y);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int base = 4 * int(threadIdx.x) + i * 128;
      Four result;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        result.x[j] = __float2bfloat16_rn(y[4 * i + j]);
        if constexpr (!R) {
          if (base + j < t.width) dst[base + j] = result.x[j];
        }
      }
      if constexpr (R) *reinterpret_cast<Four *>(dst + base) = result;
    }
  }
  if constexpr (Backward) {
    if (s.parts) {
      __shared__ float sums[4][256];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = 4 * int(threadIdx.x) + (j & 3) + (j / 4) * 128;
        sums[threadIdx.y][col] = acc[j];
      }
      __syncthreads();
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        int col = threadIdx.x + 32 * threadIdx.y + i * 128;
        if (col < t.width)
          s.partial[int64_t(stripe / 4) * t.width + col] =
              ((sums[0][col] + sums[1][col]) + sums[2][col]) + sums[3][col];
      }
    }
  }
}

// Short reductions have just 16 independent stripes. Keeping the row
// kernel parallel and re-reading the inputs avoids serializing dx on them.
__device__ float short_weight(const Side &s, Tables t, int col, int lane) {
  const bool left = col < t.rotary / 2;
  const int partner = col + (left ? t.rotary / 2 : -t.rotary / 2);
  float sum = 0.f;
  // Each warp loads four successive terms of eight output columns.
  // Broadcast in row order to preserve the serial FP32 accumulator.
#pragma unroll 4
  for (int base_row = lane; base_row < s.rows; base_row += 64) {
    const int row = base_row + (threadIdx.y & 3) * 16;
    float term = 0.f;
    if (col < t.width && row < s.rows) {
      const int token = row / s.heads;
      const int head = row - token * s.heads;
      const BF *g = s.grad + token * s.gs + head * s.gh;
      const BF *x = s.x + token * s.xs + head * s.xh;
      float dy = __bfloat162float(g[col]);
      if (col < t.rotary) {
        float a = round_bf(dy * __bfloat162float(t.cos[token * t.cos_stride + col]));
        float b = round_bf(__bfloat162float(g[partner]) * __bfloat162float(t.sin[token * t.sin_stride + partner]));
        dy = round_bf(left ? a + b : a - b);
      }
      const float u = __bfloat162float(x[col]) * s.r[row];
      term = __fmul_rn(dy, t.offset ? u : round_bf(u));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
      sum += __shfl_sync(0xffffffffu, term, 8 * i + threadIdx.x);
  }
  return sum;
}

// Four reduction lanes per group and four independent final accumulators.
// Both trees are fixed so the result does not depend on CTA scheduling.
__global__ void qk_weights(const __grid_constant__ Side q, const __grid_constant__ Side k, Tables t) {
  const Side &s = blockIdx.y ? k : q;
  if (!s.dw) return;
  const int col = blockIdx.x * 8 + threadIdx.x;
  const int y = threadIdx.y;
  const int lane = y / 4, slot = y & 3;
  __shared__ float tile[16][8];
  float total = 0.f;
  if (s.parts && y < 16) {
    for (int part = lane; part < s.parts; part += 4) {
      const float *group = s.partial + int64_t(4 * part) * t.width;
      float v = col < t.width ? group[slot * t.width + col] : 0.f;
      v += __shfl_xor_sync(0xffffffffu, v, 16);
      v += __shfl_xor_sync(0xffffffffu, v, 8);
      total += v;
    }
    tile[y][threadIdx.x] = total;
  } else if (!s.parts) {
    total = short_weight(s, t, col, lane);
    if (!slot) tile[lane][threadIdx.x] = total;
  }
  __syncthreads();
  if (y < 4) {
    const int x = threadIdx.x;
    float v = tile[s.parts ? 4 * y : y][x];
    if (!s.parts) {
      v += tile[y + 4][x];
      v += tile[y + 8][x];
      v += tile[y + 12][x];
    }
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    if (y == 0 && col < t.width) s.dw[col] = __float2bfloat16_rn(v);
  }
}

int parts(const Tensor &x) {
  const int rows = x.size(0) * x.size(1);
  // Keep up to 255 values per reduction lane in one group. Larger
  // reductions use about 64 rows per group, capping scratch at 3.375 MiB
  // per side for D=256 (864 groups of four FP32 rows).
  return rows <= 4 * 255 ? 0 : std::min(864, (rows + 63) / 64);
}

template<class C>
size_t workspace(const typename C::Args &a) {
  if constexpr (std::is_same_v<C, Bwd>) {
    const int count = (a.dwq ? parts(a.q) : 0) + (a.dwk ? parts(a.k) : 0);
    return sizeof(float) * 4 * a.q.size(2) * count;
  }
  return 0;
}

template<class C>
Support supports(const Context &ctx, const typename C::Args &a, const typename C::Attrs &) {
  if (!nvidia::owns_direct_stream(ctx))
    return Support::No("QkRmsRope requires the active CUDA device and its stream");
  if (a.q.size(2) > 256 || a.rq.numel() > (1u << 28) || a.rk.numel() > (1u << 28))
    return Support::No("QkRmsRope CUDA head or row count exceeds kernel limits");
  if (a.cos.stride(1) != 1 || a.sin.stride(1) != 1 || !a.wq.IsContiguous() ||
      !a.wk.IsContiguous() || !a.rq.IsContiguous() || !a.rk.IsContiguous() ||
      a.q.stride(2) != 1 || a.k.stride(2) != 1)
    return Support::No("QkRmsRope requires dense weights and statistics, unit head and phase column strides");
  if constexpr (std::is_same_v<C, Bwd>) {
    if (a.dqo.stride(2) != 1 || a.dko.stride(2) != 1 ||
        a.dq.stride(2) != 1 || a.dk.stride(2) != 1 ||
        (a.dwq && !a.dwq->IsContiguous()) || (a.dwk && !a.dwk->IsContiguous()))
      return Support::No("QkRmsRope requires dense weight gradients and unit column stride");
  } else if (a.qo.stride(2) != 1 || a.ko.stride(2) != 1) {
    return Support::No("QkRmsRope requires unit output column stride");
  }
  return Support::Yes();
}

bool packed(const Side &s) {
  return !(reinterpret_cast<uintptr_t>(s.x) % 8 || reinterpret_cast<uintptr_t>(s.w) % 8 ||
           reinterpret_cast<uintptr_t>(s.grad) % 8 || reinterpret_cast<uintptr_t>(s.out) % 8 ||
           s.xs % 4 || s.xh % 4 || s.gs % 4 || s.gh % 4 || s.os % 4 || s.oh % 4);
}

const BF *read(const Tensor &x) { return static_cast<const BF *>(x.data()); }
BF *write(const Tensor &x) { return const_cast<BF *>(read(x)); }

Side side(const Tensor &x, const Tensor &w, const Tensor &r, const Tensor &out,
          const Tensor *g = nullptr, const std::optional<Tensor> &dw = std::nullopt,
          float *partial = nullptr) {
  return {read(x), read(w), g ? read(*g) : nullptr, write(out), dw ? write(*dw) : nullptr,
          static_cast<float *>(const_cast<void *>(r.data())), partial,
          x.stride(0), x.stride(1), g ? g->stride(0) : 0, g ? g->stride(1) : 0,
          out.stride(0), out.stride(1), int(x.size(1)), int(r.numel()), dw ? parts(x) : 0};
}

void check_launch() {
  auto status = cudaPeekAtLastError();
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class C>
class Plan final : public sdk::Implementation<C> {
  const size_t bytes_;
public:
  explicit Plan(const typename C::Args &a) : bytes_(workspace<C>(a)) {}
  size_t workspace_size_in_bytes() const override { return bytes_; }
  bool capture_safe() const override { return true; }

  void execute(const Context &ctx, const typename C::Args &a, const typename C::Attrs &v) override {
    constexpr bool backward = std::is_same_v<C, Bwd>;
    Side q, k;
    if constexpr (backward) {
      // Scratch is supplied by the caller and may move independently of any
      // operand between runs. Validate before pointer arithmetic or submission.
      provider_detail::check_workspace(ctx, bytes_, alignof(float),
          {&a.dqo, &a.dko, &a.q, &a.k, &a.wq, &a.wk, &a.cos, &a.sin, &a.rq, &a.rk,
           &a.dq, &a.dk, a.dwq ? &*a.dwq : nullptr, a.dwk ? &*a.dwk : nullptr});
      auto scratch = static_cast<float *>(ctx.workspace);
      q = side(a.q, a.wq, a.rq, a.dq, &a.dqo, a.dwq, scratch);
      if (q.parts) scratch += size_t(4) * q.parts * a.q.size(2);
      k = side(a.k, a.wk, a.rk, a.dk, &a.dko, a.dwk, scratch);
    } else {
      q = side(a.q, a.wq, a.rq, a.qo);
      k = side(a.k, a.wk, a.rk, a.ko);
    }
    const Tables t{read(a.cos), read(a.sin), a.cos.stride(0), a.sin.stride(0),
                   int(a.q.size(2)), int(a.cos.size(1)), v.eps, v.mode == 1};
    const int qw = q.parts ? 16 * q.parts : (q.rows + 3) / 4 * 4;
    const int kw = k.parts ? 16 * k.parts : k.rows;
    const int blocks = (qw + kw + 3) / 4;
    const dim3 threads(32, 4);
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    const bool fast = t.width == 256 && packed(q) && packed(k);
    check_launch();
    if (fast && t.rotary == 256)
      qk_rows<backward, 256><<<blocks, threads, 0, stream>>>(q, k, t, qw);
    else if (fast && t.rotary == 64)
      qk_rows<backward, 64><<<blocks, threads, 0, stream>>>(q, k, t, qw);
    else
      qk_rows<backward, 0><<<blocks, threads, 0, stream>>>(q, k, t, qw);
    check_launch();
    if (q.dw || k.dw) {
      const bool direct = (q.dw && !q.parts) || (k.dw && !k.parts);
      qk_weights<<<dim3((t.width + 7) / 8, 2), dim3(8, direct ? 64 : 16), 0, stream>>>(q, k, t);
      check_launch();
    }
  }
};

template<class C>
void add(sdk::Registry &registry, const char *id) {
  registry.add<C>({id, C::hash, supports<C>,
      [](const Context &, const typename C::Args &a, const typename C::Attrs &) {
        return std::make_unique<Plan<C>>(a);
      }, Device::Type::kNvidia});
}

struct nvidia_cuda_qk_rms_rope final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_qk_rms_rope::publish(sdk::Registry &registry) {
  add<Fwd>(registry, "nvidia.cuda.qk_rms_rope");
  add<Bwd>(registry, "nvidia.cuda.qk_rms_rope_backward");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_qk_rms_rope)
