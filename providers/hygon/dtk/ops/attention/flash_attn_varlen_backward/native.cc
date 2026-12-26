#include <cuda_runtime.h>
#include "../../../../../common/gpu/flash_attn_varlen_backward.h"

#ifdef INFINIOPS_HYGON_TILE_ATTENTION
#include "../tiled.cuh"

namespace {
namespace tiled {
// Sum dO * O in FP32. Each group owns four adjacent features per fragment.
__device__ float delta(const Row &dy, const Row &out) {
  float value = 0;
#pragma unroll
  for (int c = 0; c < fragments; ++c)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      auto grad = __uint_as_float(unsigned(static_cast<unsigned short>(dy.data[c][i])) << 16);
      auto primal = __uint_as_float(unsigned(static_cast<unsigned short>(out.data[c][i])) << 16);
      value += grad * primal;
    }
  value += __shfl_xor(value, 16, 64);
  return value + __shfl_xor(value, 32, 64);
}

// One pass owns Q rows, the other K/V rows. Recompute the same QK and
// dO V^T tiles in the two orientations. No atomics or global scores.
// Query: x=Q, y=dO, a=K, b=V. KV: x=K, y=V, a=Q, b=dO.
template<bool Query, int R, int T, int W, bool Tail>
__global__ void vjp(const Pack *x, const Pack *y, const Pack *a, const Pack *b,
                    const Pack *out, const float *lse, Pack *dx, Pack *dv, Shape s) {
  constexpr int tile = T * 16;
  const int l = threadIdx.x % 16, g = threadIdx.x % 64 / 16;
  const int first = (blockIdx.x * W + threadIdx.x / 64) * (16 * R) + l;
  __shared__ SharedRow sa[tile], sb[tile], so[Query ? 1 : tile];
  Row xrow[R], yrow[R];
  Output result[R]{}, values[R]{};
  float row_delta[R], row_lse[R];
  Transfer<tile, W, Tail> ax, bx, ox;
  ax.fetch(a, s, 0);
  bx.fetch(b, s, 0);
  if constexpr (!Query) ox.fetch(out, s, 0);
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int row = first + r * 16;
    const int valid = Tail && row >= s.n ? 0 : row;
    xrow[r].load(x + s.offset(valid), g);
    yrow[r].load(y + s.offset(valid), g);
    if constexpr (Query) {
      Row o;
      o.load(out + s.offset(valid), g);
      row_delta[r] = delta(yrow[r], o);
      row_lse[r] = lse[s.stat(valid)];
    }
  }
  for (int base = 0; base < s.n; base += tile) {
    __syncthreads();
    ax.commit(sa);
    bx.commit(sb);
    if constexpr (!Query) ox.commit(so);
    __syncthreads();
    if (base + tile < s.n) {
      ax.fetch(a, s, base + tile);
      bx.fetch(b, s, base + tile);
      if constexpr (!Query) ox.fetch(out, s, base + tile);
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
      Row ar, br;
      ar.load(sa[16 * t + l].x, g);
      br.load(sb[16 * t + l].x, g);
      float d = 0.f, normalizer = 0.f;
      if constexpr (!Query) {
        Row o;
        o.load(so[16 * t + l].x, g);
        d = delta(br, o);
        const int row = base + 16 * t + l;
        if (!Tail || row < s.n) {
          normalizer = lse[s.stat(row)];
          // A nonfinite maximum makes the entire unmasked softmax row
          // undefined, including the finite keys contributing to dV.
          if (normalizer == INFINITY) normalizer = NAN;
        }
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        Acc score = xrow[r].dot(ar), dp = yrow[r].dot(br);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int index = g + 4 * i;
          const int j = t * 16 + index;
          float stat = Query ? row_lse[r] : __shfl(normalizer, index, 16);
          float diff = Query ? row_delta[r] : __shfl(d, index, 16);
          const bool valid = !Tail || base + j < s.n;
          float p = valid ? expf(score[i] * s.scale - stat) : 0.f;
          float ds = valid ? p * (dp[i] - diff) * s.scale : 0.f;
          result[r].add(ds, sa[j].x, l);
          if constexpr (!Query) values[r].add(p, sb[j].x, l);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int row = first + r * 16;
    if (!Tail || row < s.n) {
      result[r].store(dx + s.offset(row), g, 1.f);
      if constexpr (!Query) values[r].store(dv + s.offset(row), g, 1.f);
    }
  }
}
} // namespace tiled

struct PackedGradient final : sdk::Implementation<contracts::FlashAttnVarlenBackward> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!tiled::valid_stream(ctx))
      return Support::No("DTK attention gradient requires a stream on the active device");
    return Native::supports(ctx, a, v);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!tiled::domain<Contract>(ctx, a, v)) return Native{}.execute(ctx, a, v);
    constexpr int waves = 4;
    auto s = tiled::shape(a.q, v);
    auto launch = [&](auto query, auto tail) {
      constexpr bool dq = decltype(query)::value;
      // A full KV block can reuse the same Q, dO, O and row reduction
      // across 128 keys. Halve the streamed tile to contain register use.
      // Keep the smaller KV block when the final tile needs predicates.
      constexpr bool wide_kv = !dq && !decltype(tail)::value;
      constexpr int rows = dq || wide_kv ? 2 : 1;
      constexpr int tiles = wide_kv ? 1 : 2;
      constexpr int block_rows = rows * waves * 16;
      dim3 grid((s.n + block_rows - 1) / block_rows, s.heads);
      tiled::vjp<dq, rows, tiles, waves, decltype(tail)::value>
          <<<grid, waves * 64, 0, static_cast<Stream>(ctx.stream)>>>(
              tiled::read_pack(dq ? a.q : a.k), tiled::read_pack(dq ? a.grad_out : a.v),
              tiled::read_pack(dq ? a.k : a.q), tiled::read_pack(dq ? a.v : a.grad_out),
              tiled::read_pack(a.out), static_cast<const float *>(a.softmax_lse.data()),
              tiled::write_pack(dq ? a.dq : a.dk), tiled::write_pack(a.dv), s);
      check_launch();
    };
    auto submit = [&](auto tail) {
      launch(std::true_type{}, tail);
      launch(std::false_type{}, tail);
    };
    if (s.n % (waves * 32) || s.n % (tiles * 16)) submit(std::true_type{});
    else submit(std::false_type{});
  }
};
} // namespace
#else
using PackedGradient = Native;
#endif

INFINIOPS_IMPLEMENTATION(PRIMARY, PackedGradient)
