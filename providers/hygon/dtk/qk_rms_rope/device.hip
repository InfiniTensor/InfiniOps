#include <hip/hip_runtime.h>
#include <cstring>
#include <stdexcept>
#include "device.h"
#include "../../../common/aten/operators/gpu/bfloat16.h"

namespace infini::ops::hygon_qkr {
namespace {
using aten_ops::gpu::widen;
using aten_ops::gpu::narrow;
constexpr int wave = 64, threads = 256, columns = 8;

__device__ __forceinline__ float bf(float v) { return widen(narrow(v)); }

// As in the reference DTK reduction, combine columns D/2 apart first,
// then D/4, etc. Each wave owns all halves and all rounding points.
template<int D>
__device__ __forceinline__ float mean(float (&v)[D / wave]) {
  float sum;
  if constexpr (D == 256) sum = (v[0] + v[2]) + (v[1] + v[3]);
  else if constexpr (D == 128) sum = v[0] + v[1];
  else sum = v[0];
#pragma unroll
  for (int h = wave / 2; h; h >>= 1) sum += __shfl_xor(sum, h, wave);
  return sum / D;
}

// The DTK shared reduction selects the right operand when both inputs
// are NaNs. Compilers may commute additions, so resolve payloads only
// on exceptional rows. A square of a finite value cannot produce NaN.
template<int D>
__device__ __forceinline__ float saved_nan(const float (&x)[D / wave]) {
  float winner = x[0];
#pragma unroll
  for (int i = 1; i < D / wave; ++i) {
    const int j = D == 256 ? (i >> 1) + (i % 2) * 2 : i;
    if (isnan(x[j])) winner = x[j];
  }
#pragma unroll
  for (int h = wave / 2; h; h >>= 1) {
    float peer = __shfl_xor(winner, h, wave);
    if (isnan(peer)) winner = peer;
  }
  return __uint_as_float(__float_as_uint(winner) | 0x00400000u);
}

// The adjoint takes the sine from the *partner* column. Tables may
// already encode non-monotone positions and distinct left/right values.
template<bool Backward>
__device__ __forceinline__ float rotate(float x, float partner, float c, float s, bool left) {
  const float p = bf(x * c), z = bf(partner * s);
  return bf(left == Backward ? p + z : p - z);
}

template<int D, int R, bool Backward, bool Flat>
__device__ __forceinline__ void row_kernel(const Projection &a, int row) {
  constexpr int items = D / wave;
  const int lane = threadIdx.x % wave;
  const int token = row / a.heads, head = row - token * a.heads;
  const int src = Flat ? row * a.pitch : token * a.token_stride + head * a.pitch;
  const int grad = Flat ? row * D : token * a.dy_token_stride + head * a.dy_pitch;
  const int pos = token * R;
  const float saved = Backward ? a.inverse[row] : 0.f;
  float x[items], g[items], dot[items], w[items];
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const int col = lane + i * wave;
    x[i] = widen(a.x[src + col]);
    w[i] = widen(a.weight[col]);
    if constexpr (Backward) g[i] = widen(a.dy[grad + col]);
    else dot[i] = x[i] * x[i];
  }
  float r = saved;
  if constexpr (!Backward) {
    r = rsqrtf(mean<D>(dot) + a.eps);
    if (isnan(r)) r = saved_nan<D>(x);
    if (lane == 0) a.inverse[row] = r;
#pragma unroll
    for (int i = 0; i < items; ++i) {
      const float u = x[i] * r;
      g[i] = a.offset ? bf(u * (1.f + w[i])) : bf(bf(u) * w[i]);
    }
  }
  if constexpr (R <= wave) {
    const int other = lane ^ (R / 2);
    const float partner = __shfl_xor(g[0], R / 2, wave);
    if (lane < R)
      g[0] = rotate<Backward>(g[0], partner, widen(a.cosine[pos + lane]),
                              widen(a.sine[pos + (Backward ? other : lane)]), lane < R / 2);
  } else {
#pragma unroll
    for (int i = 0; i < items / 2; ++i) {
      const int l = pos + lane + i * wave, h = l + R / 2;
      const float left = g[i], right = g[i + items / 2];
      g[i] = rotate<Backward>(left, right, widen(a.cosine[l]), widen(a.sine[Backward ? h : l]), true);
      g[i + items / 2] = rotate<Backward>(right, left, widen(a.cosine[h]), widen(a.sine[Backward ? l : h]), false);
    }
  }
  if constexpr (Backward) {
#pragma unroll
    for (int i = 0; i < items; ++i) {
      x[i] *= saved;
      g[i] = a.offset ? g[i] * (1.f + w[i]) : bf(g[i] * w[i]);
      // A single-column DTK lane starts at +0. Keep its product
      // rounded before the first pairwise sum in mean().
      dot[i] = fmaf(x[i], g[i], 0.f);
    }
    const float proj = mean<D>(dot);
#pragma unroll
    for (int i = 0; i < items; ++i) g[i] = saved * fmaf(-proj, x[i], g[i]);
  }
#pragma unroll
  for (int i = 0; i < items; ++i) a.out[row * D + lane + i * wave] = narrow(g[i]);
}

struct Side {
  Projection a;
  int parts;
  float *partial;
};

// Keep the 32-lane, 256-row partition of the general implementation.
// The first set of blocks shares a launch with dX. No atomic adds or
// activation-sized temporaries. Each final block owns its output columns.
template<int D, int R, bool Final, bool Flat = true>
__device__ __forceinline__ void weight(const Side &side, int block) {
  const auto &a = side.a;
  const int part = block / (D / columns);
  const int col = block % (D / columns) * columns + threadIdx.x % columns;
  const int lane = threadIdx.x / columns;
  const int begin = Final ? 0 : part * 256;
  const int end = Final ? side.parts : (side.parts == 1 ? a.rows : min(begin + 256, a.rows));
  float sum = 0.f;
  for (int row = begin + lane; row < end; row += threads / columns) {
    if constexpr (Final) {
      sum += side.partial[row * D + col];
    } else {
      const int token = row / a.heads, head = row - token * a.heads;
      const int src = Flat ? row * a.pitch : token * a.token_stride + head * a.pitch;
      const int grad = Flat ? row * D : token * a.dy_token_stride + head * a.dy_pitch;
      float dy = widen(a.dy[grad + col]);
      if (col < R) {
        const bool left = col < R / 2;
        const int other = col + (left ? R / 2 : -R / 2);
        const int pos = token * R;
        dy = rotate<true>(dy, widen(a.dy[grad + other]), widen(a.cosine[pos + col]),
                          widen(a.sine[pos + other]), left);
      }
      const float u = widen(a.x[src + col]) * a.inverse[row];
      sum += dy * (a.offset ? u : bf(u));
    }
  }
  __shared__ float tile[threads];
  tile[threadIdx.x] = sum;
  __syncthreads();
#pragma unroll
  for (int step = threads / 2; step >= columns; step >>= 1) {
    if (threadIdx.x < step) tile[threadIdx.x] += tile[threadIdx.x + step];
    __syncthreads();
  }
  if (!lane) {
    if (Final || side.parts == 1) a.dw[col] = narrow(tile[threadIdx.x]);
    else side.partial[part * D + col] = tile[threadIdx.x];
  }
}

template<int D, int R, bool Backward, bool Flat>
__global__ __launch_bounds__(threads) void heads(Side q, Side k, int qblocks, int weights) {
  const int block = blockIdx.x;
  if constexpr (Backward) {
    if (block < weights) {
      if (block < qblocks) weight<D, R, false, Flat>(q, block);
      else weight<D, R, false, Flat>(k, block - qblocks);
      return;
    }
  }
  const int row = (block - weights) * (threads / wave) + threadIdx.x / wave;
  if (row < q.a.rows) row_kernel<D, R, Backward, Flat>(q.a, row);
  else if (row < q.a.rows + k.a.rows) row_kernel<D, R, Backward, Flat>(k.a, row - q.a.rows);
}

template<int D>
__global__ void finish(Side q, Side k, int first) {
  if (blockIdx.x < first) weight<D, D, true>(q, blockIdx.x);
  else weight<D, D, true>(k, blockIdx.x - first);
}

void check() {
  const auto status = hipPeekAtLastError();
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

template<int D, int R, bool Flat>
void submit(Side q, Side k, hipStream_t s) {
  constexpr int tiles = D / columns;
  const int blocks = (q.a.rows + k.a.rows + threads / wave - 1) / (threads / wave);
  if (!q.a.dy) {
    heads<D, R, false, Flat><<<blocks, threads, 0, s>>>(q, k, 0, 0);
    check();
    return;
  }
  const int first = q.a.dw ? tiles * q.parts : 0;
  const int weights = first + (k.a.dw ? tiles * k.parts : 0);
  heads<D, R, true, Flat><<<blocks + weights, threads, 0, s>>>(q, k, first, weights);
  check();
  const int finals = tiles * (int(q.parts > 1) + int(k.parts > 1));
  if (finals) {
    finish<D><<<finals, threads, 0, s>>>(q, k, q.parts > 1 ? tiles : 0);
    check();
  }
}

template<int D, int R>
void dispatch(Side q, Side k, hipStream_t s) {
  if (q.a.flat() && k.a.flat()) submit<D, R, true>(q, k, s);
  else submit<D, R, false>(q, k, s);
}

template<int D>
void rotate_prefix(Side q, Side k, hipStream_t s) {
  if (q.a.rotary == 32) dispatch<D, 32>(q, k, s);
  else if (q.a.rotary == wave) dispatch<D, wave>(q, k, s);
  else dispatch<D, D>(q, k, s);
}
} // namespace

bool supported_device(int index) {
  hipDeviceProp_t info{};
  if (hipGetDeviceProperties(&info, index) != hipSuccess ||
      info.warpSize != wave || info.maxThreadsPerBlock < threads) return false;
  // DTK may append feature qualifiers such as :xnack-. Match the
  // complete ISA name rather than a substring of the marketing name.
  return std::strncmp(info.gcnArchName, "gfx936", 6) == 0 &&
         (info.gcnArchName[6] == '\0' || info.gcnArchName[6] == ':');
}

void launch(Projection q, Projection k, float *partial, void *stream) {
  const auto s = static_cast<hipStream_t>(stream);
  const Side qs{q, q.parts(), partial};
  if (qs.parts > 1) partial += qs.parts * q.width;
  const Side ks{k, k.parts(), partial};
  if (q.width == 64) rotate_prefix<64>(qs, ks, s);
  else if (q.width == 128) rotate_prefix<128>(qs, ks, s);
  else rotate_prefix<256>(qs, ks, s);
}
} // namespace infini::ops::hygon_qkr
