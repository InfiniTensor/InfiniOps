// Included inside the MetaX training LayerNorm provider.
namespace vision_backward {
constexpr int rows = 4096;
constexpr int width = 1152;
constexpr int row_group = 4;
constexpr int pack_size = 8;
constexpr int row_blocks = rows / (lanes / row_group);
struct alignas(16) Pack {
  BF v[pack_size];
};

__device__ Pack load(const BF *p) {
  Pack x;
  __builtin_memcpy(&x, __builtin_assume_aligned(p, alignof(Pack)), sizeof(x));
  return x;
}

// Four lanes read 32 adjacent elements. Broadcast packs in lane order,
// then visit their elements in order, preserving the scalar FP32 recurrence.
__device__ __forceinline__ void input(int block, const BF *dy, const BF *x, const BF *weight,
                                       const float *mean, const float *rstd, BF *dx) {
  constexpr int step = row_group * pack_size;
  constexpr int chunk = 3;
  static_assert(width % (step * chunk) == 0);
  const int row = block * (lanes / row_group) + threadIdx.x / row_group;
  const int lane_offset = threadIdx.x % row_group * pack_size;
  const float avg = mean[row], inv = rstd[row];
  Pair sums{};
  for (int base = 0; base < width; base += chunk * step) {
    Pair values[chunk][pack_size];
#pragma unroll
    for (int i = 0; i < chunk; ++i) {
      const int col = base + i * step + lane_offset;
      const int k = row * width + col;
      const Pack g = load(dy + k), v = load(x + k), w = load(weight + col);
#pragma unroll
      for (int j = 0; j < pack_size; ++j)
        values[i][j] = {float(g.v[j]) * float(w.v[j]), (float(v.v[j]) - avg) * inv};
    }
#pragma unroll
    for (int i = 0; i < chunk; ++i) {
#pragma unroll
      for (int src = 0; src < row_group; ++src) {
#pragma unroll
        for (int j = 0; j < pack_size; ++j) {
          const float g = __shfl_sync(~0ULL, values[i][j].a, src, row_group);
          const float n = __shfl_sync(~0ULL, values[i][j].b, src, row_group);
          sums.a += g;
          sums.b += g * n;
        }
      }
    }
  }
#pragma unroll 3
  for (int col = lane_offset; col < width; col += step) {
    const int k = row * width + col;
    const Pack g = load(dy + k), v = load(x + k), w = load(weight + col);
    Pack out;
#pragma unroll
    for (int j = 0; j < pack_size; ++j) {
      const float grad = float(g.v[j]) * float(w.v[j]);
      const float norm = (float(v.v[j]) - avg) * inv;
      out.v[j] = BF(inv * (grad - (sums.a + norm * sums.b) / width));
    }
    __builtin_memcpy(__builtin_assume_aligned(dx + k, alignof(Pack)), &out, sizeof(out));
  }
}

// Independent waves trade a second dY read for a single ordered accumulator.
// dW consumes consecutive saved scales in exactly the original multiply-add.
template <bool Bias, int Columns, int Items>
__device__ __forceinline__ void parameter(int block, const BF *dy, const BF *x, const float *mean,
                                           const float *rstd, BF *out) {
  constexpr int stripes = lanes / Columns;
  constexpr int tile = stripes * Items;
  static_assert(lanes % Columns == 0 && width % Columns == 0 && rows % tile == 0);
  const int stripe = threadIdx.x / Columns;
  const int lane = threadIdx.x % Columns;
  const int col = block * Columns + lane;
  float sum = 0.f;
  for (int base = 0; base < rows; base += tile) {
    float values[Items];
#pragma unroll
    for (int i = 0; i < Items; ++i) {
      const int row = base + i * stripes + stripe;
      const int k = row * width + col;
      values[i] = float(dy[k]);
      if constexpr (!Bias) values[i] *= float(x[k]) - mean[row];
    }
    alignas(16) float scales[tile];
    if constexpr (!Bias)
      __builtin_memcpy(scales, __builtin_assume_aligned(rstd + base, 16), sizeof(scales));
#pragma unroll
    for (int i = 0; i < Items; ++i) {
#pragma unroll
      for (int t = 0; t < stripes; ++t) {
        const float v = __shfl_sync(~0ULL, values[i], t * Columns + lane, lanes);
        if constexpr (Bias) sum += v;
        else sum += v * scales[i * stripes + t];
      }
    }
  }
  if (!stripe) out[col] = BF(sum);
}

template <bool WithInput>
constexpr int weight_columns = WithInput ? 8 : 4;

template <bool WithWeight>
constexpr int bias_columns = WithWeight ? 16 : 8;

template <bool WithInput, bool WithWeight, bool WithBias>
__global__ void backward(const BF *dy, const BF *x, const BF *weight, const float *mean,
                         const float *rstd, BF *dx, BF *dw, BF *db) {
  constexpr int wc = weight_columns<WithInput>, bc = bias_columns<WithWeight>;
  int block = blockIdx.x;
  if constexpr (WithWeight) {
    if (block < width / wc) {
      parameter<false, wc, wc>(block, dy, x, mean, rstd, dw);
      return;
    }
    block -= width / wc;
  }
  if constexpr (WithBias) {
    if (block < width / bc) {
      parameter<true, bc, 256 / bc>(block, dy, x, mean, rstd, db);
      return;
    }
    block -= width / bc;
  }
  if constexpr (WithInput) input(block, dy, x, weight, mean, rstd, dx);
}

bool launch(Backend::Stream stream, const Backward::Args &a) {
  const auto dy = common::read<BF>(a.grad_out);
  const auto x = common::read<BF>(a.input);
  const auto w = common::optional_read<BF>(a.weight);
  const auto inv = common::read<float>(a.rstd);
  const auto dx = common::optional_write<BF>(a.grad_input);
  const auto dw = common::optional_write<BF>(a.grad_weight);
  const auto db = common::optional_write<BF>(a.grad_bias);
  // A plan may be rebound to different offsets on every submission.
  const auto aligned = [](const void *p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; };
  if (dx && (!w || !aligned(x) || !aligned(dy) || !aligned(w) || !aligned(dx))) return false;
  if (dw && !aligned(inv)) return false;
  const auto submit = [&](auto has_x, auto has_w, auto has_b) {
    constexpr bool input = decltype(has_x)::value;
    constexpr bool weight = decltype(has_w)::value;
    constexpr bool bias = decltype(has_b)::value;
    constexpr int blocks = (input ? row_blocks : 0) + (weight ? width / weight_columns<input> : 0) +
                           (bias ? width / bias_columns<weight> : 0);
    backward<input, weight, bias><<<blocks, lanes, 0, stream>>>(
        dy, x, w, common::read<float>(a.mean), inv, dx, dw, db);
  };
  constexpr std::true_type yes{};
  constexpr std::false_type no{};
  const auto parameters = [&](auto input) {
    if (dw && db) submit(input, yes, yes);
    else if (dw) submit(input, yes, no);
    else submit(input, no, yes);
  };
  if (dx && !dw && !db) submit(yes, no, no);
  else if (dx) parameters(yes);
  else if (dw || db) parameters(no);
  else return false;
  Backend::check_launch();
  return true;
}
} // namespace vision_backward
