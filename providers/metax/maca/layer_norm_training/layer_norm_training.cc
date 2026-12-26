#include "../training_backend.h"
#include "../../../common/cuda_style/layer_norm_training/kernel.cuh"

#include <cstdint>
#include <type_traits>

namespace {
using namespace infini::ops;
namespace common = cuda_style::layer_norm_training;
using Backend = metax_training::Backend;
using Forward = contracts::LayerNormTraining;
using Backward = contracts::LayerNormBackward;
constexpr int threads = 128;
constexpr int group = 32;

// All subgroups participate, including the second half of a MACA wave.
struct Pair {
  float a, b;
};

__device__ Pair down(Pair p, int step) {
  return {__shfl_down_sync(~0ULL, p.a, step, group),
          __shfl_down_sync(~0ULL, p.b, step, group)};
}

// Equal-size Welford partitions. Preserve the 128-lane tree and FP32
// centered moments, even for rows with a large common offset.
__device__ Pair merge(Pair x, Pair y, int count) {
  const float delta = y.a - x.a;
  return {x.a + delta * 0.5f, x.b + (y.b + delta * delta * (count * 0.5f))};
}

template <class T, int Width>
__global__ void normalize(const T *x, const T *weight, const T *bias, T *out,
                          float *mean, float *rstd, float eps) {
  static_assert(Width % threads == 0 && threads == 4 * group);
  constexpr int items = Width / threads;
  const int lane = threadIdx.x;
  const int row = blockIdx.x;
  const int base = row * Width + lane;
  float values[items];
  Pair m{};
#pragma unroll
  for (int i = 0; i < items; ++i) {
    values[i] = static_cast<float>(x[base + i * threads]);
    const float delta = values[i] - m.a;
    m.a += delta / (i + 1);
    m.b += delta * (values[i] - m.a);
  }

  __shared__ Pair partial[threads];
  partial[lane] = m;
  __syncthreads();
  // Repeat the final merge in each subgroup to avoid a broadcast barrier.
  const int j = lane % group;
  const auto lo = merge(partial[j], partial[j + 2 * group], items);
  const auto hi = merge(partial[j + group], partial[j + 3 * group], items);
  m = merge(lo, hi, 2 * items);
#pragma unroll
  for (int step = group / 2; step; step /= 2)
    m = merge(m, down(m, step), Width / (2 * step));
  const float avg = __shfl_sync(~0ULL, m.a, 0, group);
  const float inv = rsqrtf(__shfl_sync(~0ULL, m.b, 0, group) / Width + eps);
  if (!lane) {
    mean[row] = avg;
    rstd[row] = inv;
  }
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const int col = lane + i * threads;
    // Round each product before the optional bias, as in the generic path.
    float y = __fmul_rn(values[i] - avg, inv);
    if (weight) y = __fmul_rn(y, static_cast<float>(weight[col]));
    if (bias) y += static_cast<float>(bias[col]);
    out[row * Width + col] = static_cast<T>(y);
  }
}

// Stage consecutive columns cooperatively, then preserve the original
// left-to-right FP32 recurrence. A tree sum can overflow before cancellation.
template <class T, int Width>
__device__ __forceinline__ void input_row(const T *dy, const T *x, const T *weight,
                                          const float *mean, const float *rstd, T *dx, int row) {
  constexpr int items = Width / threads;
  const int lane = threadIdx.x;
  const float avg = mean[row], inv = rstd[row];
  float grad[items], norm[items];
  __shared__ Pair staged[Width];
  __shared__ Pair totals;
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const int col = lane + i * threads;
    const int k = row * Width + col;
    grad[i] = static_cast<float>(dy[k]);
    if (weight) grad[i] *= static_cast<float>(weight[col]);
    norm[i] = (static_cast<float>(x[k]) - avg) * inv;
    staged[col] = {grad[i], norm[i]};
  }
  __syncthreads();
  if (!lane) {
    Pair p{};
#pragma unroll 16
    for (int col = 0; col < Width; ++col) {
      const auto value = staged[col];
      p.a += value.a;
      p.b += value.a * value.b;
    }
    totals = p;
  }
  __syncthreads();
  const auto p = totals;
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const int k = row * Width + lane + i * threads;
    dx[k] = static_cast<T>(inv * (grad[i] - (p.a + norm[i] * p.b) / Width));
  }
}

template <class T, int Width>
__global__ void input_gradient(const T *dy, const T *x, const T *weight,
                               const float *mean, const float *rstd, T *dx) {
  input_row<T, Width>(dy, x, weight, mean, rstd, dx, blockIdx.x);
}

constexpr int lanes = 64;

// Each lane owns a complete column, including the non-multiple tail.
template <class T, int Width>
__global__ void affine_gradient(const T *dy, const T *x, const float *mean,
                                const float *rstd, T *dw, T *db, int rows) {
  static_assert(Width % lanes == 0);
  const int col = blockIdx.x * lanes + threadIdx.x;
  float weight_sum = 0.0f, bias_sum = 0.0f;
#pragma unroll 8
  for (int row = 0; row < rows; ++row) {
    const int k = row * Width + col;
    const float g = static_cast<float>(dy[k]);
    bias_sum += g;
    weight_sum += g * (static_cast<float>(x[k]) - mean[row]) * rstd[row];
  }
  if (dw) dw[col] = static_cast<T>(weight_sum);
  if (db) db[col] = static_cast<T>(bias_sum);
}

// A wave owns several rows. Broadcast consecutive pairs within each
// subgroup, keeping both FP32 recurrences in ascending column order.
template <class T, int Width, int Columns>
__device__ __forceinline__ void wave_rows(const T *dy, const T *x, const T *weight,
                                          const float *mean, const float *rstd, T *dx,
                                          int block) {
  constexpr int items = Width / Columns;
  const int row = block * (lanes / Columns) + threadIdx.x / Columns;
  const int lane = threadIdx.x % Columns;
  const float avg = mean[row], inv = rstd[row];
  Pair p{};
  constexpr int chunk = 12;
  static_assert(Width % (Columns * chunk) == 0 && lanes % Columns == 0);
  for (int base = 0; base < Width; base += chunk * Columns) {
    Pair values[chunk];
#pragma unroll
    for (int i = 0; i < chunk; ++i) {
      const int col = base + i * Columns + lane;
      const int k = row * Width + col;
      float g = static_cast<float>(dy[k]);
      if (weight) g *= static_cast<float>(weight[col]);
      values[i] = {g, (static_cast<float>(x[k]) - avg) * inv};
    }
#pragma unroll
    for (int i = 0; i < chunk; ++i) {
#pragma unroll
      for (int j = 0; j < Columns; ++j) {
        const float g = __shfl_sync(~0ULL, values[i].a, j, Columns);
        const float n = __shfl_sync(~0ULL, values[i].b, j, Columns);
        p.a += g;
        p.b += g * n;
      }
    }
  }
#pragma unroll 12
  for (int i = 0; i < items; ++i) {
    const int col = lane + i * Columns;
    const int k = row * Width + col;
    float g = static_cast<float>(dy[k]);
    if (weight) g *= static_cast<float>(weight[col]);
    const float n = (static_cast<float>(x[k]) - avg) * inv;
    dx[k] = static_cast<T>(inv * (g - (p.a + n * p.b) / Width));
  }
}

constexpr int vision_columns = 8;
constexpr int vision_rows = lanes / vision_columns;
static_assert(4096 % vision_rows == 0);

template <class T>
__global__ void vision_input(const T *dy, const T *x, const T *weight,
                             const float *mean, const float *rstd, T *dx) {
  wave_rows<T, 1152, vision_columns>(dy, x, weight, mean, rstd, dx, blockIdx.x);
}

// Only the 1024-wide fused path still needs a two-wave row block.
// The 1152-wide path shares the parameter-only tiling.
template <bool WideBlock>
constexpr int columns_per_wave = WideBlock ? 32 : 8;

template <class T, int Width, int Rows, bool WithInput, bool BiasOnly>
__global__ void backward_columns(const T *dy, const T *x, const T *weight,
                                 const float *mean, const float *rstd, T *dx,
                                 T *dw, T *db) {
  constexpr bool wide_block = WithInput && Width != 1152;
  constexpr int columns = columns_per_wave<wide_block>;
  constexpr int stripes = lanes / columns;
  constexpr int items = wide_block ? 8 : 4;
  constexpr int tile = items * stripes;
  constexpr int waves = wide_block ? threads / lanes : 1;
  constexpr int blocks = Width / (columns * waves);
  static_assert(Width % (columns * waves) == 0 && Rows % tile <= 1);
  // dX and the two parameters have disjoint destinations. No block
  // consumes another block's result.
  if constexpr (WithInput) {
    if (blockIdx.x >= blocks) {
      if constexpr (Width == 1152)
        wave_rows<T, Width, vision_columns>(dy, x, weight, mean, rstd, dx, blockIdx.x - blocks);
      else
        input_row<T, Width>(dy, x, weight, mean, rstd, dx, blockIdx.x - blocks);
      return;
    }
  }
  const int stripe = (threadIdx.x % lanes) / columns;
  const int lane = threadIdx.x % columns;
  const int col = (blockIdx.x * waves + threadIdx.x / lanes) * columns + lane;
  float weight_sum = 0.0f, bias_sum = 0.0f;
  for (int base = 0; base < Rows / tile * tile; base += tile) {
    float grad[items], product[items];
#pragma unroll
    for (int j = 0; j < items; ++j) {
      const int row = base + j * stripes + stripe;
      const int k = row * Width + col;
      grad[j] = static_cast<float>(dy[k]);
      if constexpr (!BiasOnly)
        product[j] = grad[j] * (static_cast<float>(x[k]) - mean[row]);
    }
    // Every lane participates. Preserve the original FP32 order for
    // each column, including the final multiply in the accumulation.
#pragma unroll
    for (int j = 0; j < items; ++j) {
#pragma unroll
      for (int t = 0; t < stripes; ++t) {
        const int src = t * columns + lane;
        bias_sum += __shfl_sync(~0ULL, grad[j], src, lanes);
        if constexpr (!BiasOnly)
          weight_sum += __shfl_sync(~0ULL, product[j], src, lanes) * rstd[base + j * stripes + t];
      }
    }
  }
  if (stripe) return;
  if constexpr (Rows % tile) {
    const int k = (Rows - 1) * Width + col;
    const float g = static_cast<float>(dy[k]);
    bias_sum += g;
    if constexpr (!BiasOnly)
      weight_sum += g * (static_cast<float>(x[k]) - mean[Rows - 1]) * rstd[Rows - 1];
  }
  if constexpr (!BiasOnly) dw[col] = static_cast<T>(weight_sum);
  if (db) db[col] = static_cast<T>(bias_sum);
}

using BF = Backend::BFloat16;
#include "vision_backward.cuh"

struct alignas(8) Quad {
  BF v[4];
};

__device__ Quad load_quad(const BF *src) {
  Quad result;
  __builtin_memcpy(&result, __builtin_assume_aligned(src, alignof(Quad)), sizeof(result));
  return result;
}

__device__ void apply_quad(BF *dst, Quad x, Quad weight, Quad bias, float avg, float inv) {
  Quad out;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float y = __fmul_rn(static_cast<float>(x.v[i]) - avg, inv);
    out.v[i] = BF(__fmul_rn(y, static_cast<float>(weight.v[i])) + static_cast<float>(bias.v[i]));
  }
  __builtin_memcpy(__builtin_assume_aligned(dst, alignof(Quad)), &out, sizeof(out));
}

// The 4096-wide row needs 32 values per lane. Coalesce loads/stores
// in groups of four, and stage the original column order for Welford.
__global__ void wide_forward(const BF *x, const BF *weight, const BF *bias, BF *out,
                             float *mean, float *rstd, float eps) {
  constexpr int width = 4096, items = width / threads, packs = items / 4;
  const int lane = threadIdx.x;
  const int row = blockIdx.x;
  alignas(8) __shared__ std::uint16_t tile[width];
  Quad values[packs], gamma[packs], beta[packs];
#pragma unroll
  for (int i = 0; i < packs; ++i) {
    const int col = (i * threads + lane) * 4;
    values[i] = load_quad(x + row * width + col);
    __builtin_memcpy(tile + col, &values[i], sizeof(Quad));
    gamma[i] = load_quad(weight + col);
    beta[i] = load_quad(bias + col);
  }
  __syncthreads();
  Pair m{};
#pragma unroll
  for (int i = 0; i < items; ++i) {
    BF value;
    __builtin_memcpy(&value, tile + lane + i * threads, sizeof(value));
    const float v = static_cast<float>(value);
    const float delta = v - m.a;
    m.a += delta / (i + 1);
    m.b += delta * (v - m.a);
  }
  __shared__ Pair partial[threads];
  partial[lane] = m;
  __syncthreads();
  const int j = lane % group;
  const auto lo = merge(partial[j], partial[j + 2 * group], items);
  const auto hi = merge(partial[j + group], partial[j + 3 * group], items);
  m = merge(lo, hi, 2 * items);
#pragma unroll
  for (int step = group / 2; step; step /= 2)
    m = merge(m, down(m, step), width / (2 * step));
  const float avg = __shfl_sync(~0ULL, m.a, 0, group);
  const float inv = rsqrtf(__shfl_sync(~0ULL, m.b, 0, group) / width + eps);
  if (!lane) {
    mean[row] = avg;
    rstd[row] = inv;
  }
#pragma unroll
  for (int i = 0; i < packs; ++i)
    apply_quad(out + row * width + (i * threads + lane) * 4, values[i], gamma[i], beta[i], avg, inv);
}

#include "packed_forward.cuh"

template <class Op, class T, int Width, bool Packed = false>
class RowPlan final : public sdk::Implementation<Op> {
  void execute(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &attrs) override {
    using common::optional_read;
    using common::optional_write;
    using common::read;
    using common::write;
    const int rows = a.input.numel() / Width;
    const auto stream = static_cast<Backend::Stream>(ctx.stream);
    if constexpr (std::is_same_v<Op, Forward>) {
      if constexpr (Width == 4096 || Packed) {
        // The plan may be rebound to a different, element-aligned allocation.
        const auto x = read<T>(a.input);
        const auto w = optional_read<T>(a.weight);
        const auto b = optional_read<T>(a.bias);
        const auto y = write<T>(a.out);
        const auto addresses = reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(w) |
                               reinterpret_cast<std::uintptr_t>(b) | reinterpret_cast<std::uintptr_t>(y);
        if (w && b && addresses % alignof(Quad) == 0) {
          if constexpr (Packed) {
            packed_forward<Width><<<rows / 2, lanes, 0, stream>>>(
                x, w, b, y, write<float>(a.mean), write<float>(a.rstd), static_cast<float>(attrs.eps));
          } else {
            wide_forward<<<rows, threads, 0, stream>>>(
                x, w, b, y, write<float>(a.mean), write<float>(a.rstd), static_cast<float>(attrs.eps));
          }
          Backend::check_launch();
          return;
        }
        if constexpr (!Packed) {
          common::launch_forward<T, Backend, threads>(ctx, a, attrs);
          return;
        }
      }
      normalize<T, Width><<<rows, threads, 0, stream>>>(
          read<T>(a.input), optional_read<T>(a.weight), optional_read<T>(a.bias), write<T>(a.out),
          write<float>(a.mean), write<float>(a.rstd), static_cast<float>(attrs.eps));
      Backend::check_launch();
    } else {
      if constexpr (std::is_same_v<T, Backend::BFloat16>) {
        constexpr int target_rows = Width == 1152 ? 4096 : 1025;
        if constexpr (Width == 1152) {
          if (rows == target_rows && vision_backward::launch(stream, a)) return;
          if (rows == target_rows && a.grad_input && !a.grad_weight && !a.grad_bias) {
            vision_input<<<target_rows / vision_rows, lanes, 0, stream>>>(
                read<T>(a.grad_out), read<T>(a.input), optional_read<T>(a.weight),
                read<float>(a.mean), read<float>(a.rstd), write<T>(*a.grad_input));
            Backend::check_launch();
            return;
          }
        }
        if (rows == target_rows && (a.grad_weight || a.grad_bias)) {
          const auto launch = [&](auto with_input, auto bias_only) {
            constexpr bool dx = decltype(with_input)::value;
            constexpr bool wide_block = dx && Width != 1152;
            constexpr int block_size = wide_block ? threads : lanes;
            constexpr int columns = columns_per_wave<wide_block> * (block_size / lanes);
            constexpr int rows_per_block = Width == 1152 ? vision_rows : 1;
            constexpr int blocks = Width / columns + (dx ? target_rows / rows_per_block : 0);
            backward_columns<T, Width, target_rows, dx, decltype(bias_only)::value>
                <<<blocks, block_size, 0, stream>>>(
                    read<T>(a.grad_out), read<T>(a.input), optional_read<T>(a.weight),
                    read<float>(a.mean), read<float>(a.rstd), optional_write<T>(a.grad_input),
                    optional_write<T>(a.grad_weight), optional_write<T>(a.grad_bias));
          };
          if (a.grad_input) {
            if (a.grad_weight) launch(std::true_type{}, std::false_type{});
            else launch(std::true_type{}, std::true_type{});
          } else {
            if (a.grad_weight) launch(std::false_type{}, std::false_type{});
            else launch(std::false_type{}, std::true_type{});
          }
          Backend::check_launch();
          return;
        }
      }
      if (a.grad_input) {
        input_gradient<T, Width><<<rows, threads, 0, stream>>>(
            read<T>(a.grad_out), read<T>(a.input), optional_read<T>(a.weight),
            read<float>(a.mean), read<float>(a.rstd), write<T>(*a.grad_input));
        Backend::check_launch();
      }
      if (a.grad_weight || a.grad_bias) {
        affine_gradient<T, Width><<<Width / lanes, lanes, 0, stream>>>(
            read<T>(a.grad_out), read<T>(a.input), read<float>(a.mean), read<float>(a.rstd),
            optional_write<T>(a.grad_weight), optional_write<T>(a.grad_bias), rows);
        Backend::check_launch();
      }
    }
  }
};

// Share the existing BF16 row domain. Packed plans can rebind to any
// element-aligned address via the same normalize fallback.
bool bf16_rows(const Tensor &input) {
  const auto width = input.size(-1);
  const auto rows = input.numel() / width;
  return input.dtype() == DataType::kBFloat16 && (width == 1024 || width == 1152) &&
         rows >= 512 && rows <= 4096;
}

template <class Op, class Fallback, bool EnableFloat = false, bool Packed = false>
std::unique_ptr<sdk::Kernel<Op>> prepare(const Context &, const typename Op::Args &a,
                                         const typename Op::Attrs &) {
  // Contract validation guarantees dense, nonempty rows before preparation.
  const auto width = a.input.size(-1);
  const auto rows = a.input.numel() / width;
  if constexpr (std::is_same_v<Op, Forward>) {
    if (width == 4096 && (rows == 256 || rows == 1024 || rows == 4096) &&
        a.input.dtype() == DataType::kBFloat16 && a.weight && a.bias)
      return std::make_unique<RowPlan<Op, Backend::BFloat16, 4096>>();
  }
  if (bf16_rows(a.input)) {
    if (width == 1024) return std::make_unique<RowPlan<Op, BF, 1024, Packed>>();
    return std::make_unique<RowPlan<Op, BF, 1152, Packed>>();
  }
  if (EnableFloat && a.input.dtype() == DataType::kFloat32 && rows >= 512 && rows <= 4096) {
    if (width == 1024) return std::make_unique<RowPlan<Op, float, 1024>>();
    if (width == 1152) return std::make_unique<RowPlan<Op, float, 1152>>();
  }
  return std::make_unique<Fallback>();
}

struct metax_maca_layer_norm_training final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_layer_norm_training::publish(sdk::Registry &registry) {
  constexpr auto device = Backend::device;
  const auto f = std::string("metax.maca.layer_norm_training:") + Forward::hash;
  const auto b = std::string("metax.maca.layer_norm_backward:") + Backward::hash;
  const auto forward = [](const Context &ctx, const Forward::Args &a, const Forward::Attrs &) {
    return common::supported<Backend>(ctx, a);
  };
  const auto backward = [](const Context &ctx, const Backward::Args &a, const Backward::Attrs &) {
    return common::supported<Backend>(ctx, a);
  };
  using GenericForward = common::Forward<Backend, 128>;
  using GenericBackward = common::Backward<Backend>;
  registry.add<Forward>({f, Forward::hash, forward, prepare<Forward, GenericForward>, device});
  registry.add<Backward>({b, Backward::hash, backward, prepare<Backward, GenericBackward>, device});
  registry.set_default<Forward>(device, f);
  registry.set_default<Backward>(device, b);
  // Explicit only until device qualification of the packed reduction.
  registry.add_variant<Forward>({
      std::string("metax.maca.layer_norm_training.packed:") + Forward::hash, Forward::hash,
      [](const Context &ctx, const Forward::Args &a, const Forward::Attrs &) {
        auto status = common::supported<Backend>(ctx, a);
        if (!status) return status;
        if (!bf16_rows(a.input) || !a.weight || !a.bias || (a.input.numel() / a.input.size(-1)) % 2)
          return Support::No("packed LayerNorm requires even BF16 row pairs and both affine vectors");
        return Support::Yes();
      },
      prepare<Forward, GenericForward, false, true>, device});
  // FP32 dX and bias-only Y may round differently from the generic kernels.
  // Keep their original path unless the caller explicitly selects rows.
  registry.add_variant<Forward>({std::string("metax.maca.layer_norm_training.rows:") + Forward::hash,
                                 Forward::hash, forward, prepare<Forward, GenericForward, true>, device});
  registry.add_variant<Backward>({std::string("metax.maca.layer_norm_backward.rows:") + Backward::hash,
                                  Backward::hash, backward, prepare<Backward, GenericBackward, true>, device});
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_layer_norm_training)
