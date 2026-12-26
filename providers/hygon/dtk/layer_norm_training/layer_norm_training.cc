#include "../training_backend.h"
#ifdef INFINIOPS_HYGON_ONLINE_LAYER_NORM_TRAINING
#include <infini/ops/online.h>
#endif
#include "../../../common/cuda_style/layer_norm_training/kernel.cuh"

extern "C" int hipStreamGetDevice(void *, int *);

namespace {
using namespace infini::ops;
using Backend = hygon_training::Backend;
using F = contracts::LayerNormTraining;
using B = contracts::LayerNormBackward;
namespace ln = cuda_style::layer_norm_training;
constexpr int threads = 128;

// Keep the same strided Welford groups and merge order as row_welford.
// Full groups have equal counts at each level, so the merge ratio is 1/2.
template <class T, int Width>
__global__ void vision_forward(const T *x, const T *weight, const T *bias, T *out,
                               float *mean, float *rstd, float eps, int width) {
  static_assert(Width % threads == 0);
  constexpr int items = Width / threads;
  const int row = blockIdx.x, lane = threadIdx.x;
  const int base = row * Width + lane;
  float values[items], avg = 0, m2 = 0;
#pragma unroll
  for (int i = 0; i < items; ++i) {
    values[i] = static_cast<float>(x[base + i * threads]);
    const float delta = values[i] - avg;
    avg += delta / (i + 1);
    m2 = fmaf(delta, values[i] - avg, m2);
  }
  __shared__ float means[threads], moments[threads];
  means[lane] = avg;
  moments[lane] = m2;
  __syncthreads();
#pragma unroll
  for (int step = threads / 2; step; step /= 2) {
    if (lane < step) {
      const float delta = means[lane + step] - means[lane];
      const int count = Width / (2 * step);
      moments[lane] += moments[lane + step] + delta * delta * (count * 0.5f);
      means[lane] += delta * 0.5f;
    }
    __syncthreads();
  }
  avg = means[0];
  const float inv = rsqrtf(moments[0] / width + eps);
  if (!lane) {
    mean[row] = avg;
    rstd[row] = inv;
  }
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const int col = lane + i * threads;
    float y = (values[i] - avg) * inv;
    if (weight) y *= static_cast<float>(weight[col]);
    if (bias) y += static_cast<float>(bias[col]);
    out[base + i * threads] = static_cast<T>(y);
  }
}

// Keep 128 strided Welford groups but transfer adjacent BF16 values
// together. One 64-lane wave now owns a whole row.
using BF = Backend::BFloat16;
struct alignas(4) Pair { BF v[2]; };

// DTK BF16 rounds finite values to nearest-even and canonicalizes NaNs.
// Convert through the high bits so a pair can be stored in a single word.
__device__ BF round_bf16(float y) {
  const unsigned bits = __float_as_uint(y);
  const unsigned rounded = bits + 0x7fffu + ((bits >> 16) & 1);
  const unsigned short hi = (bits & 0x7fffffffu) > 0x7f800000u ? 0x7fff : rounded >> 16;
  BF result;
  __builtin_memcpy(&result, &hi, sizeof(hi));
  return result;
}

struct Moment {
  float avg, m2;
  __device__ void merge(float other_avg, float other_m2, int count) {
    const float delta = other_avg - avg;
    m2 += other_m2 + delta * delta * (count * 0.5f);
    avg += delta * 0.5f;
  }
};

template <int Width>
__global__ void paired_forward(const Pair *x, const Pair *weight, const Pair *bias,
                               Pair *__restrict__ out, float *__restrict__ mean,
                               float *__restrict__ rstd, float eps, int width) {
  constexpr int lanes = 64, items = Width / threads;
  static_assert(threads == 2 * lanes && Width % threads == 0);
  const int row = blockIdx.x, lane = threadIdx.x;
  const int base = row * lanes * items + lane;
  Pair wp[items], bp[items];
#pragma unroll
  for (int i = 0; i < items; ++i) {
    wp[i] = weight[lane + i * lanes];
    bp[i] = bias[lane + i * lanes];
  }
  Moment stats[2] = {};
  float values[items][2];
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const Pair input = x[base + i * lanes];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float value = values[i][j] = static_cast<float>(input.v[j]);
      const float delta = value - stats[j].avg;
      stats[j].avg += delta / (i + 1);
      stats[j].m2 = fmaf(delta, value - stats[j].avg, stats[j].m2);
    }
  }
  // Merge even and odd groups separately at original distances 64
  // through 2. The final distance-1 merge is local to lane zero.
#pragma unroll
  for (int step = lanes / 2; step; step /= 2) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      // Only lanes below step contribute to the root. For those lanes,
      // XOR with this power of two selects exactly lane + step.
      const float avg = Width == 1024 ? __shfl_xor(stats[j].avg, step, lanes)
                                      : __shfl_down(stats[j].avg, step, lanes);
      const float m2 = Width == 1024 ? __shfl_xor(stats[j].m2, step, lanes)
                                     : __shfl_down(stats[j].m2, step, lanes);
      stats[j].merge(avg, m2, items * lanes / (2 * step));
    }
  }
  stats[0].merge(stats[1].avg, stats[1].m2, items * lanes);
  const float avg = __shfl(stats[0].avg, 0, lanes);
  const float inv = rsqrtf(__shfl(stats[0].m2, 0, lanes) / width + eps);
  if (!lane) {
    mean[row] = avg;
    rstd[row] = inv;
  }
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const Pair w = wp[i], b = bp[i];
    Pair result;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      float y = (values[i][j] - avg) * inv;
      y *= static_cast<float>(w.v[j]);
      // DTK can contract even __fmul_rn with the bias add. Preserve
      // the separate FP32 rounding of the optional-affine path.
#if defined(__AMDGCN__)
      asm("" : "+v"(y));
#else
      volatile float rounded = y;
      y = rounded;
#endif
      y += static_cast<float>(b.v[j]);
      result.v[j] = round_bf16(y);
    }
    out[base + i * lanes] = result;
  }
}

// Load each value once in parallel. The two FP32 accumulators must consume
// columns in order: a tree can lose small residuals after cancellation.
template <class T, int Width>
__global__ void vision_dx(const T *dy, const T *x, const T *weight, const float *mean,
                          const float *rstd, T *dx, int width) {
  __shared__ float grad[Width], normalized[Width], products[Width], sum, dot;
  const int row = blockIdx.x, lane = threadIdx.x;
  const float avg = mean[row], inv = rstd[row];
#pragma unroll
  for (int col = lane; col < Width; col += threads) {
    const int index = row * Width + col;
    float g = static_cast<float>(dy[index]);
    if (weight) g *= static_cast<float>(weight[col]);
    grad[col] = g;
    normalized[col] = (static_cast<float>(x[index]) - avg) * inv;
    products[col] = g * normalized[col];
  }
  __syncthreads();
  if (!lane) {
    float s = 0, q = 0;
#pragma unroll 32
    for (int col = 0; col < Width; ++col) {
      s += grad[col];
      q += products[col];
    }
    sum = s;
    dot = q;
  }
  __syncthreads();
#pragma unroll
  for (int col = lane; col < Width; col += threads) {
    dx[row * Width + col] = static_cast<T>(inv * (grad[col] - (sum + normalized[col] * dot) / width));
  }
}

// Stage a small consecutive slice of the two reduction inputs at a time.
// Separate lanes consume each chain in column order, including across
// slices. Both g and normalized stay live for the final transform.
template <int Width>
__global__ void ordered_dx(const BF *dy, const BF *x, const BF *weight, const float *mean,
                           const float *rstd, BF *dx, int width) {
  constexpr int lanes = 64, items = Width / lanes, slice = 128;
  static_assert(Width % slice == 0);
  const int row = blockIdx.x, lane = threadIdx.x;
  const float avg = mean[row], inv = rstd[row];
  float grad[items], normalized[items];
  __shared__ float terms[2][slice], totals[2];
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const int col = lane + i * lanes, index = row * Width + col;
    float g = static_cast<float>(dy[index]);
    if (weight) g *= static_cast<float>(weight[col]);
    grad[i] = g;
    normalized[i] = (static_cast<float>(x[index]) - avg) * inv;
  }
  float total = 0;
#pragma unroll
  for (int start = 0; start < items; start += slice / lanes) {
#pragma unroll
    for (int i = 0; i < slice / lanes; ++i) {
      terms[0][lane + i * lanes] = grad[start + i];
      terms[1][lane + i * lanes] = grad[start + i] * normalized[start + i];
    }
    __syncthreads();
    if (lane < 2) {
#pragma unroll 64
      for (int col = 0; col < slice; ++col) total += terms[lane][col];
      if (start + slice / lanes == items) totals[lane] = total;
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const float value = inv * (grad[i] - (totals[0] + normalized[i] * totals[1]) / width);
    dx[row * Width + lane + i * lanes] = round_bf16(value);
  }
}

constexpr int columns = 8, tile_rows = 128, tile_threads = 256;
// Assign one lane per requested parameter and column. A constant trip
// count on full tiles lets DTK unroll the ordered FP32 additions. Only
// the last partial tile needs a bound on each chain.
template <int Width>
__global__ void ordered_params(const BF *dy, const BF *x, const float *mean, const float *rstd,
                               BF *dw, BF *db, int rows) {
  __shared__ float terms[2][tile_rows][columns];
  const int tid = threadIdx.x, lane = tid % columns, group = tid / columns;
  const int col = blockIdx.x * columns + lane;
  const bool active = group == 0 ? dw != nullptr : group == 1 && db != nullptr;
  float total = 0;
  for (int start = 0; start < rows; start += tile_rows) {
    const int valid = rows - start < tile_rows ? rows - start : tile_rows;
#pragma unroll
    for (int i = group; i < tile_rows; i += tile_threads / columns) {
      if (i < valid) {
        const int row = start + i, index = row * Width + col;
        const float g = static_cast<float>(dy[index]);
        if (dw) terms[0][i][lane] = g * (static_cast<float>(x[index]) - mean[row]) * rstd[row];
        if (db) terms[1][i][lane] = g;
      }
    }
    __syncthreads();
    if (active) {
      if (valid == tile_rows) {
#pragma unroll 64
        for (int i = 0; i < tile_rows; ++i) total += terms[group][i][lane];
      } else {
        for (int i = 0; i < valid; ++i) total += terms[group][i][lane];
      }
    }
    __syncthreads();
  }
  if (active) (group == 0 ? dw : db)[col] = round_bf16(total);
}

constexpr int param_columns = 16, param_threads = 512, param_rows = 4096;

// Both parameter gradients, complete tiles only. Fetch the next tile
// before consuming this one. Each chain still adds in ascending row
// order, with the full FP32 product rounded by the shared-memory store.
__global__ void __launch_bounds__(param_threads)
prefetched_params(const BF *dy, const BF *x, const float *mean, const float *rstd, BF *dw, BF *db) {
  constexpr int stride = param_threads / param_columns, items = tile_rows / stride;
  static_assert(tile_rows % stride == 0 && param_rows % tile_rows == 0);
  // A consumer reads four consecutive rows of its column together.
  constexpr int pack = 4;
  static_assert(tile_rows % pack == 0);
  __shared__ __align__(16) float terms[2][tile_rows / pack][param_columns][pack];
  const int lane = threadIdx.x % param_columns, group = threadIdx.x / param_columns;
  const int col = blockIdx.x * param_columns + lane;
  BF grads[items], inputs[items];
  float averages[items], inverses[items];
  auto load = [&](int start) {
#pragma unroll
    for (int j = 0; j < items; ++j) {
      const int row = start + group + j * stride, index = row * 1152 + col;
      grads[j] = dy[index];
      inputs[j] = x[index];
      averages[j] = mean[row];
      inverses[j] = rstd[row];
    }
  };

  float total = 0;
  load(0);
#pragma unroll 1
  for (int start = 0; start < param_rows; start += tile_rows) {
#pragma unroll
    for (int j = 0; j < items; ++j) {
      const int i = group + j * stride;
      const float g = static_cast<float>(grads[j]);
      terms[0][i / pack][lane][i % pack] = g * (static_cast<float>(inputs[j]) - averages[j]) * inverses[j];
      terms[1][i / pack][lane][i % pack] = g;
    }
    __syncthreads();
    if (start + tile_rows < param_rows) load(start + tile_rows);
    if (group < 2) {
#pragma unroll 32
      for (int i = 0; i < tile_rows; ++i) total += terms[group][i / pack][lane][i % pack];
    }
    __syncthreads();
  }
  if (group < 2) (group == 0 ? dw : db)[col] = round_bf16(total);
}

// Keep one accumulator per column across tiles. Staging each complete
// product also preserves the DTK baseline rounding before the addition.
template <class T>
__global__ void vision_params(const T *dy, const T *x, const float *mean, const float *rstd,
                              T *dw, T *db, int rows, int width) {
  __shared__ float grads[tile_rows][columns], products[tile_rows][columns];
  const int tid = threadIdx.x, lane = tid % columns;
  const int col = blockIdx.x * columns + lane;
  float weight_sum = 0, bias_sum = 0;
  for (int start = 0; start < rows; start += tile_rows) {
    const int valid = rows - start < tile_rows ? rows - start : tile_rows;
#pragma unroll
    for (int i = tid / columns; i < tile_rows; i += tile_threads / columns) {
      if (i < valid) {
        const int row = start + i, index = row * width + col;
        const float g = static_cast<float>(dy[index]);
        if (db) grads[i][lane] = g;
        if (dw) products[i][lane] = g * (static_cast<float>(x[index]) - mean[row]) * rstd[row];
      }
    }
    __syncthreads();
    if (tid < columns) {
#pragma unroll 32
      for (int i = 0; i < valid; ++i) {
        if (db) bias_sum += grads[i][lane];
        if (dw) weight_sum += products[i][lane];
      }
    }
    __syncthreads();
  }
  if (tid < columns) {
    if (dw) dw[col] = static_cast<T>(weight_sum);
    if (db) db[col] = static_cast<T>(bias_sum);
  }
}

bool pair_aligned(const F::Args &a) {
  if (!a.weight || !a.bias) return false;
  return (reinterpret_cast<std::uintptr_t>(a.input.data()) |
          reinterpret_cast<std::uintptr_t>(a.weight->data()) |
          reinterpret_cast<std::uintptr_t>(a.bias->data()) |
          reinterpret_cast<std::uintptr_t>(a.out.data())) % alignof(Pair) == 0;
}

template <class Op, class T, int Width, bool Paired = (Width == 1152)>
class Vision final : public sdk::Implementation<Op> {
  bool wave64_ = false;

public:
  explicit Vision(int device) {
    if constexpr (std::is_same_v<Op, F> && std::is_same_v<T, BF> && Paired) {
      cudaDeviceProp info{};
      wave64_ = cudaGetDeviceProperties(&info, device) == cudaSuccess && info.warpSize == 64;
    }
  }

  void execute(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &attrs) override {
    static_assert(Width % threads == 0 && Width % columns == 0);
    const int rows = a.input.numel() / Width;
    const auto stream = static_cast<Backend::Stream>(ctx.stream);
    if constexpr (std::is_same_v<Op, F>) {
      if constexpr (std::is_same_v<T, BF> && Paired) {
        // Address alignment may change across calls on the same plan.
        if (wave64_ && pair_aligned(a)) {
          paired_forward<Width><<<rows, 64, 0, stream>>>(
              ln::read<Pair>(a.input), ln::read<Pair>(*a.weight), ln::read<Pair>(*a.bias),
              ln::write<Pair>(a.out), ln::write<float>(a.mean), ln::write<float>(a.rstd),
              static_cast<float>(attrs.eps), a.input.size(-1));
          Backend::check_launch();
          return;
        }
      }
      vision_forward<T, Width><<<rows, threads, 0, stream>>>(
          ln::read<T>(a.input), ln::optional_read<T>(a.weight), ln::optional_read<T>(a.bias),
          ln::write<T>(a.out), ln::write<float>(a.mean), ln::write<float>(a.rstd), static_cast<float>(attrs.eps), a.input.size(-1));
      Backend::check_launch();
    } else {
      if constexpr (std::is_same_v<T, BF>) {
        if (rows >= 1024) {
          if (a.grad_input) {
            ordered_dx<Width><<<rows, 64, 0, stream>>>(
                ln::read<T>(a.grad_out), ln::read<T>(a.input), ln::optional_read<T>(a.weight),
                ln::read<float>(a.mean), ln::read<float>(a.rstd), ln::write<T>(*a.grad_input), a.input.size(-1));
            Backend::check_launch();
          }
          if constexpr (Width == 1152) {
            if (rows == param_rows && a.grad_weight && a.grad_bias) {
              prefetched_params<<<Width / param_columns, param_threads, 0, stream>>>(
                  ln::read<T>(a.grad_out), ln::read<T>(a.input), ln::read<float>(a.mean), ln::read<float>(a.rstd),
                  ln::write<T>(*a.grad_weight), ln::write<T>(*a.grad_bias));
              Backend::check_launch();
              return;
            }
          }
          if (a.grad_weight || a.grad_bias) {
            ordered_params<Width><<<Width / columns, tile_threads, 0, stream>>>(
                ln::read<T>(a.grad_out), ln::read<T>(a.input), ln::read<float>(a.mean), ln::read<float>(a.rstd),
                ln::optional_write<T>(a.grad_weight), ln::optional_write<T>(a.grad_bias), rows);
            Backend::check_launch();
          }
          return;
        }
      }
      if (a.grad_input) {
        // DTK contracts FP32 operations differently in the tiled dx kernel.
        // Preserve the original instruction sequence for that dtype.
        if constexpr (std::is_same_v<T, float>) {
          ln::input_grad_kernel<T><<<ln::blocks(rows), threads, 0, stream>>>(
              ln::read<T>(a.grad_out), ln::read<T>(a.input), ln::optional_read<T>(a.weight),
              ln::read<float>(a.mean), ln::read<float>(a.rstd), ln::write<T>(*a.grad_input), rows, a.input.size(-1));
        } else {
          vision_dx<T, Width><<<rows, threads, 0, stream>>>(
              ln::read<T>(a.grad_out), ln::read<T>(a.input), ln::optional_read<T>(a.weight),
              ln::read<float>(a.mean), ln::read<float>(a.rstd), ln::write<T>(*a.grad_input), a.input.size(-1));
        }
        Backend::check_launch();
      }
      if (a.grad_weight || a.grad_bias) {
        vision_params<T><<<Width / columns, tile_threads, 0, stream>>>(
            ln::read<T>(a.grad_out), ln::read<T>(a.input), ln::read<float>(a.mean), ln::read<float>(a.rstd),
            ln::optional_write<T>(a.grad_weight), ln::optional_write<T>(a.grad_bias), rows, Width);
        Backend::check_launch();
      }
    }
  }
};

template <class Op, int Width>
std::unique_ptr<sdk::Kernel<Op>> vision(DataType dtype, int device) {
  switch (dtype) {
    case DataType::kFloat32: return std::make_unique<Vision<Op, float, Width>>(device);
    case DataType::kFloat16: return std::make_unique<Vision<Op, __half, Width>>(device);
    case DataType::kBFloat16: return std::make_unique<Vision<Op, Backend::BFloat16, Width>>(device);
    default: throw std::invalid_argument("unsupported LayerNorm dtype");
  }
}

template <class Op, class Generic>
void publish_op(sdk::Registry &registry, const std::string &prefix) {
  const std::string id = prefix + Op::hash;
  registry.add<Op>({id, Op::hash,
      [](const Context &c, const typename Op::Args &a, const typename Op::Attrs &) {
        return ln::supported<Backend>(c, a);
      },
      [](const Context &c, const typename Op::Args &a, const typename Op::Attrs &)
          -> std::unique_ptr<sdk::Kernel<Op>> {
        const auto width = a.input.size(-1);
        const auto rows = a.input.numel() / width;
        if (rows >= 128 && rows <= 65535) {
          if (width == 1024) return vision<Op, 1024>(a.input.dtype(), c.device.index());
          if (width == 1152) return vision<Op, 1152>(a.input.dtype(), c.device.index());
        }
        return std::make_unique<Generic>();
      }, Backend::device});
  registry.set_default<Op>(Backend::device, id);
}

#ifdef INFINIOPS_HYGON_ONLINE_LAYER_NORM_TRAINING
// The explicit variant also accepts rebindings which fall back internally.
// Only sample bindings that can actually use the paired kernel. The SDK
// validates the full contract, stream and both providers before replacement.
bool online_forward(const sdk::Registry &registry, const Context &ctx, const F::Args &a,
                    const F::Attrs &attrs, const std::vector<std::string> &ids) {
  if (a.input.dtype() != DataType::kBFloat16 || !a.input.ndim() ||
      a.input.size(-1) != 1024 || !pair_aligned(a))
    return false;
  const auto rows = a.input.numel() / 1024;
  if (rows < 128 || rows > 65535 || !ctx.stream || !Backend::current(ctx))
    return false;
  int lanes = 0;
  if (cudaDeviceGetAttribute(&lanes, cudaDevAttrWarpSize, ctx.device.index()) != cudaSuccess ||
      lanes != 64)
    return false;
  return sdk::online::dispatch<F>(registry, ctx, a, attrs, ids);
}

#endif

struct hygon_dtk_layer_norm_training final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_layer_norm_training::publish(sdk::Registry &registry) {
  publish_op<F, ln::Forward<Backend, threads>>(registry, "hygon.dtk.layer_norm_training:");
  sdk::Provider<F> paired{
      std::string("hygon.dtk.layer_norm_training.paired:") + F::hash, F::hash,
      [](const Context &c, const F::Args &a, const F::Attrs &) {
        auto valid = ln::supported<Backend>(c, a);
        if (!valid) return valid;
        int owner = -1;
        if (hipStreamGetDevice(c.stream, &owner) != 0 || owner != c.device.index())
          return Support::No("LayerNorm requires a stream on the active Hygon device");
        if (a.input.dtype() != DataType::kBFloat16 || a.input.size(-1) != 1024 ||
            !a.weight || !a.bias)
          return Support::No("Paired LayerNorm requires BF16 width 1024 and both affine vectors");
        return Support::Yes();
      },
      [](const Context &c, const F::Args &a, const F::Attrs &) -> std::unique_ptr<sdk::Kernel<F>> {
        const auto rows = a.input.numel() / 1024;
        if (rows < 128 || rows > 65535)
          return std::make_unique<ln::Forward<Backend, threads>>();
        return std::make_unique<Vision<F, BF, 1024, true>>(c.device.index());
      }, Backend::device};
#ifdef INFINIOPS_HYGON_ONLINE_LAYER_NORM_TRAINING
  // Same path as a CANDIDATE leaf, keeping the public policy ID of this group.
  registry.add_challenger<F>(std::move(paired), online_forward);
#else
  registry.add_variant<F>(std::move(paired));
#endif
  publish_op<B, ln::Backward<Backend>>(registry, "hygon.dtk.layer_norm_backward:");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_layer_norm_training)
