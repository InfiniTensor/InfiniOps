#include "../training_backend.h"
#include "../../../common/cuda_style/layer_norm_training/kernel.cuh"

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

constexpr int columns = 8, tile_rows = 128, tile_threads = 256;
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

template <class Op, class T, int Width>
class Vision final : public sdk::Implementation<Op> {
  void execute(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &attrs) override {
    static_assert(Width % threads == 0 && Width % columns == 0);
    const int rows = a.input.numel() / Width;
    const auto stream = static_cast<Backend::Stream>(ctx.stream);
    if constexpr (std::is_same_v<Op, F>) {
      vision_forward<T, Width><<<rows, threads, 0, stream>>>(
          ln::read<T>(a.input), ln::optional_read<T>(a.weight), ln::optional_read<T>(a.bias),
          ln::write<T>(a.out), ln::write<float>(a.mean), ln::write<float>(a.rstd), static_cast<float>(attrs.eps), a.input.size(-1));
      Backend::check_launch();
    } else {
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
std::unique_ptr<sdk::Kernel<Op>> vision(DataType dtype) {
  switch (dtype) {
    case DataType::kFloat32: return std::make_unique<Vision<Op, float, Width>>();
    case DataType::kFloat16: return std::make_unique<Vision<Op, __half, Width>>();
    case DataType::kBFloat16: return std::make_unique<Vision<Op, Backend::BFloat16, Width>>();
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
      [](const Context &, const typename Op::Args &a, const typename Op::Attrs &)
          -> std::unique_ptr<sdk::Kernel<Op>> {
        const auto width = a.input.size(-1);
        const auto rows = a.input.numel() / width;
        if (rows >= 128 && rows <= 65535) {
          if (width == 1024) return vision<Op, 1024>(a.input.dtype());
          if (width == 1152) return vision<Op, 1152>(a.input.dtype());
        }
        return std::make_unique<Generic>();
      }, Backend::device});
  registry.set_default<Op>(Backend::device, id);
}

struct hygon_dtk_layer_norm_training final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_layer_norm_training::publish(sdk::Registry &registry) {
  publish_op<F, ln::Forward<Backend, threads>>(registry, "hygon.dtk.layer_norm_training:");
  publish_op<B, ln::Backward<Backend>>(registry, "hygon.dtk.layer_norm_backward:");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_layer_norm_training)
