#ifndef INFINI_OPS_ILUVATAR_DEEPSEEK_V4_COMPRESS_KERNEL_H_
#define INFINI_OPS_ILUVATAR_DEEPSEEK_V4_COMPRESS_KERNEL_H_

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <string_view>
#include <type_traits>

#include "base/deepseek_v4_compress.h"
#include "native/cuda/iluvatar/caster.cuh"

namespace infini::ops {
namespace v4_compress_detail {

template <class T>
static __device__ void ReadSource(const T* projection, const float* state,
                                  const float* ape, int32_t source_id,
                                  size_t input_rows, size_t state_rows,
                                  size_t head_dim, size_t width,
                                  size_t position, size_t channel, bool overlap,
                                  bool checkpoint_ape, float& value,
                                  float& score, size_t row_stride = 0) {
  value = 0.0f;
  score = -INFINITY;
  const size_t base = (overlap && position >= 4 ? head_dim : 0) + channel;
  if (source_id >= 0 && static_cast<size_t>(source_id) < input_rows) {
    using Convert = Caster<Device::Type::kIluvatar>;
    const auto* source = projection + static_cast<size_t>(source_id) *
                                          (row_stride ? row_stride : width);
    value = Convert::template Cast<float>(source[base]);
    score = Convert::template Cast<float>(source[base + width / 2]);
  } else if (source_id < -1 &&
             static_cast<size_t>(-2LL - source_id) < state_rows) {
    const auto* source = state + static_cast<size_t>(-2LL - source_id) * width;
    value = source[base];
    score = source[base + width / 2];
  } else {
    return;
  }
  // The checkpoint stores the previous and current C4 bias halves side by side.
  const size_t ape_row =
      checkpoint_ape ? 2 * (position % 4) + (position >= 4) : position;
  score += ape[ape_row * head_dim + channel];
}

static __device__ float FastExp(float value) {
  return exp2f(value * 1.4426950408889634f);
}

template <class T, bool SkipEmpty>
static __global__ void Pool(const T* projection, const float* ape,
                            const int32_t* sources, const float* state, T* out,
                            size_t input_rows, size_t state_rows,
                            size_t output_rows, size_t head_dim, size_t window,
                            bool checkpoint_ape, bool exact_exp,
                            size_t row_stride) {
  using Convert = Caster<Device::Type::kIluvatar>;
  const size_t width = (window == 8 ? 4 : 2) * head_dim;
  for (size_t row = blockIdx.x; row < output_rows; row += gridDim.x) {
    if constexpr (SkipEmpty) {
      const bool slot_live =
          threadIdx.x < window && sources[row * window + threadIdx.x] != -1;
      if (!__syncthreads_or(slot_live)) {
        for (size_t channel = threadIdx.x; channel < head_dim;
             channel += blockDim.x) {
          out[row * head_dim + channel] = Convert::template Cast<T>(0.0f);
        }
        continue;
      }
    }
    for (size_t channel = threadIdx.x; channel < head_dim;
         channel += blockDim.x) {
      const auto load = [&](size_t pos, float& value, float& score) {
        ReadSource(projection, state, ape, sources[row * window + pos],
                   input_rows, state_rows, head_dim, width, pos, channel,
                   window == 8, checkpoint_ape, value, score, row_stride);
      };
      float maximum = -INFINITY;
      float sum = 0.0f;
      float total = 0.0f;
      if constexpr (std::is_same_v<T, float>) {
        // C4 uses one group. C128 merges sixteen groups of eight tokens.
        float group_maxima[16], group_sums[16], group_products[16];
        const size_t groups = window / 8;
        for (size_t group = 0; group < groups; ++group) {
          float values[8], scores[8], group_max = -INFINITY;
          for (size_t i = 0; i < 8; ++i) {
            load(group * 8 + i, values[i], scores[i]);
            group_max = fmaxf(group_max, scores[i]);
          }
          float group_sum = 0.0f, group_product = 0.0f;
          if (group_max != -INFINITY) {
            for (size_t i = 0; i < 8; ++i) {
              if (scores[i] == -INFINITY) continue;
              const float delta = scores[i] - group_max;
              const float weight = exact_exp && window == 8 && head_dim == 512
                                       ? expf(delta)
                                       : FastExp(delta);
              group_product = fmaf(values[i], weight, group_product);
              group_sum += weight;
            }
          }
          group_maxima[group] = group_max;
          group_sums[group] = group_sum;
          group_products[group] = group_product;
          maximum = fmaxf(maximum, group_max);
        }
        if (maximum != -INFINITY) {
          for (size_t group = 0; group < groups; ++group) {
            if (group_maxima[group] == -INFINITY) continue;
            const float weight = FastExp(group_maxima[group] - maximum);
            total = fmaf(group_products[group], weight, total);
            sum = fmaf(group_sums[group], weight, sum);
          }
        }
      } else {
        for (size_t pos = 0; pos < window; ++pos) {
          float value, score;
          load(pos, value, score);
          if (score == -INFINITY) continue;
          const float next_max = fmaxf(maximum, score);
          const float previous_weight =
              sum == 0.0f ? 0.0f : expf(maximum - next_max);
          const float weight = expf(score - next_max);
          total = total * previous_weight + weight * value;
          sum = sum * previous_weight + weight;
          maximum = next_max;
        }
      }
      out[row * head_dim + channel] =
          Convert::template Cast<T>(sum == 0.0f ? 0.0f : total / sum);
    }
  }
}

// Keep the reference eight-token reductions and the final merge in their
// original order. Split only independent groups and channel tiles.
static constexpr unsigned kC128ChannelsPerBlock = 32;
static constexpr unsigned kC128GroupWorkers = 8;
static constexpr unsigned kC128Groups = 16;
static constexpr unsigned kC128HeadDim = 512;
static constexpr unsigned kC128Window = 128;
static constexpr unsigned kC128Tiles = kC128HeadDim / kC128ChannelsPerBlock;

template <bool SkipEmpty>
static __global__ void PoolC128Short(const float* projection, const float* ape,
                                     const int32_t* sources, const float* state,
                                     float* out, size_t input_rows,
                                     size_t state_rows) {
  __shared__ float maxima[kC128Groups][kC128ChannelsPerBlock];
  __shared__ float sums[kC128Groups][kC128ChannelsPerBlock];
  __shared__ float products[kC128Groups][kC128ChannelsPerBlock];

  const size_t row = blockIdx.x / kC128Tiles;
  if constexpr (SkipEmpty) {
    const bool valid = threadIdx.x < kC128Window &&
                       sources[row * kC128Window + threadIdx.x] != -1;
    if (!__syncthreads_or(valid)) {
      if (threadIdx.x < kC128ChannelsPerBlock)
        out[blockIdx.x * kC128ChannelsPerBlock + threadIdx.x] = 0.0f;
      return;
    }
  }
  const unsigned channel_lane = threadIdx.x % kC128ChannelsPerBlock;
  const unsigned group_lane = threadIdx.x / kC128ChannelsPerBlock;
  const size_t channel =
      (blockIdx.x % kC128Tiles) * kC128ChannelsPerBlock + channel_lane;
  for (unsigned group = group_lane; group < kC128Groups;
       group += kC128GroupWorkers) {
    float values[8], scores[8], maximum = -INFINITY;
    for (unsigned i = 0; i < 8; ++i) {
      const size_t position = group * 8 + i;
      ReadSource(projection, state, ape, sources[row * kC128Window + position],
                 input_rows, state_rows, kC128HeadDim, 2 * kC128HeadDim,
                 position, channel, false, false, values[i], scores[i]);
      maximum = fmaxf(maximum, scores[i]);
    }
    float sum = 0.0f, product = 0.0f;
    if (maximum != -INFINITY) {
      for (unsigned i = 0; i < 8; ++i) {
        if (scores[i] == -INFINITY) continue;
        const float weight = FastExp(scores[i] - maximum);
        product = fmaf(values[i], weight, product);
        sum += weight;
      }
    }
    maxima[group][channel_lane] = maximum;
    sums[group][channel_lane] = sum;
    products[group][channel_lane] = product;
  }
  __syncthreads();

  if (group_lane != 0) return;
  float maximum = -INFINITY;
  for (unsigned group = 0; group < kC128Groups; ++group)
    maximum = fmaxf(maximum, maxima[group][channel_lane]);
  float total = 0.0f, sum = 0.0f;
  if (maximum != -INFINITY) {
    for (unsigned group = 0; group < kC128Groups; ++group) {
      const float group_max = maxima[group][channel_lane];
      if (group_max == -INFINITY) continue;
      const float weight = FastExp(group_max - maximum);
      total = fmaf(products[group][channel_lane], weight, total);
      sum = fmaf(sums[group][channel_lane], weight, sum);
    }
  }
  out[row * kC128HeadDim + channel] = sum == 0.0f ? 0.0f : total / sum;
}

// A C4 output consists of one group of eight values for each channel.
// A C4 window has just one group of eight. Split its independent
// channels while retaining the projection stride and the reference FP32
// accumulation, checkpoint bias order, and optional 512-channel expf.
template <unsigned Dim>
static __global__ void PoolC4Tile(const float* projection, const float* ape,
                                  const int32_t* sources, const float* state,
                                  float* out, size_t rows, size_t state_rows,
                                  bool checkpoint_ape, bool exact_exp,
                                  size_t row_stride) {
  constexpr unsigned tiles = Dim / 128;
  const unsigned row = blockIdx.x / tiles;
  const unsigned tile = (blockIdx.x % tiles) * 128;
  const unsigned ch = tile + threadIdx.x;
  const int32_t* ids = sources + row * 8;
  const bool valid = threadIdx.x < 8 && ids[threadIdx.x] != -1;
  if (!__syncthreads_or(valid)) {
    out[row * Dim + ch] = 0.0f;
    return;
  }
  float values[8], scores[8], maximum = -INFINITY;
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    ReadSource(projection, state, ape, ids[i], rows, state_rows, Dim, 4 * Dim,
               i, ch, true, checkpoint_ape, values[i], scores[i], row_stride);
    maximum = fmaxf(maximum, scores[i]);
  }
  float total = 0.0f, sum = 0.0f;
  if (maximum != -INFINITY) {
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      if (scores[i] == -INFINITY) continue;
      const float delta = scores[i] - maximum;
      const float weight =
          exact_exp && Dim == 512 ? expf(delta) : FastExp(delta);
      total = fmaf(values[i], weight, total);
      sum += weight;
    }
    const float merge = FastExp(maximum - maximum);
    total = fmaf(total, merge, 0.0f);
    sum = fmaf(sum, merge, 0.0f);
  }
  out[row * Dim + ch] = sum == 0.0f ? 0.0f : total / sum;
}

static inline bool wide_pool_flag(const char* name) {
  const char* p = std::getenv(name);
  return p && p[0] == '1' && p[1] == 0;
}

template <class T>
static __global__ void Update(const T* projection, const int32_t* slots,
                              float* state, size_t input_rows,
                              size_t state_rows, size_t width,
                              size_t row_stride) {
  for (size_t row = blockIdx.x; row < input_rows; row += gridDim.x) {
    const auto slot = slots[row];
    if (slot < 0 || static_cast<size_t>(slot) >= state_rows) continue;
    for (size_t col = threadIdx.x; col < width; col += blockDim.x) {
      state[static_cast<size_t>(slot) * width + col] =
          Caster<Device::Type::kIluvatar>::template Cast<float>(
              projection[row * row_stride + col]);
    }
  }
}

}  // namespace v4_compress_detail

template <>
class Operator<DeepseekV4Compress, Device::Type::kIluvatar>
    : public DeepseekV4Compress {
 public:
  static bool supports(const Tensor projection, const Tensor ape,
                       const Tensor sources, const Tensor slots,
                       const Tensor state, const Tensor out) {
    if (projection.device().type() != Device::Type::kIluvatar ||
        (projection.dtype() != DataType::kBFloat16 &&
         projection.dtype() != DataType::kFloat32) ||
        ape.dtype() != DataType::kFloat32 ||
        sources.dtype() != DataType::kInt32 ||
        slots.dtype() != DataType::kInt32 ||
        state.dtype() != DataType::kFloat32 ||
        out.dtype() != projection.dtype() || projection.ndim() != 2 ||
        ape.ndim() != 2 || sources.ndim() != 2 || state.ndim() != 2 ||
        out.ndim() != 2)
      return false;
    const auto window = sources.size(1), dim = out.size(1);
    if ((window != 8 && window != 128) || (dim != 128 && dim != 512) ||
        (window == 128 && dim != 512) || !projection.size(0) ||
        !state.size(0) || projection.size(1) != dim * (window == 8 ? 4 : 2) ||
        state.size(1) != projection.size(1) ||
        (!sources.size(0) &&
         (window != 128 || projection.dtype() != DataType::kFloat32 ||
          projection.size(0) < 2 || projection.size(0) > 64)) ||
        (ape.shape() != Tensor::Shape{window, dim} &&
         (window != 8 || ape.shape() != Tensor::Shape{4, 2 * dim})) ||
        out.size(0) != sources.size(0) ||
        slots.shape() != Tensor::Shape{projection.size(0)})
      return false;
    // A joint C4 projection contains two column slices. The input stride
    // belongs to the joint matrix, while each state ring keeps its own width.
    if (!projection.IsContiguous() &&
        (window != 8 || projection.strides()[1] != 1 ||
         projection.strides()[0] < static_cast<int64_t>(projection.size(1))))
      return false;
    for (const auto* t : {&ape, &sources, &slots, &state, &out}) {
      if (t->device() != projection.device() || !t->IsContiguous())
        return false;
    }
    return true;
  }

  Operator(const Tensor projection, const Tensor ape, const Tensor sources,
           const Tensor slots, Tensor state, Tensor out)
      : DeepseekV4Compress(projection, ape, sources, slots, state, out) {
    if (!supports(projection, ape, sources, slots, state, out))
      throw std::invalid_argument(
          "DeepSeek V4 compressor inputs are unsupported");
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor projection, const Tensor ape,
                  const Tensor sources, const Tensor slots, Tensor state,
                  Tensor out) const override {
    if (!supports(projection, ape, sources, slots, state, out))
      throw std::invalid_argument("DeepSeek V4 compressor inputs changed");
    using namespace v4_compress_detail;
    const auto grid = [](size_t rows) {
      return static_cast<unsigned>(rows < 65535 ? rows : 65535);
    };
    auto stream = static_cast<cudaStream_t>(stream_);
    auto* state_data = static_cast<float*>(state.data());
    const auto launch = [&](auto tag) {
      using T = decltype(tag);
      const auto* data = static_cast<const T*>(projection.data());
      if (out.size(0) != 0) {
        const char* exact = std::getenv("INFINIOPS_DSV4_C4_EXACT_EXP");
        const std::string_view mode = exact ? exact : "";
        const bool exact_exp =
            mode == "1" || (mode == "decode" && projection.size(0) == 1);
        bool specialized = false;
        if constexpr (std::is_same_v<T, float>) {
          const bool wide = projection.size(0) > 4 &&
                            projection.size(0) <= 64 && out.size(0) <= 64 &&
                            out.size(1) == 512;
          if (wide && sources.size(1) == 128 &&
              (wide_pool_flag("IND03_POOL64") ||
               wide_pool_flag("IND03_POOL64_C128"))) {
            PoolC128Short<true>
                <<<static_cast<unsigned>(out.size(0)) * kC128Tiles,
                   kC128ChannelsPerBlock * kC128GroupWorkers, 0, stream>>>(
                    data, static_cast<const float*>(ape.data()),
                    static_cast<const int32_t*>(sources.data()), state_data,
                    static_cast<float*>(out.data()), projection.size(0),
                    state.size(0));
            specialized = true;
          } else if (sources.size(1) == 8 &&
                     out.size(0) <= 65535 / (out.size(1) / 128)) {
            const auto run_c4 = [&](auto dim) {
              constexpr unsigned channels = decltype(dim)::value;
              const unsigned blocks =
                  static_cast<unsigned>(out.size(0)) * (channels / 128);
              PoolC4Tile<channels><<<blocks, 128, 0, stream>>>(
                  data, static_cast<const float*>(ape.data()),
                  static_cast<const int32_t*>(sources.data()), state_data,
                  static_cast<float*>(out.data()), projection.size(0),
                  state.size(0), ape.size(0) == 4, exact_exp,
                  projection.strides()[0]);
            };
            if (out.size(1) == 512)
              run_c4(std::integral_constant<unsigned, 512>{});
            else
              run_c4(std::integral_constant<unsigned, 128>{});
            specialized = true;
          } else if (sources.size(1) == kC128Window &&
                     out.size(1) == kC128HeadDim && projection.size(0) <= 4 &&
                     out.size(0) <= 4) {
            const bool enabled = [] {
              const char* value = std::getenv("INFINIOPS_V4_C128_POOL_SHORT");
              return value && value[0] == '1' && value[1] == '\0';
            }();
            specialized = enabled;
            if (specialized) {
              PoolC128Short<false>
                  <<<static_cast<unsigned>(out.size(0)) * kC128Tiles,
                     kC128ChannelsPerBlock * kC128GroupWorkers, 0, stream>>>(
                      data, static_cast<const float*>(ape.data()),
                      static_cast<const int32_t*>(sources.data()), state_data,
                      static_cast<float*>(out.data()), projection.size(0),
                      state.size(0));
            }
          }
        }
        if (!specialized) {
          const auto* skip = std::getenv("INFINIOPS_DSV4_COMPRESS_SKIP_EMPTY");
          const auto launch_pool = [&](auto fast) {
            Pool<T, decltype(fast)::value>
                <<<grid(out.size(0)), 128, 0, stream>>>(
                    data, static_cast<const float*>(ape.data()),
                    static_cast<const int32_t*>(sources.data()), state_data,
                    static_cast<T*>(out.data()), projection.size(0),
                    state.size(0), out.size(0), out.size(1), sources.size(1),
                    ape.size(0) == 4, exact_exp, projection.strides()[0]);
          };
          if (projection.size(0) <= 16 && skip &&
              std::string_view(skip) == "1") {
            launch_pool(std::true_type{});
          } else {
            launch_pool(std::false_type{});
          }
        }
        if (cudaGetLastError() != cudaSuccess)
          throw std::runtime_error("DeepSeek V4 pooling launch failed");
      }
      Update<T><<<grid(projection.size(0)), 128, 0, stream>>>(
          data, static_cast<const int32_t*>(slots.data()), state_data,
          projection.size(0), state.size(0), projection.size(1),
          projection.strides()[0]);
      if (cudaGetLastError() != cudaSuccess)
        throw std::runtime_error("DeepSeek V4 state update launch failed");
    };
    if (projection.dtype() == DataType::kFloat32)
      launch(float{});
    else
      launch(__nv_bfloat16{});
  }
};

}  // namespace infini::ops

#endif
