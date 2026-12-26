#include "../training_backend.h"
#include "../../../common/cuda_style/layer_norm_training/kernel.cuh"

namespace {
using namespace infini::ops;
using Backend = hygon_training::Backend;
using F = contracts::LayerNormTraining;
using B = contracts::LayerNormBackward;
namespace ln = cuda_style::layer_norm_training;
constexpr int threads = 128;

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

__global__ void paired_forward(const Pair *x, const Pair *weight, const Pair *bias,
                               Pair *__restrict__ out, float *__restrict__ mean,
                               float *__restrict__ rstd, float eps, int width) {
  constexpr int lanes = 64, items = 9;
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
      const float avg = __shfl_down(stats[j].avg, step, lanes);
      const float m2 = __shfl_down(stats[j].m2, step, lanes);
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


class PairedForward final : public sdk::Implementation<F> {
public:
  void execute(const Context &ctx, const F::Args &a, const F::Attrs &attrs) override {
    const auto stream = static_cast<Backend::Stream>(ctx.stream);
    const int rows = a.input.numel() / 1152;
    if (a.weight && a.bias &&
        (reinterpret_cast<std::uintptr_t>(a.input.data()) |
         reinterpret_cast<std::uintptr_t>(a.weight->data()) |
         reinterpret_cast<std::uintptr_t>(a.bias->data()) |
         reinterpret_cast<std::uintptr_t>(a.out.data())) % alignof(Pair) == 0) {
      paired_forward<<<rows, 64, 0, stream>>>(
          ln::read<Pair>(a.input), ln::read<Pair>(*a.weight), ln::read<Pair>(*a.bias),
          ln::write<Pair>(a.out), ln::write<float>(a.mean), ln::write<float>(a.rstd),
          static_cast<float>(attrs.eps), a.input.size(-1));
      Backend::check_launch();
      return;
    }
    ln::launch_forward<BF, Backend, threads>(ctx, a, attrs);
  }
};

template <class Op, class Generic>
void publish_op(sdk::Registry &registry, const std::string &prefix) {
  const std::string id = prefix + Op::hash;
  registry.add<Op>({id, Op::hash,
      [](const Context &c, const typename Op::Args &a, const typename Op::Attrs &) {
        return ln::supported<Backend>(c, a);
      },
      [](const Context &c, const typename Op::Args &a, const typename Op::Attrs &)
          -> std::unique_ptr<sdk::Kernel<Op>> {
        if constexpr (std::is_same_v<Op, F>) {
          if (a.input.dtype() == DataType::kBFloat16 && a.input.size(-1) == 1152 && a.weight && a.bias) {
            const auto rows = a.input.numel() / 1152;
            cudaDeviceProp info{};
            if (rows >= 128 && rows <= 65535 &&
                cudaGetDeviceProperties(&info, c.device.index()) == cudaSuccess && info.warpSize == 64)
              return std::make_unique<PairedForward>();
          }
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
