#include "../training_backend.h"
#include "../../../common/cuda_style/vocab_loss/compute.cuh"

namespace {
using namespace infini::ops;
using namespace cuda_style::vocab_loss;
using Backend = metax_training::Backend;
constexpr unsigned tile = threads * 8;

// One block per column tile. Invalid labels (including -100) never read
// logits. Only the tile containing the target needs a per-column mask.
template <class T>
__global__ void tiled_backward(const T *x, const std::int64_t *targets,
                               const float *maxima, const float *inverse, const float *grad,
                               std::int64_t stride, T *out, unsigned width) {
  const unsigned row = blockIdx.y;
  const unsigned start = blockIdx.x * tile;
  const std::size_t base = std::size_t(row) * width;
  const std::int64_t target = targets[row];
  if (target < 0 || target >= width) {
    for (unsigned j = 0; j < tile; j += threads) {
      const unsigned col = start + threadIdx.x + j;
      if (col < width) out[base + col] = static_cast<T>(NAN);
    }
    return;
  }
  const float m = maxima[row], inv = inverse[row], scale = grad[row * stride];
  const unsigned label = static_cast<unsigned>(target);
  const bool hit = label - start < tile;
  if constexpr (sizeof(T) == 2) {
    if (width % 8 == 0 && (reinterpret_cast<std::uintptr_t>(x) & 15) == 0 &&
        (reinterpret_cast<std::uintptr_t>(out) & 15) == 0) {
      const unsigned col = start + threadIdx.x * 8;
      if (col >= width) return;
      struct alignas(16) Pack { T v[8]; };
      Pack values;
      __builtin_memcpy(&values, __builtin_assume_aligned(x + base + col, 16), sizeof(values));
#pragma unroll
      for (unsigned k = 0; k < 8; ++k) {
        const float p = expf(static_cast<float>(values.v[k]) - m) * inv;
        values.v[k] = static_cast<T>((p - (hit && col + k == label ? 1.f : 0.f)) * scale);
      }
      __builtin_memcpy(__builtin_assume_aligned(out + base + col, 16), &values, sizeof(values));
      return;
    }
  }
#pragma unroll
  for (unsigned j = 0; j < tile; j += threads) {
    const unsigned col = start + threadIdx.x + j;
    if (col < width) {
      const float p = expf(static_cast<float>(x[base + col]) - m) * inv;
      out[base + col] = static_cast<T>((p - (hit && col == label ? 1.f : 0.f)) * scale);
    }
  }
}

class TiledBackward final : public sdk::Implementation<Backward> {
  template <class T>
  static void launch(const Backward::Args &a, Backend::Stream stream) {
    const unsigned width = a.logits.size(1);
    const dim3 grid((width + tile - 1) / tile, a.logits.size(0));
    tiled_backward<<<grid, threads, 0, stream>>>(
        static_cast<const T *>(a.logits.data()), static_cast<const std::int64_t *>(a.targets.data()),
        static_cast<const float *>(a.row_max.data()), static_cast<const float *>(a.inverse_sum.data()),
        static_cast<const float *>(a.grad_loss.data()), a.grad_loss.stride(0),
        destination<T>(a.grad_logits), width);
    Backend::check_launch();
  }

 public:
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Backward::Args &a, const Backward::Attrs &) override {
    auto stream = static_cast<Backend::Stream>(ctx.stream);
    switch (a.logits.dtype()) {
      case DataType::kFloat32: return launch<float>(a, stream);
      case DataType::kFloat16: return launch<__half>(a, stream);
      case DataType::kBFloat16: return launch<Backend::BFloat16>(a, stream);
      default: throw std::invalid_argument("Unsupported vocabulary logits type");
    }
  }
};

struct metax_maca_vocab_cross_entropy final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void metax_maca_vocab_cross_entropy::publish(infini::ops::sdk::Registry &registry) {
#ifdef INFINIOPS_BUILDING_LIBRARY
  constexpr bool standalone = false; // package.json selects the product defaults
#else
  constexpr bool standalone = true;
#endif
  add<metax_training::Backend, Forward>(
      registry, std::string("metax.maca.vocab_cross_entropy:") + Forward::hash, standalone);
  const auto id = std::string("metax.maca.vocab_cross_entropy_backward:") + Backward::hash;
  registry.add<Backward>({id, Backward::hash, supports<Backend, Backward>,
      [](const Context &, const Backward::Args &a, const Backward::Attrs &)
          -> std::unique_ptr<sdk::Implementation<Backward>> {
        const auto rows = a.logits.size(0), width = a.logits.size(1);
        if (rows && rows <= 512 && width >= 16384 && width <= 262144)
          return std::make_unique<TiledBackward>();
        return std::make_unique<Plan<Backend, Backward>>();
      }, Backend::device});
  if (standalone) registry.set_default<Backward>(Backend::device, id);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_vocab_cross_entropy)
