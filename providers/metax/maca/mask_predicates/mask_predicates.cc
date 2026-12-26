#include "../mask_plan.h"
#include "../../../common/cuda_style/mask_predicates/kernel.cuh"

namespace infini::ops::cuda_style::mask_predicates {
namespace {
bool scalar_view(const Tensor &t) {
  for (std::size_t i = 0; i < t.ndim(); ++i)
    if (t.size(i) > 1 && t.stride(i) != 0) return false;
  return true;
}

// Return the number of consecutive row flags before the mask repeats.
// Accept a dense list of flags or the same list broadcast over outer axes.
unsigned mask_period(const Tensor &mask) {
  const auto rank = mask.ndim();
  if (rank < 2 || mask.size(rank - 1) != 4096 || mask.stride(rank - 1) != 0) return 0;
  unsigned period = 1;
  bool repeat = false;
  for (auto i = rank - 1; i > 0; --i) {
    if (mask.size(i - 1) == 1) continue;
    if (mask.stride(i - 1) == 0) {
      repeat = true;
    } else {
      if (repeat || mask.stride(i - 1) != period) return 0;
      period *= mask.size(i - 1);
    }
  }
  return period;
}

// Whole blocks read a single flag. Split fill and copy so the dense
// path only moves complete packs and never reads the unselected source.
__global__ void select_rows(const float *a, const float *b, const unsigned char *mask,
                            float *out, unsigned rows, unsigned period, bool scalar_a,
                            bool scalar_b) {
  __shared__ std::uint32_t scalar;
  for (unsigned row = blockIdx.x; row < rows; row += gridDim.x) {
    const bool take_a = mask[row % period] != 0;
    const float *src = take_a ? a : b;
    const unsigned start = row * 4096 + threadIdx.x * 4;
    if (take_a ? scalar_a : scalar_b) {
      if (threadIdx.x == 0) __builtin_memcpy(&scalar, src, 4);
      __syncthreads();
      const auto word = scalar;
      __syncthreads();
      using Pack = std::uint32_t __attribute__((vector_size(16), may_alias));
      const Pack fill{word, word, word, word};
#pragma unroll
      for (unsigned j = 0; j < 4; ++j)
        *reinterpret_cast<Pack *>(out + start + j * 1024) = fill;
    } else {
#pragma unroll
      for (unsigned j = 0; j < 4; ++j) {
        const unsigned pos = start + j * 1024;
        __builtin_memcpy(__builtin_assume_aligned(out + pos, 16),
                         __builtin_assume_aligned(src + pos, 16), 16);
      }
    }
  }
}
} // namespace

template <>
class Plan<metax_training::MaskBackend, WhereTensor> final
    : public metax_training::MaskPlan<WhereTensor> {
public:
  void execute(const Context &ctx, const Args &a, const Attrs &attrs) override;
};

void Plan<metax_training::MaskBackend, WhereTensor>::execute(
    const Context &ctx, const Args &a, const Attrs &attrs) {
  metax_training::Backend::check_launch();
  const auto n = a.out.numel();
  if (a.out.dtype() == DataType::kFloat32 && n >= 65536 && n <= (std::uint64_t{1} << 32) &&
      reinterpret_cast<std::uintptr_t>(a.out.data()) % 16 == 0) {
    const auto period = mask_period(a.mask);
    const auto dense = [](const Tensor &t) {
      return t.IsContiguous() && reinterpret_cast<std::uintptr_t>(t.data()) % 16 == 0;
    };
    const bool x = dense(a.input), y = dense(a.other);
    if (period && (x || y) && (x || scalar_view(a.input)) && (y || scalar_view(a.other))) {
      const auto rows = static_cast<unsigned>(n / 4096);
      select_rows<<<std::min(8192u, rows), 256, 0, static_cast<mcStream_t>(ctx.stream)>>>(
          static_cast<const float *>(a.input.data()), static_cast<const float *>(a.other.data()),
          static_cast<const unsigned char *>(a.mask.data()),
          static_cast<float *>(const_cast<void *>(a.out.data())), rows, period, !x, !y);
      metax_training::Backend::check_launch();
      return;
    }
  }
  Plan<metax_training::Backend, WhereTensor>{}.execute(ctx, a, attrs);
}
} // namespace infini::ops::cuda_style::mask_predicates

namespace {
struct metax_maca_mask_predicates final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void metax_maca_mask_predicates::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::mask_predicates::add<metax_training::MaskBackend>(registry, "metax.maca");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_mask_predicates)
