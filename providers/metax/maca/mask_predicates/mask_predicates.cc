#include "../mask_plan.h"
#include <infini/ops/rules/row_views_v1.h>
#include <limits>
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
  if (rank < 2 || mask.stride(rank - 1) != 0) return 0;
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

// A block shares a row predicate. Use natural alignment for variable
// pitches, including odd widths, and copy the selected FP32 bits verbatim.
__global__ void select_short_rows(const float *a, const float *b, const unsigned char *mask,
                                  float *out, unsigned width, unsigned period,
                                  bool scalar_a, bool scalar_b) {
  const unsigned row = blockIdx.x;
  const bool take_a = mask[row < period ? row : row % period] != 0;
  const float *src = take_a ? a : b;
  const bool fill = take_a ? scalar_a : scalar_b;
  __shared__ std::uint32_t scalar;
  if (fill) {
    if (!threadIdx.x) __builtin_memcpy(&scalar, src, sizeof(float));
    __syncthreads();
  }
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const unsigned col = threadIdx.x + j * 256;
    if (col < width) {
      const unsigned pos = row * width + col;
      if (fill)
        __builtin_memcpy(out + pos, &scalar, sizeof(float));
      else
        __builtin_memcpy(out + pos, src + pos, sizeof(float));
    }
  }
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
      a.out.ndim() >= 2) {
    const auto width = a.out.size(-1);
    const bool packed = width == 4096 && reinterpret_cast<std::uintptr_t>(a.out.data()) % 16 == 0;
    // One block covers up to four 256-element stripes. Bound the grid
    // before narrowing row indices and counting the mask period.
    const bool short_rows = width >= 512 && width <= 1024 && n >= 1048576 && n / width <= 65535;
    const auto period = packed || short_rows ? mask_period(a.mask) : 0;
    const auto dense = [packed](const Tensor &t) {
      return t.IsContiguous() && (!packed || reinterpret_cast<std::uintptr_t>(t.data()) % 16 == 0);
    };
    if (period) {
      const bool x = dense(a.input), y = dense(a.other);
      if ((x || y) && (x || scalar_view(a.input)) && (y || scalar_view(a.other))) {
        const auto rows = static_cast<unsigned>(n / width);
        const auto stream = static_cast<mcStream_t>(ctx.stream);
        const auto *input = static_cast<const float *>(a.input.data());
        const auto *other = static_cast<const float *>(a.other.data());
        const auto *mask = static_cast<const unsigned char *>(a.mask.data());
        auto *out = static_cast<float *>(const_cast<void *>(a.out.data()));
        if (packed)
          select_rows<<<std::min(8192u, rows), 256, 0, stream>>>(
              input, other, mask, out, rows, period, !x, !y);
        else
          select_short_rows<<<rows, 256, 0, stream>>>(
              input, other, mask, out, width, period, !x, !y);
        metax_training::Backend::check_launch();
        return;
      }
    }
  }
  Plan<metax_training::Backend, WhereTensor>{}.execute(ctx, a, attrs);
}
} // namespace infini::ops::cuda_style::mask_predicates

namespace {
using namespace infini::ops;
using contracts::BoolAnd;
using metax_training::Backend;
namespace masks = cuda_style::mask_predicates;

// The two narrowed inputs may overlap at the middle column of an odd row.
// Use independent pitches (including zero) and only pack whole groups.
template <unsigned lanes>
__global__ void and_rows(const bool *a, const bool *b, bool *out, std::size_t groups,
                         unsigned groups_per_row, std::size_t pitch_a, std::size_t pitch_b) {
  static_assert(sizeof(bool) == 1);
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < groups; i += std::size_t(gridDim.x) * blockDim.x) {
    const unsigned row = unsigned(i) / groups_per_row;
    const unsigned col = (unsigned(i) - row * groups_per_row) * lanes;
    bool left[lanes], right[lanes], result[lanes];
    __builtin_memcpy(left, __builtin_assume_aligned(a + row * pitch_a + col, lanes), lanes);
    __builtin_memcpy(right, __builtin_assume_aligned(b + row * pitch_b + col, lanes), lanes);
#pragma unroll
    for (unsigned j = 0; j < lanes; ++j)
      result[j] = left[j] && right[j];
    __builtin_memcpy(__builtin_assume_aligned(out + i * lanes, lanes), result, lanes);
  }
}

class AndPlan final : public sdk::Implementation<BoolAnd> {
  static constexpr unsigned pack = 8;
  const metax::ContextIdentity owner_ = metax::current_context();
  bool rows_ = false;
  bool packable_ = false;

  template <unsigned lanes>
  static void launch(const Context &ctx, const Args &a) {
    const auto n = a.out.numel() / lanes;
    const auto blocks = unsigned(std::min<std::size_t>(1 + (n - 1) / 256, 65535));
    and_rows<lanes><<<blocks, 256, 0, static_cast<mcStream_t>(ctx.stream)>>>(
        static_cast<const bool *>(a.input.data()), static_cast<const bool *>(a.other.data()),
        static_cast<bool *>(const_cast<void *>(a.out.data())), n, unsigned(a.out.size(-1) / lanes),
        a.input.stride(-2), a.other.stride(-2));
    Backend::check_launch();
  }

public:
  explicit AndPlan(const Args &a) {
    if (!owner_.context)
      throw std::invalid_argument("MetaX BoolAnd requires an active context");
    // Narrow only the logical index. Input byte offsets can exceed 32 bits.
    rows_ = a.out.ndim() >= 2 && a.out.numel() &&
            a.out.numel() <= std::numeric_limits<unsigned>::max() &&
            rules::row_views::pitched(a.input) && rules::row_views::pitched(a.other);
    packable_ = rows_ && a.out.size(-1) % pack == 0 && a.input.stride(-2) % pack == 0 &&
                a.other.stride(-2) % pack == 0;
  }

  Support binding_support(const Context &) const override {
    if (!(metax::current_context() == owner_))
      return Support::No("MetaX BoolAnd requires its preparing context");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &attrs) override {
    if (!a.out.numel()) return;
    Backend::check_launch();
    if (!rows_)
      return masks::Plan<Backend, BoolAnd>{}.execute(ctx, a, attrs);
    // Addresses may change independently on every strict plan invocation.
    if (packable_ && reinterpret_cast<std::uintptr_t>(a.input.data()) % pack == 0 &&
        reinterpret_cast<std::uintptr_t>(a.other.data()) % pack == 0 &&
        reinterpret_cast<std::uintptr_t>(a.out.data()) % pack == 0)
      launch<pack>(ctx, a);
    else
      launch<1>(ctx, a);
  }
};

struct metax_maca_mask_predicates final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_mask_predicates::publish(sdk::Registry &registry) {
  const std::string prefix = "metax.maca.";
  const auto id = prefix + "bool_and:" + BoolAnd::hash;
  registry.add<BoolAnd>({id, BoolAnd::hash,
      [](const Context &ctx, const BoolAnd::Args &a, const BoolAnd::Attrs &) {
        if (a.out.ndim() > masks::max_rank || !a.out.IsContiguous() || !ctx.stream ||
            !Backend::current(ctx))
          return Support::No("BoolAnd requires rank <= 4 and contiguous output on the owning stream");
        return Support::Yes();
      },
      [](const Context &, const BoolAnd::Args &a, const BoolAnd::Attrs &) {
        return std::make_unique<AndPlan>(a);
      }, Backend::device});
  registry.set_default<BoolAnd>(Backend::device, id);
  masks::add<Backend, contracts::LessEqualInt64>(
      registry, prefix + "less_equal_int64:" + contracts::LessEqualInt64::hash);
  masks::add<metax_training::MaskBackend, contracts::WhereTensor>(
      registry, prefix + "where_tensor:" + contracts::WhereTensor::hash);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_mask_predicates)
