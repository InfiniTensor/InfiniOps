#include <mcr/mc_runtime.h>

#include "../../../common/copy/contiguous_cat.h"
#include "../../../common/cuda_style/copy/cat.cuh"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
using namespace infini::ops;
using Contract = contracts::Cat;
namespace cat = movement::contiguous_cat;
namespace rt = infini::rt::runtime;
constexpr auto device = Device::Type::kMetax;

// A strided launch replaces all the transfers for one list member. Bound the
// number of submissions as before, but count inputs instead of individual rows.
constexpr unsigned max_rank = 8;
bool use_strided(const Contract::Args &a) {
  if (!a.out.numel() || a.out.ndim() > max_rank || a.inputs.size() > 4096 || cat::dense(a))
    return false;
  for (const auto &x : a.inputs)
    if (x.numel() > std::numeric_limits<unsigned>::max() / x.element_size()) return false;
  return true;
}

Support supports(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
  auto support = use_strided(args) ? movement::transfer::supports(ctx) : cat::supports(ctx, args, attrs);
  if (!support) return support;
  if (ctx.stream) {
    mcCtx_t current{}, owner{};
    if (mcCtxGetCurrent(&current) != mcSuccess || !current ||
        mcStreamGetCtx(static_cast<mcStream_t>(ctx.stream), &owner) != mcSuccess || owner != current)
      return Support::No("MetaX Cat requires a stream on the active context");
  }
  return Support::Yes();
}

void check_launch() {
  const auto status = mcGetLastError();
  if (status != mcSuccess)
    throw std::runtime_error("MetaX Cat device error: " + std::to_string(int(status)));
}

// Distinct from Copy for launch attribution. Cat sources have no row gaps.
// Issue multiple independent accesses for wide, scalar-aligned shards.
template <class Word, unsigned Items>
__global__ void cat_rows(Word *__restrict__ dst, const Word *__restrict__ src,
                         std::size_t rows, std::size_t width, std::size_t pitch) {
  const std::size_t col = std::size_t(blockIdx.x) * blockDim.x * Items + threadIdx.x;
  const std::size_t row = std::size_t(blockIdx.y) * blockDim.y + threadIdx.y;
  if (row >= rows) return;
#pragma unroll
  for (unsigned k = 0; k < Items; ++k) {
    const auto i = col + k * blockDim.x;
    if (i < width) dst[row * pitch + i] = src[row * width + i];
  }
}

template <class Word, unsigned Items = 1>
void launch(mcStream_t stream, char *dst, const char *src, std::size_t rows,
            std::size_t bytes, std::size_t pitch) {
  constexpr unsigned threads = 256;
  const auto width = bytes / sizeof(Word);
  const auto x = static_cast<unsigned>(std::min<std::size_t>(width, threads));
  const dim3 block(x, threads / x);
  const dim3 grid((width - 1) / (block.x * Items) + 1, (rows - 1) / block.y + 1);
  check_launch();
  cat_rows<Word, Items><<<grid, block, 0, stream>>>(
      reinterpret_cast<Word *>(dst), reinterpret_cast<const Word *>(src),
      rows, width, pitch / sizeof(Word));
  check_launch();
}

void submit(rt::Stream stream, char *dst, const char *src, std::size_t rows,
            std::size_t bytes, std::size_t pitch) {
  // Amortize MACA submissions on narrow rows within the qualified 2-D grid.
  constexpr std::size_t min_rows = 8, max_grid_y = 65535, max_row_bytes = 64 * 1024;
  if (rows < min_rows || rows > max_grid_y)
    return cat::copy_rows(stream, dst, src, rows, bytes, pitch);

  // Live addresses may change between calls to the same prepared plan.
  const auto alignment = reinterpret_cast<std::uintptr_t>(dst) |
                         reinterpret_cast<std::uintptr_t>(src) | bytes | pitch;
  static_assert(sizeof(uint4) == 16);
  if (bytes > max_row_bytes && (rows != 8 || bytes > UINT32_MAX))
    return cat::copy_rows(stream, dst, src, rows, bytes, pitch);

  // A short tail can misalign every wide row in an eight-way split.
  // Very long rows amortize the original transfer overhead.
  if (bytes > max_row_bytes && alignment % sizeof(uint4)) {
    constexpr std::size_t max_words = 6 * 1024 * 1024;
    const auto word_bytes = alignment % 4 ? 2u : 4u;
    if (alignment % 2 || bytes / word_bytes > max_words)
      return cat::copy_rows(stream, dst, src, rows, bytes, pitch);
    if (word_bytes == 2)
      return launch<std::uint16_t, 4>(static_cast<mcStream_t>(stream), dst, src, rows, bytes, pitch);
    return launch<std::uint32_t, 4>(static_cast<mcStream_t>(stream), dst, src, rows, bytes, pitch);
  }
  if (alignment % sizeof(uint4) == 0)
    launch<uint4>(static_cast<mcStream_t>(stream), dst, src, rows, bytes, pitch);
  else
    launch<std::uint8_t>(static_cast<mcStream_t>(stream), dst, src, rows, bytes, pitch);
}

// The common transfer planner identifies a contiguous suffix in both views.
// Keep only the remaining nontrivial coordinates and full-width byte strides.
struct StridedRuns {
  unsigned bytes, width, rank;
  unsigned extent[max_rank];
  std::size_t src[max_rank], dst[max_rank];
};

template <class Word>
__global__ void scatter_runs(char *dst, const char *src, StridedRuns runs) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= runs.bytes / sizeof(Word)) return;
  const unsigned width = runs.width / sizeof(Word);
  auto row = index / width;
  std::size_t from = 0, to = 0;
#pragma unroll
  for (unsigned d = max_rank - 1; d > 0; --d) {
    if (d >= runs.rank) continue;
    const auto coord = row % runs.extent[d];
    row /= runs.extent[d];
    from += coord * runs.src[d];
    to += coord * runs.dst[d];
  }
  const auto col = index % width;
  reinterpret_cast<Word *>(dst + to + row * runs.dst[0])[col] =
      reinterpret_cast<const Word *>(src + from + row * runs.src[0])[col];
}

// Each half-row holds 128 BF16 elements. The left input and output are
// head-major. The right input still views half of a [token, head, 256]
// allocation. The caller supplies both values, including any prior negation.
constexpr unsigned half_words = 256 / sizeof(uint4);
__global__ void cat_pair(uint4 *out, const uint4 *left, const uint4 *right,
                         unsigned heads, unsigned tokens) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned t = i / half_words;
  if (t >= tokens) return;
  const unsigned h = blockIdx.y;
  const unsigned col = i % half_words;
  const unsigned row = h * tokens + t;
  const auto a = left[row * half_words + col];
  const auto b = right[(t * heads + h) * 2 * half_words + col];
  out[row * 2 * half_words + col] = a;
  out[row * 2 * half_words + half_words + col] = b;
}

class StridedPlan final : public sdk::Implementation<Contract> {
  struct Slice {
    StridedRuns runs;
    std::size_t index, offset, alignment;
  };
  std::vector<Slice> slices_;
  unsigned heads_{}, tokens_{};

public:
  StridedPlan(const Contract::Args &a, const Contract::Attrs &attrs) {
    const auto rank = static_cast<std::int64_t>(a.out.ndim());
    const auto axis = attrs.dim < 0 ? attrs.dim + rank : attrs.dim;
    const auto unit = a.out.element_size();
    // Cat v1 has already checked the axis sum and the other dimensions.
    // These bounds also keep the pair kernel's word offsets within 32 bits.
    if (rank == 4 && axis == 3 && a.inputs.size() == 2 &&
        a.out.dtype() == DataType::kBFloat16 && a.out.IsContiguous() &&
        a.out.size(0) == 1 && a.out.size(3) == 256 &&
        (a.out.size(1) == 4 || a.out.size(1) == 8) &&
        a.out.size(2) >= 256 && a.out.size(2) <= 1024 &&
        a.inputs[0].size(3) == 128 && a.inputs[0].IsContiguous()) {
      const auto &x = a.inputs[1];
      if (x.stride(3) == 1 && x.stride(2) == static_cast<Tensor::Stride>(256 * a.out.size(1)) &&
          x.stride(1) == 256) {
        heads_ = a.out.size(1);
        tokens_ = a.out.size(2);
      }
    }
    std::size_t start = 0;
    slices_.reserve(a.inputs.size());
    for (std::size_t i = 0; i < a.inputs.size(); ++i) {
      const auto &x = a.inputs[i];
      if (!x.numel()) continue;
      const auto layout = movement::transfer::Runs::describe(x, x, a.out);
      Slice slice{{}, i, start * a.out.stride(axis) * unit, layout.bytes};
      auto &runs = slice.runs;
      runs.bytes = x.numel() * unit;
      runs.width = layout.bytes;
      for (std::size_t d = 0; d < layout.rank; ++d) {
        if (x.size(d) == 1) continue;
        const auto j = runs.rank++;
        runs.extent[j] = x.size(d);
        runs.src[j] = x.stride(d) * unit;
        runs.dst[j] = a.out.stride(d) * unit;
        slice.alignment |= runs.src[j] | runs.dst[j];
      }
      slices_.push_back(slice);
      start += x.size(axis);
    }
  }

  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    auto *out = static_cast<char *>(const_cast<void *>(a.out.data()));
    if (heads_) {
      const auto *left = a.inputs[0].data();
      const auto *right = a.inputs[1].data();
      const auto alignment = reinterpret_cast<std::uintptr_t>(out) |
                             reinterpret_cast<std::uintptr_t>(left) |
                             reinterpret_cast<std::uintptr_t>(right);
      if (!(alignment % sizeof(uint4))) {
        constexpr unsigned threads = 256;
        const dim3 grid((tokens_ * half_words + threads - 1) / threads, heads_);
        check_launch();
        cat_pair<<<grid, threads, 0, static_cast<mcStream_t>(ctx.stream)>>>(
            reinterpret_cast<uint4 *>(out), static_cast<const uint4 *>(left),
            static_cast<const uint4 *>(right), heads_, tokens_);
        check_launch();
        return;
      }
    }
    for (const auto &slice : slices_) {
      auto *dst = out + slice.offset;
      const auto *src = static_cast<const char *>(a.inputs[slice.index].data());
      if (!slice.runs.rank) {
        movement::transfer::submit(static_cast<rt::Stream>(ctx.stream), dst, src, slice.runs.bytes);
        continue;
      }
      // Rebinding may change the vector width, including at a slice boundary.
      const auto alignment = slice.alignment | reinterpret_cast<std::uintptr_t>(dst) |
                             reinterpret_cast<std::uintptr_t>(src);
      const auto enqueue = [&](auto word) {
        constexpr unsigned threads = 256;
        const auto blocks = (slice.runs.bytes / sizeof(word) - 1) / threads + 1;
        scatter_runs<decltype(word)><<<blocks, threads, 0, static_cast<mcStream_t>(ctx.stream)>>>(
            dst, src, slice.runs);
      };
      check_launch();
      if (!(alignment % 16)) enqueue(uint4{});
      else if (!(alignment % 8)) enqueue(std::uint64_t{});
      else if (!(alignment % 4)) enqueue(std::uint32_t{});
      else if (!(alignment % 2)) enqueue(std::uint16_t{});
      else enqueue(std::uint8_t{});
      check_launch();
    }
  }
};

class Plan final : public sdk::Implementation<Contract> {
  cuda_style::cat::Geometry shape_;
  cat::Layout layout_;
public:
  Plan(const Contract::Args &a, const Contract::Attrs &attrs)
      : shape_(cuda_style::cat::Geometry::describe(a, attrs.dim)), layout_(a, attrs) {}
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) override {
    if (!shape_.rows) return layout_.execute(static_cast<cat::rt::Stream>(ctx.stream), args, submit);
    check_launch();
    shape_.launch(static_cast<mcStream_t>(ctx.stream), args);
    check_launch();
  }
};

struct metax_maca_cat final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_cat::publish(sdk::Registry &registry) {
  const auto id = std::string("metax.maca.cat:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
    [](const Context &, const Contract::Args &a, const Contract::Attrs &at)
        -> std::unique_ptr<sdk::Implementation<Contract>> {
      if (use_strided(a)) return std::make_unique<StridedPlan>(a, at);
      return std::make_unique<Plan>(a, at);
    },
    device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_cat)
