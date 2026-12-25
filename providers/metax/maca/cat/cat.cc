#include <mcr/mc_runtime.h>

#include "../../../common/copy/contiguous_cat.h"
#include "../../../common/cuda_style/copy/rows.cuh"
#include "../../../common/cuda_style/copy/cat.cuh"

#include <algorithm>
#include <cstdint>

namespace {
using namespace infini::ops;
using Contract = contracts::Cat;
namespace cat = movement::contiguous_cat;
namespace rt = infini::rt::runtime;
constexpr auto device = Device::Type::kMetax;

Support supports(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
  auto support = cat::supports(ctx, args, attrs);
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

template <class Word>
void launch(mcStream_t stream, char *dst, const char *src, std::size_t rows,
            std::size_t bytes, std::size_t pitch) {
  constexpr unsigned threads = 256;
  const auto width = bytes / sizeof(Word);
  const movement::CopyRows layout{rows, width, width, pitch / sizeof(Word)};
  const auto x = static_cast<unsigned>(std::min<std::size_t>(width, threads));
  const dim3 block(x, threads / x);
  const dim3 grid((width - 1) / block.x + 1, (rows - 1) / block.y + 1);
  check_launch();
  cuda_style::copy_rows_kernel<Word><<<grid, block, 0, stream>>>(
      reinterpret_cast<Word *>(dst), reinterpret_cast<const Word *>(src), layout);
  check_launch();
}

void submit(rt::Stream stream, char *dst, const char *src, std::size_t rows,
            std::size_t bytes, std::size_t pitch) {
  // Amortize MACA submissions on narrow rows within the qualified 2-D grid.
  constexpr std::size_t min_rows = 8, max_grid_y = 65535, max_row_bytes = 64 * 1024;
  if (rows < min_rows || rows > max_grid_y || bytes > max_row_bytes)
    return cat::copy_rows(stream, dst, src, rows, bytes, pitch);

  // Live addresses may change between calls to the same prepared plan.
  const auto alignment = reinterpret_cast<std::uintptr_t>(dst) |
                         reinterpret_cast<std::uintptr_t>(src) | bytes | pitch;
  static_assert(sizeof(uint4) == 16);
  if (alignment % sizeof(uint4) == 0)
    launch<uint4>(static_cast<mcStream_t>(stream), dst, src, rows, bytes, pitch);
  else
    launch<std::uint8_t>(static_cast<mcStream_t>(stream), dst, src, rows, bytes, pitch);
}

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
    [](const Context &, const Contract::Args &a, const Contract::Attrs &at) { return std::make_unique<Plan>(a, at); },
    device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_cat)
