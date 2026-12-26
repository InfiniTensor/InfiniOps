#include <cuda_runtime.h>
#include "../../../../../common/gpu/flash_attn_varlen_func.h"

#ifdef INFINIOPS_HYGON_TILE_ATTENTION
#include "../tiled.cuh"
namespace {
struct Dense final : sdk::Implementation<contracts::FlashAttnVarlenFunc> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!tiled::valid_stream(ctx))
      return Support::No("DTK attention requires a stream on the active device");
    if (a.k.size(0) <= 256) return Native::supports(ctx, a, v);
    if (a.alibi_slopes || a.block_table || !tiled::domain<Contract>(ctx, a, v))
      return Support::No("tiled attention requires one dense BF16 D72 sequence on gfx936");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (a.k.size(0) <= 256) return Native{}.execute(ctx, a, v);
    constexpr int rows = 2, tiles = 4, waves = 4, block_rows = 16 * rows * waves;
    auto s = tiled::shape(a.q, v);
    dim3 grid((s.n + block_rows - 1) / block_rows, s.heads);
    auto lse = a.softmax_lse ? static_cast<float *>(const_cast<void *>(a.softmax_lse->data())) : nullptr;
    auto launch = [&](auto tail) {
      tiled::forward<rows, tiles, waves, decltype(tail)::value>
          <<<grid, waves * 64, 0, static_cast<Stream>(ctx.stream)>>>(
              tiled::read_pack(a.q), tiled::read_pack(a.k), tiled::read_pack(a.v),
              tiled::write_pack(a.out), lse, s);
    };
    if (s.n % block_rows || s.n % (tiles * 16)) launch(std::true_type{});
    else launch(std::false_type{});
    check_launch();
  }
};
} // namespace
#else
using Dense = Native;
#endif

INFINIOPS_IMPLEMENTATION(DOMAIN, Dense)
