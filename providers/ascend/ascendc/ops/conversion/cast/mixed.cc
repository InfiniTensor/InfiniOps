namespace infini_mixed_cast {
// Keep 12K elements in a tile. Give the FP32 side longer contiguous
// rows, especially on store. Two I/O buffers plus BF16 scratch use 168 KiB.
constexpr unsigned tile = 12288;
template<bool Widen> struct Tile {
  static constexpr unsigned long_side = Widen ? 256 : 128;
  static constexpr unsigned short_side = tile / long_side;
  static constexpr unsigned width = Widen ? short_side : long_side;
  static constexpr unsigned height = Widen ? long_side : short_side;
};
}

#ifdef INFINIOPS_ASCEND_KERNEL
namespace infini_mixed_cast {
using namespace AscendC;

// Transpose the BF16 side only. Repeat over the longer tile dimension
// to minimize the number of address lists.
template<bool Widen>
__aicore__ inline void transpose(LocalTensor<bfloat16_t> dst, LocalTensor<bfloat16_t> src) {
  constexpr auto long_side = Tile<Widen>::long_side;
  constexpr auto short_side = Tile<Widen>::short_side;
  const auto x = src.GetPhyAddr(), y = dst.GetPhyAddr();
#pragma unroll
  for (unsigned i = 0; i < short_side; i += 16) {
    uint64_t in[16], out[16];
#pragma unroll
    for (unsigned j = 0; j < 16; ++j) {
      const auto vertical = (j * short_side + i) * 2;
      const auto horizontal = (i + j) * long_side * 2;
      in[j] = x + (Widen ? vertical : horizontal);
      out[j] = y + (Widen ? horizontal : vertical);
    }
    TransDataTo5HD<uint16_t>(out, in, TransDataTo5HDParams{
        false, false, long_side / 16, Widen ? 1 : short_side, Widen ? short_side : 1});
  }
}

template<class X, class Y>
__aicore__ inline void convert(GM_ADDR input, GM_ADDR output,
                               uint32_t rows, uint32_t cols, uint32_t jobs) {
  constexpr auto width = Tile<sizeof(X) == 2>::width;
  constexpr auto height = Tile<sizeof(X) == 2>::height;
  TPipe pipe;
  TQue<QuePosition::VECIN, 2> loads;
  TQue<QuePosition::VECOUT, 2> stores;
  TBuf<TPosition::VECCALC> scratch;
  pipe.InitBuffer(loads, 2, tile * sizeof(X));
  pipe.InitBuffer(stores, 2, tile * sizeof(Y));
  pipe.InitBuffer(scratch, tile * sizeof(bfloat16_t));
  GlobalTensor<X> x;
  GlobalTensor<Y> y;
  x.SetGlobalBuffer(reinterpret_cast<__gm__ X *>(input));
  y.SetGlobalBuffer(reinterpret_cast<__gm__ Y *>(output));
  const uint32_t across = (cols + width - 1) / width;
  const uint32_t down = (rows + height - 1) / height;
  for (uint32_t job = GetBlockIdx(); job < jobs; job += GetBlockNum()) {
    const uint32_t plane = job / (across * down);
    const uint32_t base = plane * rows * cols;
    // Schedule adjacent tiles along the contiguous FP32 dimension.
    const uint32_t r = (sizeof(X) == 2 ? job % down : job / across % down) * height;
    const uint32_t c = (sizeof(X) == 2 ? job / down % across : job % across) * width;
    const uint32_t h = rows - r < height ? rows - r : height;
    const uint32_t w = cols - c < width ? cols - c : width;
    const uint32_t src = base + r * cols + c, dst = base + c * rows + r;
    // GM gaps use bytes. UB gaps use blocks after 32-byte rounding.
    DataCopyExtParams read{uint16_t(h), uint32_t(w * sizeof(X)), uint32_t((cols - w) * sizeof(X)),
                           uint32_t((width - w) * sizeof(X) / 32), 0};
    DataCopyExtParams write{uint16_t(w), uint32_t(h * sizeof(Y)), uint32_t((height - h) * sizeof(Y) / 32),
                            uint32_t((rows - h) * sizeof(Y)), 0};
    auto raw = loads.AllocTensor<X>();
    DataCopyPad(raw, x[src], read, DataCopyPadExtParams<X>{false, 0, 0, 0});
    loads.EnQue(raw);
    auto a = loads.DeQue<X>();
    auto b = stores.AllocTensor<Y>();
    constexpr auto mode = sizeof(X) == 2 ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
    auto tmp = scratch.Get<bfloat16_t>();
    if constexpr (sizeof(X) == 2) {
      transpose<true>(tmp, a);
      PipeBarrier<PIPE_V>();
      Cast(b, tmp, mode, tile);
    } else {
      Cast(tmp, a, mode, tile);
      PipeBarrier<PIPE_V>();
      transpose<false>(b, tmp);
    }
    PipeBarrier<PIPE_V>();
    stores.EnQue(b);
    loads.FreeTensor(a);
    auto ready = stores.DeQue<Y>();
    DataCopyPad(y[dst], ready, write);
    stores.FreeTensor(ready);
  }
}
} // namespace infini_mixed_cast

extern "C" __global__ __aicore__ void infini_mixed_cast_kernel(
    GM_ADDR input, GM_ADDR output, uint32_t rows, uint32_t cols,
    uint32_t jobs, uint32_t widen) {
  if (widen)
    infini_mixed_cast::convert<bfloat16_t, float>(input, output, rows, cols, jobs);
  else
    infini_mixed_cast::convert<float, bfloat16_t>(input, output, rows, cols, jobs);
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/cast.h>
#include <infini/rt/extensions.h>
#include "aclrtlaunch_infini_mixed_cast_kernel.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
using namespace infini_mixed_cast;

// Only the last two axes can exchange physical order. All leading axes
// must enumerate tightly packed matrices in the original logical order.
bool swapped(const Tensor &t) {
  if (t.ndim() < 2) return false;
  const auto last = t.ndim() - 1;
  if (t.stride(last - 1) != 1 || t.stride(last) != ptrdiff_t(t.size(last - 1))) return false;
  size_t span = t.size(last) * t.size(last - 1);
  for (size_t i = last - 1; i-- > 0;) {
    if (t.size(i) > 1 && t.stride(i) != ptrdiff_t(span)) return false;
    span *= t.size(i);
  }
  return true;
}

struct MixedCast final : sdk::Implementation<contracts::Cast> {
  uint32_t rows = 0, cols = 0, jobs = 0;

  static Support supports(const Context &c, const Args &a, const Attrs &) {
    const auto x = a.input.dtype(), y = a.out.dtype();
    constexpr auto f = DataType::kFloat32, b = DataType::kBFloat16;
    if (!((x == f && y == b) || (x == b && y == f)) ||
        !a.out.numel() || a.out.numel() > INT32_MAX)
      return Support::No("AscendC mixed Cast requires a nonempty BF16/FP32 pair with 32-bit indexing");
    if (!active(c) || infini::rt::runtime_device_type() != c.device.type())
      return Support::No("AscendC mixed Cast requires an active Ascend910B2C stream");
    const auto owner = infini::rt::runtime::CurrentGraphContext(
        static_cast<infini::rt::runtime::Stream>(c.stream));
    if (!owner.valid() || owner.device != c.device)
      return Support::No("AscendC mixed Cast requires a matching InfiniRT stream");
    if (a.input.shape() != a.out.shape() || dense(a.input) == dense(a.out) ||
        !swapped(dense(a.input) ? a.out : a.input))
      return Support::No("AscendC mixed Cast requires exactly one packed matrix transpose");
    const auto rank = a.out.ndim();
    if (a.out.size(rank - 1) > 65535 || a.out.size(rank - 2) > 65535)
      return Support::No("AscendC mixed Cast matrix exceeds supported DMA pitch");
    return Support::Yes();
  }

  MixedCast(const Context &, const Args &a, const Attrs &) {
    const uint32_t n = a.out.numel();
    const auto rank = a.input.ndim();
    rows = a.input.size(rank - 2);
    cols = a.input.size(rank - 1);
    if (!dense(a.input)) std::swap(rows, cols);
    const bool widen = a.input.element_size() == 2;
    const auto height = widen ? Tile<true>::height : Tile<false>::height;
    const auto width = widen ? Tile<true>::width : Tile<false>::width;
    jobs = n / (rows * cols) * ((rows + height - 1) / height) * ((cols + width - 1) / width);
  }

  void execute(const Context &c, const Args &a, const Attrs &) override {
    check(aclrtlaunch_infini_mixed_cast_kernel(std::min(40u, jobs),
        static_cast<aclrtStream>(c.stream), ptr(a.input), ptr(a.out),
        rows, cols, jobs, a.input.dtype() == DataType::kBFloat16));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, MixedCast)
