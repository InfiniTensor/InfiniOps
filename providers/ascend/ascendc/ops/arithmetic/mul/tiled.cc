namespace infini_tiled_mul {
constexpr unsigned tile = 7680;
}

#ifdef INFINIOPS_ASCEND_KERNEL
namespace infini_tiled_mul {
using namespace AscendC;

template <typename T, bool broadcast>
__aicore__ inline void run(GM_ADDR left, GM_ADDR right, GM_ADDR out,
                           uint32_t width, uint32_t sx, uint32_t sy, uint32_t jobs, uint32_t batch) {
  // Two input queues and one output queue, double buffered. FP32 uses
  // 180 KiB. BF16 uses 90 KiB plus two FP32 vectors (60 KiB) in UB.
  TPipe pipe;
  TQue<QuePosition::VECIN, 2> xs, ys;
  TQue<QuePosition::VECOUT, 2> zs;
  TBuf<QuePosition::VECCALC> scratch;
  pipe.InitBuffer(xs, 2, tile * sizeof(T));
  pipe.InitBuffer(ys, 2, tile * sizeof(T));
  pipe.InitBuffer(zs, 2, tile * sizeof(T));
  if constexpr (sizeof(T) == 2)
    pipe.InitBuffer(scratch, 2 * tile * sizeof(float));
  GlobalTensor<T> x, y, z;
  x.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(left));
  y.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(right));
  z.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(out));
  const uint32_t columns = (width + tile - 1) / tile;
  // Avoid loading a full tile on one core and a tiny tail on another
  // when a broadcast vector spans several blocks.
  const uint32_t chunk = broadcast ? ((width + columns - 1) / columns + 15) / 16 * 16 : tile;
  DataCopyPadExtParams<T> pad{false, 0, 0, 0};
  // The grid is a multiple of columns for the broadcast specialization.
  // Each core keeps its feature segment resident across all its row groups.
  LocalTensor<T> v;
  if constexpr (broadcast) {
    const uint32_t start = (GetBlockIdx() % columns) * chunk;
    const uint32_t size = width - start < chunk ? width - start : chunk;
    DataCopyExtParams load{1, uint32_t(size * sizeof(T)), 0, 0, 0};
    auto b = ys.AllocTensor<T>();
    DataCopyPad(b, y[start], load, pad);
    ys.EnQue(b);
    v = ys.DeQue<T>();
    if constexpr (sizeof(T) == 2) {
      auto q = scratch.Get<float>()[tile];
      Cast(q, v, RoundMode::CAST_NONE, size);
      PipeBarrier<PIPE_V>();
    }
  }
  for (uint32_t i = GetBlockIdx() * batch; i < jobs; i += GetBlockNum() * batch) {
    const uint32_t row = columns == 1 ? i : i / columns;
    const uint32_t col = (i - row * columns) * chunk;
    const uint32_t segment = width - col < chunk ? width - col : chunk;
    const uint32_t count = jobs - i < batch ? jobs - i : batch;
    const uint32_t n = segment * count;
    DataCopyExtParams bytes{1, uint32_t(n * sizeof(T)), 0, 0, 0};
    auto a = xs.AllocTensor<T>();
    auto load = bytes;
    if constexpr (!broadcast) {
      if (count > 1) {
        load.blockCount = count;
        load.blockLen = width * sizeof(T);
        load.srcStride = (sx - width) * sizeof(T);
      }
    }
    DataCopyPad(a, x[row * sx + col], load, pad);
    xs.EnQue(a);
    if constexpr (!broadcast) {
      auto b = ys.AllocTensor<T>();
      if (count > 1) load.srcStride = (sy - width) * sizeof(T);
      DataCopyPad(b, y[row * sy + col], load, pad);
      ys.EnQue(b);
      v = ys.DeQue<T>();
    }
    auto u = xs.DeQue<T>();
    auto product = zs.AllocTensor<T>();
    const uint32_t vector_size = broadcast ? segment : n;
    if constexpr (sizeof(T) == 2) {
      auto p = scratch.Get<float>();
      auto q = p[tile];
      Cast(p, u, RoundMode::CAST_NONE, n);
      if constexpr (!broadcast) Cast(q, v, RoundMode::CAST_NONE, n);
      PipeBarrier<PIPE_V>();
      for (uint32_t j = 0; j < n; j += vector_size)
        Mul(p[j], p[j], q, vector_size);
      PipeBarrier<PIPE_V>();
      Cast(product, p, RoundMode::CAST_RINT, n);
      PipeBarrier<PIPE_V>();
    } else {
      for (uint32_t j = 0; j < n; j += vector_size)
        Mul(product[j], u[j], v, vector_size);
    }
    xs.FreeTensor(u);
    if constexpr (!broadcast) ys.FreeTensor(v);
    zs.EnQue(product);
    auto result = zs.DeQue<T>();
    DataCopyPad(z[row * width + col], result, bytes);
    zs.FreeTensor(result);
  }
  if constexpr (broadcast) ys.FreeTensor(v);
}
} // namespace infini_tiled_mul

extern "C" __global__ __aicore__ void infini_mul_tiled(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t width, uint32_t sx, uint32_t sy,
    uint32_t jobs, uint32_t bf16, uint32_t batch, uint32_t reuse) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  using infini_tiled_mul::run;
  if (reuse) {
    if (bf16) run<bfloat16_t, true>(x, y, z, width, sx, sy, jobs, batch);
    else run<float, true>(x, y, z, width, sx, sy, jobs, batch);
  } else {
    if (bf16) run<bfloat16_t, false>(x, y, z, width, sx, sy, jobs, batch);
    else run<float, false>(x, y, z, width, sx, sy, jobs, batch);
  }
}
#else
#include "../../launch.h"
#include <algorithm>
#include <infini/ops/contracts/mul.h>
#include "aclrtlaunch_infini_mul_tiled.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
using infini_tiled_mul::tile;

// Mul has already checked trailing broadcast, storage spans and types.
// A zero pitch reuses the same feature vector for every token. Only fold
// higher axes into rows when they are contiguous or singletons.
bool pitch(const Tensor &x, size_t width, size_t count, uint32_t &step) {
  if (!x.ndim() || x.size(-1) != width || x.strides().back() != 1) return false;
  if (x.numel() == width) {
    step = 0;
    return true;
  }
  if (x.numel() != count) return false;
  if (x.IsContiguous()) {
    step = width;
    return true;
  }
  const auto stride = x.stride(x.ndim() - 2);
  if (x.size(-2) != count / width || stride < 0 ||
      size_t(stride) > (INT32_MAX - width) / (count / width - 1)) return false;
  step = stride;
  return true;
}

struct TiledMul final : sdk::Implementation<contracts::Mul> {
  static Support supports(const Context &c, const Args &a, const Attrs &) {
    namespace rt = infini::rt::runtime;
    if (!active(c) || infini::rt::runtime_device_type() != c.device.type())
      return Support::No("AscendC Mul requires an active Ascend910B2C stream");
    const auto owner = rt::CurrentGraphContext(static_cast<rt::Stream>(c.stream));
    if (!owner.valid() || owner.device != c.device)
      return Support::No("AscendC Mul requires a compatible InfiniRT stream");
    const auto &out = a.out;
    if ((out.dtype() != DataType::kBFloat16 && out.dtype() != DataType::kFloat32) ||
        !out.ndim() || !out.numel() || out.numel() > INT32_MAX || !out.IsContiguous() ||
        (out.data() && (out.data() == a.input.data() || out.data() == a.other.data())))
      return Support::No("AscendC Mul requires disjoint nonempty contiguous FP32/BF16 output");
    uint32_t s;
    if (!pitch(a.input, out.size(-1), out.numel(), s) ||
        !pitch(a.other, out.size(-1), out.numel(), s))
      return Support::No("AscendC Mul requires dense, pitched or row-broadcast inputs");
    return Support::Yes();
  }

  TiledMul(const Context &, const Args &a, const Attrs &) {
    const auto count = a.out.numel();
    width = a.out.size(-1);
    if (!pitch(a.input, width, count, sx) || !pitch(a.other, width, count, sy))
      throw std::invalid_argument("unsupported AscendC Mul layout");
    if (sx == width && sy == width) width = count;
    const uint32_t columns = (width + tile - 1) / tile;
    jobs = (count / width) * columns;
    blocks = jobs < 40 ? jobs : 40;
    reuse = sy == 0 && sx == width && columns <= blocks;
    if (reuse) blocks -= blocks % columns;
    // Batch whole rows only. Both GM gaps must fit a DMA stride, and
    // every row in the local buffer must start on a 32-byte boundary.
    const auto max_gap = UINT32_MAX / a.out.element_size();
    const bool pitched = sx >= width && sy >= width &&
                         sx - width <= max_gap && sy - width <= max_gap;
    if ((reuse || pitched) && width <= tile && width % 16 == 0) {
      batch = std::min(8u, tile / width);
      blocks = std::min(blocks, (jobs + batch - 1) / batch);
    }
  }

  void execute(const Context &c, const Args &a, const Attrs &) override {
    check(aclrtlaunch_infini_mul_tiled(blocks, static_cast<aclrtStream>(c.stream),
          ptr(a.input), ptr(a.other), ptr(a.out), width, sx, sy, jobs,
          a.out.dtype() == DataType::kBFloat16, batch, reuse));
  }
  uint32_t width, sx, sy, jobs, blocks, reuse, batch = 1;
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(VARIANT, TiledMul)
