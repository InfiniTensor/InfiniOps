#ifdef INFINIOPS_ASCEND_KERNEL
namespace infini_softmax_rows {
using namespace AscendC;

// Each 64-element vector contributes one FP32 partial. For short rows,
// eight adjacent partials occupy exactly one 32-byte block.
template <bool MaxPass, uint32_t Groups>
__aicore__ inline void reduce(LocalTensor<float> x, LocalTensor<float> tmp,
                              LocalTensor<float> scale, uint32_t chunks, uint32_t valid, uint32_t n, uint32_t cap) {
  auto scalar = tmp[192], block = tmp[208];
  constexpr uint8_t stride = Groups == 8 ? 4 : Groups == 2 ? 2 : 1;
  if constexpr (Groups == 8) {
    // Fold each full BF16 row in FP32 before the horizontal reduction.
    // The original values are still needed to subtract or normalize.
    auto folded = x[12288];
    for (uint32_t r = 0; r < n; ++r) {
      const auto base = r * 4096;
      if constexpr (MaxPass)
        Max(folded[r * 2048], x[base], x[base + 2048], 2048);
      else
        Add(folded[r * 2048], x[base], x[base + 2048], 2048);
    }
    PipeBarrier<PIPE_V>();
    x = folded;
    chunks = valid = 32;
  } else if constexpr (Groups == 3) {
    // Fold the 1024-column prefix, then include just the rounded tail.
    // This keeps partial rows block-aligned without computing an extra
    // 448 padding values per row at width 1025.
    auto folded = tmp[1376 + cap];
    for (uint32_t r = 0; r < n; ++r) {
      auto row = x[r * chunks * 64];
      auto dst = folded[r * 512];
      if constexpr (MaxPass) Max(dst, row, row[512], 512);
      else Add(dst, row, row[512], 512);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t r = 0; r < n; ++r) {
      auto tail = x[r * chunks * 64 + 1024];
      auto dst = folded[r * 512];
      if constexpr (MaxPass) Max(dst, dst, tail, chunks * 64 - 1024);
      else Add(dst, dst, tail, chunks * 64 - 1024);
    }
    PipeBarrier<PIPE_V>();
    x = folded;
    chunks = valid = 8;
  }
  constexpr auto order = ReduceOrder::ORDER_ONLY_VALUE;
  if constexpr (MaxPass) {
    WholeReduceMax(tmp, x, 64, chunks * n, 1, 1, 8, order);
    PipeBarrier<PIPE_V>();
    WholeReduceMax(scalar, tmp, valid, n, 1, 1, stride, order);
  } else {
    WholeReduceSum(tmp, x, 64, chunks * n, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(scalar, tmp, valid, n, 1, 1, stride);
  }
  PipeBarrier<PIPE_V>();
  if constexpr (!MaxPass) {
    // One FP32 division per row. The denominator is at least one for
    // finite rows and propagates NaN for invalid rows.
    Div(scalar, tmp[1360], scalar, n);
    PipeBarrier<PIPE_V>();
  }
  if constexpr (Groups == 1 || Groups == 2) {
    // One broadcast block per vector repeat. Interleave Groups copies
    // so each scalar spans exactly the padded pitch of its own row.
    constexpr uint32_t rows = 16 / Groups;
    Brcb(block, scalar, (rows + 7) / 8, {1, 8});
    PipeBarrier<PIPE_V>();
    for (uint32_t k = 0; k < Groups; ++k)
      Brcb(scale[k * 8], block, rows, {Groups, Groups * 8});
  } else {
    Brcb(scale, scalar, 1, {1, 8});
  }
  PipeBarrier<PIPE_V>();
}

// A full-width BF16 tile holds three rows. Applying each scalar to a
// complete row saves a second broadcast into 192 separate blocks.
template <bool Normalize, uint32_t Groups>
__aicore__ inline void apply(LocalTensor<float> dst, LocalTensor<float> x,
                             LocalTensor<float> scale, uint32_t chunks, uint32_t n) {
  constexpr bool full = Groups == 8 || Groups == 3;
  BinaryRepeatParams broadcast{1, 1, 0, 8, 8, Groups && !full ? 1 : 0};
  const uint32_t repeats = full ? chunks : chunks * n;
  for (uint32_t i = 0; i < (full ? n : 1); ++i) {
    const uint32_t off = i * chunks * 64;
    if constexpr (Normalize)
      Mul(dst[off], x[off], scale[i * 8], 64, repeats, broadcast);
    else
      Sub(dst[off], x[off], scale[i * 8], 64, repeats, broadcast);
  }
}

template <class T, uint32_t Groups>
__aicore__ inline void run(GM_ADDR input, GM_ADDR output, uint32_t count,
                           uint32_t width, int aligned) {
  // Three BF16 rows use 144 KiB for queues and FP32 values. Leave
  // 24 KiB for folding, plus 1376 floats for reductions and broadcasts.
  constexpr uint32_t extra = Groups == 8 ? 6144 : Groups == 3 ? 2560 : 0;
  constexpr uint32_t batch = Groups == 8 ? 3 : Groups ? 16 / Groups : 1;
  constexpr uint32_t cap = Groups == 8 ? 12288 : Groups ? 8192 : 4096;
  constexpr bool bf16 = sizeof(T) == 2;
  TPipe pipe;
  TQue<QuePosition::VECIN, 2> inputs;
  TQue<QuePosition::VECOUT, 2> outputs;
  TBuf<QuePosition::VECCALC> scratch;
  pipe.InitBuffer(inputs, 2, cap * sizeof(T));
  pipe.InitBuffer(outputs, 2, cap * sizeof(T));
  pipe.InitBuffer(scratch, (1376 + extra + (bf16 ? cap : 0)) * sizeof(float));
  auto tmp = scratch.Get<float>(), scale = tmp[336];
  GlobalTensor<T> src, dst;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(input));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(output));
  const uint32_t pitch = Groups && Groups != 3 ? Groups * 512 : (width + 63) / 64 * 64;
  const uint32_t bytes = width * sizeof(T);
  const uint32_t gap = (pitch * sizeof(T) - bytes) / 32;
  const uint32_t chunks = pitch / 64;
  const uint32_t valid = (width + 63) / 64;
  Duplicate(tmp[1360], 1.f, 16);
  DataCopyPadExtParams<T> pad{false, 0, 0, 0};
  for (uint32_t row = GetBlockIdx() * batch; row < count; row += GetBlockNum() * batch) {
    const uint16_t n = count - row < batch ? count - row : batch;
    const uint32_t base = row * width;
    auto in = inputs.AllocTensor<T>();
    if (aligned && width == pitch) {
      DataCopy(in, src[base], n * pitch);
    } else {
      DataCopyExtParams load{n, bytes, 0, gap, 0};
      DataCopyPad(in, src[base], load, pad);
    }
    inputs.EnQue(in);
    in = inputs.DeQue<T>();
    auto out = outputs.AllocTensor<T>();
    LocalTensor<float> x;
    if constexpr (bf16) {
      x = tmp[1376];
      Cast(x, in, RoundMode::CAST_NONE, n * pitch);
      PipeBarrier<PIPE_V>();
    } else {
      x = in.template ReinterpretCast<float>();
    }
    // Mask only the last partial vector. The second reduction skips any
    // whole unused vectors via its mask and per-row block stride.
    const uint32_t tail = width % 64;
    if (tail) {
      uint64_t mask[2] = {~uint64_t(0) << tail, 0};
      Duplicate(x[width - tail], infini_vector::widen(0xff80), mask, n, 1,
                Groups && Groups < 8 ? pitch / 8 : 8);
      PipeBarrier<PIPE_V>();
    }
    reduce<true, Groups>(x, tmp, scale, chunks, valid, n, bf16 ? cap : 0);
    apply<false, Groups>(x, x, scale, chunks, n);
    PipeBarrier<PIPE_V>();
    Exp(x, x, n * pitch);
    PipeBarrier<PIPE_V>();
    reduce<false, Groups>(x, tmp, scale, chunks, valid, n, bf16 ? cap : 0);
    if constexpr (bf16) {
      apply<true, Groups>(x, x, scale, chunks, n);
      PipeBarrier<PIPE_V>();
      Cast(out, x, RoundMode::CAST_RINT, n * pitch);
    } else {
      apply<true, Groups>(out, x, scale, chunks, n);
    }
    inputs.FreeTensor(in);
    outputs.EnQue(out);
    out = outputs.DeQue<T>();
    if (aligned && width == pitch) {
      DataCopy(dst[base], out, n * pitch);
    } else {
      DataCopyExtParams store{n, bytes, gap, 0, 0};
      DataCopyPad(dst[base], out, store);
    }
    outputs.FreeTensor(out);
  }
}
} // namespace infini_softmax_rows

extern "C" __global__ __aicore__ void infini_softmax_rows_forward(
    GM_ADDR input, GM_ADDR output, uint32_t count, uint32_t width, int bf16, int aligned) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  using namespace infini_softmax_rows;
  if (width <= 512) {
    if (bf16) run<bfloat16_t, 1>(input, output, count, width, aligned);
    else run<float, 1>(input, output, count, width, aligned);
  } else if (width <= 1024) {
    if (bf16) run<bfloat16_t, 2>(input, output, count, width, aligned);
    else run<float, 2>(input, output, count, width, aligned);
  } else if (width <= 1536) {
    if (bf16) run<bfloat16_t, 3>(input, output, count, width, aligned);
    else run<float, 3>(input, output, count, width, aligned);
  } else if (width == 4096 && bf16) {
    run<bfloat16_t, 8>(input, output, count, width, aligned);
  } else {
    if (bf16) run<bfloat16_t, 0>(input, output, count, width, aligned);
    else run<float, 0>(input, output, count, width, aligned);
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/softmax.h>
#include "aclrtlaunch_infini_softmax_rows_forward.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;

struct Rows final : sdk::Implementation<contracts::Softmax> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    const auto &x = a.input;
    if (!active(c) || !x.ndim() || !x.numel() || x.numel() > INT32_MAX ||
        (v.dim != -1 && v.dim != int64_t(x.ndim()) - 1) || x.size(-1) > 4096 ||
        (x.dtype() != DataType::kFloat32 && x.dtype() != DataType::kBFloat16) ||
        x.dtype() != a.out.dtype() || !all_dense({&x, &a.out}))
      return Support::No("Ascend910B2C Softmax rows require dense same-type FP32/BF16 "
                         "on a nonempty last axis of at most 4096 elements and an active stream");
    return Support::Yes();
  }

  void execute(const Context &c, const Args &a, const Attrs &) override {
    const uint32_t width = a.input.size(-1), count = a.input.numel() / width;
    const bool bf16 = a.input.dtype() == DataType::kBFloat16;
    const uint32_t batch = width <= 1536 ? 16 / ((width + 511) / 512)
                                         : (width == 4096 && bf16 ? 3 : 1);
    const uint32_t tiles = (count + batch - 1) / batch;
    const auto alignment = reinterpret_cast<uintptr_t>(a.input.data()) |
                           reinterpret_cast<uintptr_t>(a.out.data());
    check(aclrtlaunch_infini_softmax_rows_forward(std::min(tiles, 40u),
        static_cast<aclrtStream>(c.stream), ptr(a.input), ptr(a.out), count, width,
        bf16, (alignment & 31) == 0));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(VARIANT, Rows)
