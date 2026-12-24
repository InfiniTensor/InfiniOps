#include "kernel_operator.h"

// The graph-qualified kernel uses block-aligned DataCopy. For eager rows
// ending inside a 32-byte block, transfer only the actual bytes at both
// boundaries and retain the same FP32 vector sequence and rounding points.
template<class T>
__aicore__ inline void staged_tail(GM_ADDR input, GM_ADDR output, int64_t rows, int64_t width) {
  using namespace AscendC;
  constexpr int tile = 1024;
  TPipe pipe;
  TBuf<TPosition::VECCALC> storage;
  pipe.InitBuffer(storage, 4 * tile * sizeof(float) + 3 * tile * sizeof(T));
  auto a = storage.Get<float>();
  auto b = a[tile];
  auto c = a[2 * tile];
  auto activation = a[3 * tile];
  auto gate = a[4 * tile].template ReinterpretCast<T>();
  auto value = gate[tile];
  auto rounded = gate[2 * tile];
  GlobalTensor<T> src, dst;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(input));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(output));
  const int64_t per_row = (width + tile - 1) / tile;
  for (int64_t i = GetBlockIdx(); i < rows * per_row; i += GetBlockNum()) {
    const auto row = i / per_row, col = i % per_row * tile;
    const int n = width - col < tile ? static_cast<int>(width - col) : tile;
    DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    const auto offset = row * 2 * width + col;
    if constexpr (sizeof(T) == 4) {
      DataCopyPad(a, src[offset], copy, pad);
      DataCopyPad(c, src[offset + width], copy, pad);
    } else {
      DataCopyPad(gate, src[offset], copy, pad);
      DataCopyPad(value, src[offset + width], copy, pad);
      PipeBarrier<PIPE_ALL>();
      Cast(a, gate, RoundMode::CAST_NONE, n);
    }
    PipeBarrier<PIPE_ALL>();
    Muls(b, a, -1.0f, n);
    PipeBarrier<PIPE_ALL>();
    Exp(activation, b, n);
    PipeBarrier<PIPE_ALL>();
    Adds(b, activation, 1.0f, n);
    PipeBarrier<PIPE_ALL>();
    Div(activation, a, b, n);
    PipeBarrier<PIPE_ALL>();
    if constexpr (sizeof(T) == 4) {
      Mul(b, activation, c, n);
      PipeBarrier<PIPE_ALL>();
      DataCopyPad(dst[row * width + col], b, copy);
    } else {
      Cast(rounded, activation, RoundMode::CAST_RINT, n);
      PipeBarrier<PIPE_ALL>();
      Cast(a, rounded, RoundMode::CAST_NONE, n);
      Cast(c, value, RoundMode::CAST_NONE, n);
      PipeBarrier<PIPE_ALL>();
      Mul(b, a, c, n);
      PipeBarrier<PIPE_ALL>();
      Cast(rounded, b, RoundMode::CAST_RINT, n);
      PipeBarrier<PIPE_ALL>();
      DataCopyPad(dst[row * width + col], rounded, copy);
    }
    PipeBarrier<PIPE_ALL>();
  }
}

extern "C" __global__ __aicore__ void infini_staged_tail_bf16(GM_ADDR x, GM_ADDR y, int64_t rows, int64_t width) {
  staged_tail<bfloat16_t>(x, y, rows, width);
}
extern "C" __global__ __aicore__ void infini_staged_tail_f16(GM_ADDR x, GM_ADDR y, int64_t rows, int64_t width) {
  staged_tail<half>(x, y, rows, width);
}
extern "C" __global__ __aicore__ void infini_staged_tail_f32(GM_ADDR x, GM_ADDR y, int64_t rows, int64_t width) {
  staged_tail<float>(x, y, rows, width);
}
