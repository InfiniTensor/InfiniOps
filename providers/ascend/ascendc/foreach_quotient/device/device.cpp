#include "kernel_operator.h"

using namespace AscendC;

// The 910B2C vector Div and Axpy instructions differ from direct FP32
// division and single-rounding accumulation. Use the scalar unit on UB
// tiles, including the final short tile, with no host readback.
extern "C" __global__ __aicore__ void infini_foreach_quotient(
    GM_ADDR self, GM_ADDR other, GM_ADDR third, float alpha, int64_t count, int32_t inputs) {
  constexpr int tile = 1024;
  TPipe pipe;
  TBuf<TPosition::VECCALC> storage;
  pipe.InitBuffer(storage, 3 * tile * sizeof(float));
  auto output = storage.Get<float>();
  auto numerator = output[tile];
  auto denominator = output[2 * tile];
  GlobalTensor<float> dst, lhs, rhs;
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(self));
  if (inputs >= 2)
    lhs.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(other));
  if (inputs == 3)
    rhs.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(third));
  for (int64_t offset = GetBlockIdx() * tile; offset < count; offset += GetBlockNum() * tile) {
    const int n = count - offset < tile ? static_cast<int>(count - offset) : tile;
    DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> pad{false, 0, 0, 0};
    DataCopyPad(output, dst[offset], copy, pad);
    if (inputs >= 2)
      DataCopyPad(numerator, lhs[offset], copy, pad);
    if (inputs == 3)
      DataCopyPad(denominator, rhs[offset], copy, pad);
    PipeBarrier<PIPE_ALL>();
    for (int i = 0; i < n; ++i) {
      const float value = output.GetValue(i);
      if (inputs >= 2) {
        const float term = inputs == 3 ? numerator.GetValue(i) / denominator.GetValue(i)
                                       : numerator.GetValue(i);
        output.SetValue(i, alpha * term + value);
      } else {
        output.SetValue(i, value / alpha);
      }
    }
    PipeBarrier<PIPE_ALL>();
    DataCopyPad(dst[offset], output, copy);
    PipeBarrier<PIPE_ALL>();
  }
}
