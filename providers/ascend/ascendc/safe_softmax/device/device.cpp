#include "kernel_operator.h"

using namespace AscendC;

// Postprocess only the all-masked rows. The original ACLNN probabilities,
// including any NaN payloads, are left untouched for all other rows.
extern "C" __global__ __aicore__ void infini_safe_softmax_rows(GM_ADDR input, GM_ADDR output) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  constexpr unsigned width = 4096, rows = 65536, halves = 2 * width;
  GlobalTensor<int32_t> x;
  GlobalTensor<float> y;
  x.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(input));
  y.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output));
  TPipe pipe;
  TQue<QuePosition::VECIN, 1> in, prefixes;
  TQue<QuePosition::VECOUT, 1> out;
  TBuf<QuePosition::VECCALC> scratch;
  constexpr unsigned tile = 16, burst = 8;
  static_assert(rows % tile == 0 && burst * sizeof(int32_t) == 32);
  pipe.InitBuffer(prefixes, 1, tile * burst * sizeof(int32_t));
  pipe.InitBuffer(in, 1, width * sizeof(int32_t));
  pipe.InitBuffer(out, 1, width * sizeof(float));
  pipe.InitBuffer(scratch, (3 * halves + 192) * sizeof(float));
  auto a = scratch.Get<float>(), b = a[halves], bias = b[halves], sums = bias[halves];

  // -inf is 0xff800000. Its two signed halfwords are -128 and 0.
  // Form the additive inverse in the same word order. Every conversion
  // and subtraction is exact (absolute difference <= 32895). Reducing
  // nonnegative differences tests zero with no cancellation or underflow.
  auto words = a.ReinterpretCast<int32_t>();
  Duplicate(words, int32_t(0x00800000), width);
  PipeBarrier<PIPE_V>();
  Cast(bias, words.ReinterpretCast<int16_t>(), RoundMode::CAST_NONE, halves);
  PipeBarrier<PIPE_V>();
  for (unsigned start = GetBlockIdx() * tile; start < rows; start += GetBlockNum() * tile) {
    // A single counterexample proves the row cannot need repair. Gather
    // one aligned block per row. The fallback below still checks all bits.
    auto first = prefixes.AllocTensor<int32_t>();
    DataCopyParams slice{tile, 1, width / burst - 1, 0};
    DataCopy(first, x[start * width], slice);
    prefixes.EnQue(first);
    first = prefixes.DeQue<int32_t>();
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    for (unsigned i = 0; i < tile; ++i) {
      if (first.GetValue(i * burst) != -8388608) continue; // signed 0xff800000
      const unsigned row = start + i;
      auto data = in.AllocTensor<int32_t>();
      DataCopy(data, x[row * width], width);
      in.EnQue(data);
      data = in.DeQue<int32_t>();
      Cast(a, data.ReinterpretCast<int16_t>(), RoundMode::CAST_NONE, halves);
      in.FreeTensor(data);
      PipeBarrier<PIPE_V>();
      Add(b, a, bias, halves);
      PipeBarrier<PIPE_V>();
      Abs(a, b, halves);
      PipeBarrier<PIPE_V>();
      WholeReduceSum(sums, a, 64, 128, 1, 1, 8);
      PipeBarrier<PIPE_V>();
      WholeReduceSum(sums[128], sums, 64, 2, 1, 1, 8);
      SetFlag<HardEvent::V_S>(EVENT_ID0);
      WaitFlag<HardEvent::V_S>(EVENT_ID0);
      if (sums.GetValue(128) == 0.f && sums.GetValue(129) == 0.f) {
        auto zeros = out.AllocTensor<float>();
        Duplicate(zeros, 0.f, width);
        out.EnQue(zeros);
        zeros = out.DeQue<float>();
        DataCopy(y[row * width], zeros, width);
        out.FreeTensor(zeros);
      }
    }
    prefixes.FreeTensor(first);
  }
}
