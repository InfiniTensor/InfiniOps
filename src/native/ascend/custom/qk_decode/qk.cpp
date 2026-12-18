#include "kernel_operator.h"
using namespace AscendC;

// One vector core per head, with a packed 8Q + 1K + 1V projection.
extern "C" __global__ __aicore__ void qk_decode_checked(
    GM_ADDR input, GM_ADDR q_gamma, GM_ADDR k_gamma, GM_ADDR positions,
    GM_ADDR table, GM_ADDR query, GM_ADDR key, GM_ADDR value, int32_t tokens,
    int64_t rows, float eps) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, 8192);
  auto x = buf.Get<bfloat16_t>();
  auto weight = x[128];
  auto cs = x[256];
  auto y = x[384];
  auto fp = buf.Get<float>()[256];
  auto w = fp[128];
  auto trig = fp[256];
  auto tmp = fp[384];
  auto work = fp[512];
  auto sum = fp[768];
  GlobalTensor<int64_t> pos;
  pos.SetGlobalBuffer((__gm__ int64_t*)positions);
  GlobalTensor<bfloat16_t> src, dst, gamma, rope;
  src.SetGlobalBuffer((__gm__ bfloat16_t*)input);
  rope.SetGlobalBuffer((__gm__ bfloat16_t*)table);
  for (int i = GetBlockIdx(); i < tokens * 10; i += GetBlockNum()) {
    const int token = i / 10;
    const int head = i % 10;
    PipeBarrier<PIPE_ALL>();
    DataCopy(x, src[i * 128], 128);
    if (head == 9) {
      dst.SetGlobalBuffer((__gm__ bfloat16_t*)value + token * 128);
      PipeBarrier<PIPE_ALL>();
      DataCopy(dst, x, 128);
      continue;
    }
    const bool is_q = head < 8;
    dst.SetGlobalBuffer(is_q ? (__gm__ bfloat16_t*)query +
                                   (token * 8 + head) * 128
                             : (__gm__ bfloat16_t*)key + token * 128);
    gamma.SetGlobalBuffer((__gm__ bfloat16_t*)(is_q ? q_gamma : k_gamma));
    DataCopy(weight, gamma, 128);
    const int64_t position = pos.GetValue(token);
    if (position < 0 || position >= rows) {
      // Invalid replay metadata must never address memory outside the table.
      AscendC::Trap();
      return;
    }
    DataCopy(cs, rope[position * 128], 128);
    PipeBarrier<PIPE_ALL>();
    Cast(fp, x, RoundMode::CAST_NONE, 128);
    Cast(w, weight, RoundMode::CAST_NONE, 128);
    Cast(trig, cs, RoundMode::CAST_NONE, 128);
    PipeBarrier<PIPE_V>();
    Mul(tmp, fp, fp, 128);
    PipeBarrier<PIPE_V>();
    ReduceSum(sum, tmp, work, 128);
    PipeBarrier<PIPE_ALL>();
    float mean = sum.GetValue(0) / 128.0f + eps;
    Duplicate(sum, mean, 8);
    PipeBarrier<PIPE_V>();
    Sqrt(sum, sum, 8);
    PipeBarrier<PIPE_ALL>();
    Muls(fp, fp, 1.0f / sum.GetValue(0), 128);
    PipeBarrier<PIPE_V>();
    Mul(fp, fp, w, 128);
    PipeBarrier<PIPE_V>();
    Cast(y, fp, RoundMode::CAST_RINT, 128);
    PipeBarrier<PIPE_V>();
    Cast(fp, y, RoundMode::CAST_NONE, 128);
    PipeBarrier<PIPE_V>();
    Mul(tmp, fp, trig, 64);
    Mul(tmp[64], fp[64], trig, 64);
    Mul(work, fp[64], trig[64], 64);
    Mul(work[64], fp, trig[64], 64);
    PipeBarrier<PIPE_V>();
    Sub(fp, tmp, work, 64);
    Add(fp[64], tmp[64], work[64], 64);
    PipeBarrier<PIPE_V>();
    Cast(y, fp, RoundMode::CAST_RINT, 128);
    PipeBarrier<PIPE_ALL>();
    DataCopy(dst, y, 128);
  }
}
