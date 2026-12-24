#include "kernel_operator.h"

using namespace AscendC;

// TP4 Qwen4: each AIV owns 32 value rows for one of eight heads.
// Keep the recurrent state in FP32 UB across the entire packed sequence.
namespace {
__aicore__ inline void DotRows(LocalTensor<float> dst, LocalTensor<float> state,
                               LocalTensor<float> x, LocalTensor<float> tmp,
                               LocalTensor<float> sums) {
  Mul(tmp, state, x, 64, 32, {1, 1, 1, 16, 16, 0});
  Mul(tmp[64], state[64], x[64], 64, 32, {1, 1, 1, 16, 16, 0});
  PipeBarrier<PIPE_V>();
  BlockReduceSum(sums, tmp, 64, 64, 1, 1, 8);
  PipeBarrier<PIPE_V>();
  WholeReduceSum(dst, sums, 16, 32, 1, 1, 2);
  PipeBarrier<PIPE_V>();
}
}

extern "C" __global__ __aicore__ void qwen4_b3_scan(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR initial, GM_ADDR final_state, GM_ADDR output,
    int64_t start, int64_t length, int64_t seq, float scale) {
  constexpr int N = 4096;
  int lane = GetBlockIdx();
  int h = lane / 4;
  int row = lane * 32;
  int st = seq * 131072 + lane * N;
  TPipe pipe;
  TBuf<QuePosition::VECCALC> ub;
  pipe.InitBuffer(ub, 96 * 1024);
  auto state = ub.Get<float>();
  auto tmp = state[N];
  auto sums = tmp[N];
  auto query = sums[512];
  auto key = query[128];
  auto value = key[128];
  auto dot = value[32];
  auto broad = dot[32];
  auto decay = broad[256];
  auto mult = decay[8];
  auto raw = ub.Get<bfloat16_t>()[20480];
  GlobalTensor<bfloat16_t> qg, kg, vg, bg, ig, fg, og;
  GlobalTensor<float> gg;
  qg.SetGlobalBuffer((__gm__ bfloat16_t*)q);
  kg.SetGlobalBuffer((__gm__ bfloat16_t*)k);
  vg.SetGlobalBuffer((__gm__ bfloat16_t*)v);
  bg.SetGlobalBuffer((__gm__ bfloat16_t*)beta);
  gg.SetGlobalBuffer((__gm__ float*)g);
  ig.SetGlobalBuffer((__gm__ bfloat16_t*)initial);
  fg.SetGlobalBuffer((__gm__ bfloat16_t*)final_state);
  og.SetGlobalBuffer((__gm__ bfloat16_t*)output);
  DataCopy(raw, ig[st], N);
  PipeBarrier<PIPE_ALL>();
  Cast(state, raw, RoundMode::CAST_NONE, N);
  PipeBarrier<PIPE_ALL>();
  for (int t = start; t < start + length; ++t) {
    int pos = t * 512 + (h / 2) * 128;
    DataCopy(raw, qg[pos], 128);
    DataCopy(raw[128], kg[pos], 128);
    DataCopy(raw[256], vg[t * 1024 + row], 32);
    DataCopy(decay, gg[t * 8], 8);
    DataCopyPad(raw[288], bg[t * 8], DataCopyExtParams{1,16,0,0,0},
                DataCopyPadExtParams<bfloat16_t>{});
    PipeBarrier<PIPE_ALL>();
    Exp(decay, decay, 8);
    Cast(mult, raw[288], RoundMode::CAST_NONE, 8);
    Cast(value, raw[256], RoundMode::CAST_NONE, 32);
    Cast(query, raw, RoundMode::CAST_NONE, 128);
    Cast(key, raw[128], RoundMode::CAST_NONE, 128);
    PipeBarrier<PIPE_ALL>();
    Muls(state, state, decay.GetValue(h), N);
    PipeBarrier<PIPE_V>();
    DotRows(dot, state, key, tmp, sums);
    Sub(dot, value, dot, 32);
    PipeBarrier<PIPE_V>();
    Muls(dot, dot, mult.GetValue(h), 32);
    PipeBarrier<PIPE_V>();
    Brcb(broad, dot, 4, {1, 8});
    PipeBarrier<PIPE_V>();
    Mul(tmp, broad, key, 64, 32, {1, 0, 1, 16, 1, 0});
    Mul(tmp[64], broad, key[64], 64, 32, {1, 0, 1, 16, 1, 0});
    PipeBarrier<PIPE_V>();
    Add(state, state, tmp, N);
    PipeBarrier<PIPE_V>();
    DotRows(dot, state, query, tmp, sums);
    Muls(dot, dot, scale, 32);
    PipeBarrier<PIPE_V>();
    Cast(raw, dot, RoundMode::CAST_RINT, 32);
    PipeBarrier<PIPE_ALL>();
    DataCopy(og[t * 1024 + row], raw, 32);
    PipeBarrier<PIPE_ALL>();
  }
  Cast(raw, state, RoundMode::CAST_RINT, N);
  PipeBarrier<PIPE_ALL>();
  DataCopy(fg[st], raw, N);
}
