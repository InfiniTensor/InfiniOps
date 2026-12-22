#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void infini_silu_bf16(
    GM_ADDR input, GM_ADDR out, uint32_t tiles, uint32_t width, uint32_t tile) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  TPipe pipe;
  TQue<QuePosition::VECIN, 1> gates, values;
  TQue<QuePosition::VECOUT, 1> outputs;
  TBuf<QuePosition::VECCALC> scratch;
  pipe.InitBuffer(gates, 1, tile * sizeof(bfloat16_t));
  pipe.InitBuffer(values, 1, tile * sizeof(bfloat16_t));
  pipe.InitBuffer(outputs, 1, tile * sizeof(bfloat16_t));
  pipe.InitBuffer(scratch, tile * sizeof(float) * 3);
  GlobalTensor<bfloat16_t> x, y;
  x.SetGlobalBuffer((__gm__ bfloat16_t *)input);
  y.SetGlobalBuffer((__gm__ bfloat16_t *)out);
  auto gate = scratch.Get<float>();
  auto value = gate[tile];
  auto activated = gate[2 * tile];
  for (uint32_t i = GetBlockIdx(); i < tiles; i += GetBlockNum()) {
    const uint32_t dst = i * tile;
    const uint32_t src = dst + (dst / width) * width;
    auto g = gates.AllocTensor<bfloat16_t>();
    auto v = values.AllocTensor<bfloat16_t>();
    DataCopy(g, x[src], tile);
    DataCopy(v, x[src + width], tile);
    gates.EnQue(g);
    values.EnQue(v);
    auto a = gates.DeQue<bfloat16_t>();
    auto b = values.DeQue<bfloat16_t>();
    auto result = outputs.AllocTensor<bfloat16_t>();
    Cast(gate, a, RoundMode::CAST_NONE, tile);
    Cast(value, b, RoundMode::CAST_NONE, tile);
    PipeBarrier<PIPE_V>();
    Silu(activated, gate, tile);
    PipeBarrier<PIPE_V>();
    Mul(activated, activated, value, tile);
    PipeBarrier<PIPE_V>();
    Cast(result, activated, RoundMode::CAST_RINT, tile);
    PipeBarrier<PIPE_V>();
    gates.FreeTensor(a);
    values.FreeTensor(b);
    outputs.EnQue(result);
    auto packed = outputs.DeQue<bfloat16_t>();
    DataCopy(y[dst], packed, tile);
    outputs.FreeTensor(packed);
  }
}
