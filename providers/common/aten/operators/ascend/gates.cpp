#include "kernel_operator.h"
using namespace AscendC;

namespace {


template<bool Backward, bool Sigmoid>
__aicore__ inline void gate_kernel(GM_ADDR gate, GM_ADDR up, GM_ADDR dout, GM_ADDR y,
                                  GM_ADDR dup, uint32_t rows, uint32_t width,
                                  uint32_t gate_pitch, uint32_t up_pitch) {
  // Fill the vector buffers for wide dense rows. Keep head-interleaved
  // slices on the original pitched path.
  constexpr uint32_t tile = 4096;
  if (gate_pitch == width && up_pitch == width) {
    width *= rows;
    rows = 1;
  }
  GlobalTensor<bfloat16_t> g, u, d, z, dz;
  g.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(gate));
  u.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(up));
  z.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(y));
  if constexpr (Backward) {
    d.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dout));
    dz.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dup));
  }
  TPipe pipe;
  TQue<QuePosition::VECIN, 2> in;
  TQue<QuePosition::VECOUT, 2> out;
  TBuf<QuePosition::VECCALC> work;
  pipe.InitBuffer(in, 2, tile * sizeof(bfloat16_t) * (Backward ? 3 : 2));
  pipe.InitBuffer(out, 2, tile * sizeof(bfloat16_t) * (Backward ? 2 : 1));
  pipe.InitBuffer(work, tile * sizeof(float) * 6);
  auto x = work.Get<float>();
  auto m = x[tile], a = x[2*tile], s = x[3*tile], h = x[4*tile], b = x[5*tile];
  const uint32_t pack = width <= tile ? tile / width : 1;
  const uint32_t blocks = (width + tile - 1) / tile;
  for (uint32_t i = GetBlockIdx(); i < ((rows + pack - 1) / pack) * blocks; i += GetBlockNum()) {
    const uint32_t row = (i / blocks) * pack, col = (i % blocks) * tile;
    const uint32_t offset = row * width + col;
    const uint32_t count = row + pack > rows ? rows - row : pack;
    const uint32_t n = count > 1 ? width * count : (width - col < tile ? width - col : tile);
    auto data = in.AllocTensor<bfloat16_t>();
    if (count > 1) {
      DataCopyParams gp(count, width / 16, (gate_pitch - width) / 16, 0);
      DataCopyParams up(count, width / 16, (up_pitch - width) / 16, 0);
      DataCopy(data, g[row * gate_pitch], gp);
      DataCopy(data[tile], u[row * up_pitch], up);
    } else {
      DataCopy(data, g[row * gate_pitch + col], n);
      DataCopy(data[tile], u[row * up_pitch + col], n);
    }
    if constexpr (Backward) DataCopy(data[2*tile], d[offset], n);
    in.EnQue(data);
    data = in.DeQue<bfloat16_t>();
    auto r = out.AllocTensor<bfloat16_t>();
    Cast(x, data, RoundMode::CAST_NONE, n);
    Cast(m, data[tile], RoundMode::CAST_NONE, n);
    if constexpr (Backward) Cast(h, data[2*tile], RoundMode::CAST_NONE, n);
    Duplicate(b, 1.f, n);
    PipeBarrier<PIPE_V>();
    Muls(a, x, -1.f, n);
    PipeBarrier<PIPE_V>();
    Exp(a, a, n);
    PipeBarrier<PIPE_V>();
    Adds(a, a, 1.f, n);
    PipeBarrier<PIPE_V>();
    Div(s, b, a, n);
    PipeBarrier<PIPE_V>();
    if constexpr (Sigmoid) Cast(r, s, RoundMode::CAST_RINT, n);
    else {
      Mul(a, x, s, n);
      PipeBarrier<PIPE_V>();
      Cast(r, a, RoundMode::CAST_RINT, n);
    }
    PipeBarrier<PIPE_V>();
    Cast(a, r, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    if constexpr (Backward) {
      Mul(m, m, h, n);
      Mul(h, h, a, n);
      PipeBarrier<PIPE_V>();
      Cast(r, m, RoundMode::CAST_RINT, n);
      Cast(r[tile], h, RoundMode::CAST_RINT, n);
      PipeBarrier<PIPE_V>();
      Cast(m, r, RoundMode::CAST_NONE, n);
      if constexpr (Sigmoid) {
        Sub(b, b, a, n);
        PipeBarrier<PIPE_V>();
        Mul(h, b, a, n);
      } else {
        Sub(b, b, s, n);
        PipeBarrier<PIPE_V>();
        Mul(b, b, x, n);
        PipeBarrier<PIPE_V>();
        Adds(b, b, 1.f, n);
        PipeBarrier<PIPE_V>();
        Mul(h, b, s, n);
      }
      PipeBarrier<PIPE_V>();
      Mul(h, h, m, n);
    } else {
      Mul(h, a, m, n);
    }
    PipeBarrier<PIPE_V>();
    Cast(r, h, RoundMode::CAST_RINT, n);
    out.EnQue(r);
    in.FreeTensor(data);
    r = out.DeQue<bfloat16_t>();
    DataCopy(z[offset], r, n);
    if constexpr (Backward) DataCopy(dz[offset], r[tile], n);
    out.FreeTensor(r);
  }
}
} // namespace

extern "C" __global__ __aicore__ void infiniops_npu_gate(
    GM_ADDR gate, GM_ADDR up, GM_ADDR dout, GM_ADDR y, GM_ADDR dup, uint32_t rows,
    uint32_t width, uint32_t gp, uint32_t upitch, uint32_t kind) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if (kind == 0) gate_kernel<false,false>(gate, up, dout, y, dup, rows, width, gp, upitch);
  if (kind == 1) gate_kernel<true,false>(gate, up, dout, y, dup, rows, width, gp, upitch);
  if (kind == 2) gate_kernel<false,true>(gate, up, dout, y, dup, rows, width, gp, upitch);
  if (kind == 3) gate_kernel<true,true>(gate, up, dout, y, dup, rows, width, gp, upitch);
}

extern "C" void launch_npu_gate(void *stream, void *g, void *u, void *d, void *y, void *du,
                               unsigned rows, unsigned width, unsigned gp, unsigned upitch, unsigned kind) {
  infiniops_npu_gate<<<48, nullptr, stream>>>(static_cast<unsigned char *>(g),
    static_cast<unsigned char *>(u), static_cast<unsigned char *>(d), static_cast<unsigned char *>(y),
    static_cast<unsigned char *>(du), rows, width, gp, upitch, kind);
}
