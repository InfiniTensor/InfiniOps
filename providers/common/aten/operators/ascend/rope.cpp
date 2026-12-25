#include "kernel_operator.h"

using namespace AscendC;

// Only the prefix rotates. Each token has a different trigonometric table
// but shares it across heads. Both product terms must round before the sum.
extern "C" __global__ __aicore__ void infiniops_npu_rotate(
    GM_ADDR src, GM_ADDR cos, GM_ADDR sin, GM_ADDR dst,
    unsigned tokens, unsigned heads, unsigned dim, unsigned width, unsigned reverse) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  constexpr unsigned cap = 4096;
  const unsigned n = heads*dim, halfw = width/2;
  GlobalTensor<bfloat16_t> x, c, s, y;
  x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(src));
  c.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(cos));
  s.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(sin));
  y.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dst));
  TPipe pipe;
  TQue<QuePosition::VECIN, 1> iq;
  TQue<QuePosition::VECOUT, 1> oq;
  TBuf<QuePosition::VECCALC> work;
  pipe.InitBuffer(iq, 1, (cap+512)*sizeof(bfloat16_t));
  pipe.InitBuffer(oq, 1, cap*sizeof(bfloat16_t));
  pipe.InitBuffer(work, (4*cap+512)*sizeof(float));
  auto a = work.Get<float>();
  auto p = a[cap], q = a[2*cap];
  auto scratch = a[3*cap].ReinterpretCast<bfloat16_t>();
  auto co = a[4*cap], si = a[4*cap+256];
  BinaryRepeatParams broad(1,1,1,dim/8,dim/8,0);
  BinaryRepeatParams dense(1,1,1,dim/8,dim/8,dim/8);
  for (unsigned i = GetBlockIdx(); i < tokens; i += GetBlockNum()) {
    auto in = iq.AllocTensor<bfloat16_t>();
    DataCopy(in, x[i*n], n);
    DataCopy(in[cap], c[i*width], width);
    DataCopy(in[cap+256], s[i*width], width);
    iq.EnQue(in);
    in = iq.DeQue<bfloat16_t>();
    auto out = oq.AllocTensor<bfloat16_t>();
    Cast(a, in, RoundMode::CAST_NONE, n);
    Cast(co, in[cap], RoundMode::CAST_NONE, width);
    Cast(si, in[cap+256], RoundMode::CAST_NONE, width);
    iq.FreeTensor(in);
    PipeBarrier<PIPE_V>();
    Adds(p, a, 0.f, n);
    Duplicate(q, 0.f, n);
    PipeBarrier<PIPE_V>();
    for (unsigned j=0; j<halfw; j+=64) {
      unsigned count = halfw-j < 64 ? halfw-j : 64;
      Mul(p[j], a[j], co[j], count, heads, broad);
      Mul(p[j+halfw], a[j+halfw], co[j+halfw], count, heads, broad);
      Mul(q[j], a[j+halfw], si[reverse ? j+halfw : j], count, heads, broad);
      Mul(q[j+halfw], a[j], si[reverse ? j : j+halfw], count, heads, broad);
    }
    PipeBarrier<PIPE_V>();
    Cast(out, p, RoundMode::CAST_RINT, n);
    Cast(scratch, q, RoundMode::CAST_RINT, n);
    PipeBarrier<PIPE_V>();
    Cast(p, out, RoundMode::CAST_NONE, n);
    Cast(q, scratch, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    for (unsigned j=0; j<halfw; j+=64) {
      unsigned count = halfw-j < 64 ? halfw-j : 64;
      unsigned add = reverse ? j : j+halfw, sub = reverse ? j+halfw : j;
      Add(p[add], p[add], q[add], count, heads, dense);
      Sub(p[sub], p[sub], q[sub], count, heads, dense);
    }
    PipeBarrier<PIPE_V>();
    Cast(out, p, RoundMode::CAST_RINT, n);
    oq.EnQue(out);
    out = oq.DeQue<bfloat16_t>();
    DataCopy(y[i*n], out, n);
    oq.FreeTensor(out);
  }
}

extern "C" void launch_npu_rotate(void *stream, unsigned char *x, unsigned char *cos,
    unsigned char *sin, unsigned char *out, unsigned tokens, unsigned heads,
    unsigned dim, unsigned width, unsigned reverse) {
  infiniops_npu_rotate<<<24, nullptr, stream>>>(x, cos, sin, out, tokens, heads, dim, width, reverse);
}
