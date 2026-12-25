#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr unsigned group_rows = 16, span = 128 * group_rows;
__aicore__ inline void row_sum(LocalTensor<float> r, LocalTensor<float> data) {
  BinaryRepeatParams stride(1,1,1,8,16,16);
  Add(r[256],data,data[64],64,group_rows,stride);
  PipeBarrier<PIPE_V>();
  WholeReduceSum(r,r[256],64,group_rows,1,1,8);
  PipeBarrier<PIPE_V>();
}
__aicore__ inline void scale_rows(LocalTensor<float> x, LocalTensor<float> s) {
  Brcb(s[128],s,2,{1,8});
  PipeBarrier<PIPE_V>();
  BinaryRepeatParams g(1,1,0,16,16,1);
  Mul(x,x,s[128],64,group_rows,g);
  Mul(x[64],x[64],s[128],64,group_rows,g);
  PipeBarrier<PIPE_V>();
}
__aicore__ inline void round_gate(LocalTensor<float> x, LocalTensor<bfloat16_t> scratch) {
  Cast(scratch,x,RoundMode::CAST_RINT,span);
  PipeBarrier<PIPE_V>();
  Cast(x,scratch,RoundMode::CAST_NONE,span);
  PipeBarrier<PIPE_V>();
}
}
extern "C" __global__ __aicore__ void infiniops_npu_norm_gate(
    GM_ADDR x, GM_ADDR w, GM_ADDR z, GM_ADDR r, GM_ADDR y, GM_ADDR dy, GM_ADDR dz,
    GM_ADDR partial, unsigned rows, float eps, unsigned flags) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GlobalTensor<bfloat16_t> X,W,Z,Y,G,D;
  GlobalTensor<float> R,P;
  X.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x));
  W.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(w));
  Z.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(z));
  Y.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(y));
  R.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(r));
  if (flags) {
    G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dy));
    D.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dz));
    if (flags==2) P.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(partial));
  }
  TPipe pipe;
  TQue<QuePosition::VECIN,1> iq;
  TQue<QuePosition::VECOUT,1> oq;
  TBuf<QuePosition::VECCALC> work;
  pipe.InitBuffer(iq,1,(3*span+32)*2);
  pipe.InitBuffer(oq,1,(2*span+32)*2);
  pipe.InitBuffer(work,(10*span+256)*4);
  auto u=work.Get<float>();
  auto h=u[span], temp=u[2*span], g=u[3*span], t=u[4*span];
  auto sig=u[5*span], zz=u[6*span], stat=u[7*span], v=u[8*span], gamma=u[9*span];
  auto weight=iq.AllocTensor<bfloat16_t>();
  DataCopy(weight,W,128);
  iq.EnQue(weight);
  weight=iq.DeQue<bfloat16_t>();
  Cast(gamma,weight,RoundMode::CAST_NONE,128);
  iq.FreeTensor(weight);
  BinaryRepeatParams broad(1,1,1,16,16,0);
  for (unsigned i=GetBlockIdx();i<rows/group_rows;i+=GetBlockNum()) {
    auto in=iq.AllocTensor<bfloat16_t>();
    DataCopy(in,X[i*span],span);
    DataCopy(in[span],Z[i*span],span);
    if (flags) {
      DataCopy(in[2*span],G[i*span],span);
      DataCopy(in[3*span].ReinterpretCast<float>(),R[i*group_rows],group_rows);
    }
    iq.EnQue(in);
    in=iq.DeQue<bfloat16_t>();
    auto out=oq.AllocTensor<bfloat16_t>();
    Cast(u,in,RoundMode::CAST_NONE,span);
    Cast(zz,in[span],RoundMode::CAST_NONE,span);
    if (flags) {
      Cast(g,in[2*span],RoundMode::CAST_NONE,span);
      Adds(stat,in[3*span].ReinterpretCast<float>(),0.f,group_rows);
    }
    iq.FreeTensor(in);
    PipeBarrier<PIPE_V>();
    Muls(sig,zz,-1.f,span);
    Duplicate(t,1.f,span);
    if (!flags) Mul(temp,u,u,span);
    PipeBarrier<PIPE_V>();
    Exp(sig,sig,span);
    if (!flags) {
      row_sum(stat,temp);
      Muls(stat,stat,1.f/128,group_rows);
      PipeBarrier<PIPE_V>();
      Adds(stat,stat,eps,group_rows);
      PipeBarrier<PIPE_V>();
      Sqrt(stat,stat,group_rows);
      PipeBarrier<PIPE_V>();
      Div(stat,t,stat,group_rows);
      PipeBarrier<PIPE_V>();
      Adds(out[2*span].ReinterpretCast<float>(),stat,0.f,group_rows);
    }
    Adds(sig,sig,1.f,span);
    scale_rows(u,stat);
    Div(sig,t,sig,span);
    Adds(h,u,0.f,span);
    PipeBarrier<PIPE_V>();
    round_gate(h,out);
    Mul(v,zz,sig,span);
    Mul(temp,h,gamma,64,group_rows,broad);
    Mul(temp[64],h[64],gamma[64],64,group_rows,broad);
    PipeBarrier<PIPE_V>();
    round_gate(temp,out);
    if (!flags) {
      Mul(h,temp,v,span);
    } else {
      Sub(t,t,sig,span);
      Mul(temp,temp,g,span);
      Mul(v,v,g,span);
      PipeBarrier<PIPE_V>();
      Mul(t,t,zz,span);
      round_gate(v,out);
      Adds(t,t,1.f,span);
      if (flags==2) {
        Mul(h,h,v,span);
        PipeBarrier<PIPE_V>();
        for (unsigned n=span/2;n>=128;n/=2) {
          Add(h,h,h[n],n);
          PipeBarrier<PIPE_V>();
        }
        Adds(out.ReinterpretCast<float>(),h,0.f,128);
      }
      PipeBarrier<PIPE_V>();
      Mul(temp,temp,sig,span);
      Mul(h,v,gamma,64,group_rows,broad);
      Mul(h[64],v[64],gamma[64],64,group_rows,broad);
      PipeBarrier<PIPE_V>();
      Mul(temp,temp,t,span);
      round_gate(h,out[span]);
      Cast(out[span],temp,RoundMode::CAST_RINT,span);
      Mul(temp,u,h,span);
      PipeBarrier<PIPE_V>();
      row_sum(t,temp);
      Muls(t,t,-1.f/128,group_rows);
      PipeBarrier<PIPE_V>();
      scale_rows(u,t);
      Add(h,h,u,span);
      PipeBarrier<PIPE_V>();
      scale_rows(h,stat);
      if (flags==2) {
        oq.EnQue(out);
        out=oq.DeQue<bfloat16_t>();
        DataCopy(P[i*128],out.ReinterpretCast<float>(),128);
        DataCopy(D[i*span],out[span],span);
        oq.FreeTensor(out);
        out=oq.AllocTensor<bfloat16_t>();
      }
    }
    PipeBarrier<PIPE_V>();
    Cast(out,h,RoundMode::CAST_RINT,span);
    oq.EnQue(out);
    out=oq.DeQue<bfloat16_t>();
    DataCopy(Y[i*span],out,span);
    if (!flags) DataCopy(R[i*group_rows],out[2*span].ReinterpretCast<float>(),group_rows);
    if (flags==1) DataCopy(D[i*span],out[span],span);
    oq.FreeTensor(out);
  }
}
extern "C" void launch_npu_norm_gate(void *stream,unsigned char *x,unsigned char *w,
    unsigned char *z,unsigned char *r,unsigned char *y,unsigned char *dy,unsigned char *dz,
    unsigned char *partial,unsigned rows,float eps,unsigned flags) {
  infiniops_npu_norm_gate<<<24,nullptr,stream>>>(x,w,z,r,y,dy,dz,partial,rows,eps,flags);
}
