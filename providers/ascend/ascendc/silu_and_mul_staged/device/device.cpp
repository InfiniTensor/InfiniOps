#include "kernel_operator.h"

template<class T, int TileSize>
__aicore__ inline void staged(GM_ADDR input, GM_ADDR output, int64_t rows, int64_t width) {
  using namespace AscendC;
  constexpr int tile_size = TileSize;
  TPipe pipe;
  TBuf<TPosition::VECCALC> gb, vb, ob, ab, bb, cb;
  pipe.InitBuffer(gb, tile_size*sizeof(T));pipe.InitBuffer(vb,tile_size*sizeof(T));pipe.InitBuffer(ob,tile_size*sizeof(T));
  pipe.InitBuffer(ab,tile_size*sizeof(float));pipe.InitBuffer(bb,tile_size*sizeof(float));pipe.InitBuffer(cb,tile_size*sizeof(float));
  auto gate=gb.Get<T>();auto value=vb.Get<T>();auto result=ob.Get<T>();
  auto a=ab.Get<float>();auto b=bb.Get<float>();auto c=cb.Get<float>();
  GlobalTensor<T> in,out;in.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input));out.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
  const int64_t tiles_per_row = (width + tile_size - 1) / tile_size;
  const int64_t total_tiles=rows*tiles_per_row;
  for(int64_t tile=GetBlockIdx();tile<total_tiles;tile+=GetBlockNum()){
    const int64_t row = tile / tiles_per_row;
    const int64_t col = (tile % tiles_per_row) * tile_size;
    const auto remaining = width - col;
    const auto n = static_cast<int>(remaining < tile_size ? remaining : tile_size);
    DataCopy(gate,in[row*2*width+col],n);DataCopy(value,in[row*2*width+width+col],n);PipeBarrier<PIPE_ALL>();
    if constexpr(sizeof(T)==4){DataCopy(a,gate.template ReinterpretCast<float>(),n);}else{Cast(a,gate,RoundMode::CAST_NONE,n);}PipeBarrier<PIPE_ALL>();
    Muls(c,a,-1.0f,n);PipeBarrier<PIPE_ALL>();Exp(b,c,n);PipeBarrier<PIPE_ALL>();Adds(c,b,1.0f,n);PipeBarrier<PIPE_ALL>();Div(b,a,c,n);PipeBarrier<PIPE_ALL>();
    if constexpr(sizeof(T)==4){DataCopy(a,b,n);DataCopy(c,value.template ReinterpretCast<float>(),n);}else{Cast(result,b,RoundMode::CAST_RINT,n);PipeBarrier<PIPE_ALL>();Cast(a,result,RoundMode::CAST_NONE,n);Cast(c,value,RoundMode::CAST_NONE,n);}PipeBarrier<PIPE_ALL>();
    Mul(b,a,c,n);PipeBarrier<PIPE_ALL>();
    if constexpr(sizeof(T)==4){DataCopy(result.template ReinterpretCast<float>(),b,n);}else{Cast(result,b,RoundMode::CAST_RINT,n);}PipeBarrier<PIPE_ALL>();
    DataCopy(out[row*width+col],result,n);PipeBarrier<PIPE_ALL>();
  }
}
extern "C" __global__ __aicore__ void infini_staged_bf16(GM_ADDR x,GM_ADDR y,int64_t rows,int64_t width){if (rows >= 32) staged<bfloat16_t, 2048>(x,y,rows,width);else staged<bfloat16_t, 256>(x,y,rows,width);}
extern "C" __global__ __aicore__ void infini_staged_f16(GM_ADDR x,GM_ADDR y,int64_t rows,int64_t width){staged<half, 256>(x,y,rows,width);}
extern "C" __global__ __aicore__ void infini_staged_f32(GM_ADDR x,GM_ADDR y,int64_t rows,int64_t width){staged<float, 256>(x,y,rows,width);}
