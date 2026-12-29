#include "kernel_operator.h"
#include "history_capacity.h"

namespace {
using namespace AscendC;
constexpr int kTile=infini_gdr::kValueTile;
constexpr int kMaxKey=128;
constexpr int kMaxState=kMaxKey*kTile;
constexpr int kMaxPartial=2*kMaxKey+8;
constexpr int kLocalHistoryCapacity=infini_gdr::kLocalHistoryElements;

__aicore__ inline void barrier() { PipeBarrier<PIPE_ALL>(); }

struct Geometry {
  int batch,tokens,heads,key,value,window;
  __aicore__ inline int tiles() const { return value/kTile; }
  __aicore__ inline int state_size() const { return key*kTile; }
  __aicore__ inline int partial_size() const { return 2*key+8; }
  __aicore__ inline int windows() const { return 1+(tokens-1)/window; }
  __aicore__ inline uint64_t history_size() const {
    return uint64_t(windows()-1+window)*state_size();
  }
  __aicore__ inline uint64_t tile_workspace() const {
    return history_size()+uint64_t(tokens)*partial_size();
  }
  __aicore__ inline uint64_t row(int group,int token) const {
    return (uint64_t(group/heads)*tokens+token)*heads+group%heads;
  }
};

template<class T>
class Delta {
  TPipe pipe;
  TBuf<TPosition::VECCALC> state_buf,adj_buf,temp_buf,other_buf,key_buf,query_buf;
  TBuf<TPosition::VECCALC> input_buf,raw_buf,gate_buf,val_buf,res_buf,u_buf,du_buf,dr_buf,dy_buf;
  TBuf<TPosition::VECCALC> partial_buf,reduce_buf,scalar_buf,history_buf;
  LocalTensor<float> state,adj,product_scratch,other,key_broadcast,query_broadcast;
  LocalTensor<float> input,gate,value,residual,u,du,dr,dy,partial,reduce_work,scalar,history;
  LocalTensor<T> raw;
  // A one-head sequence has contiguous gate rows. Cache up to eight values in
  // VECCALC so forward/checkpoint replay uses one DMA per block. Multi-head
  // rows are interleaved in GM and retain the scalar-safe path.
  uint64_t gate_cache_next=~uint64_t(0);
  int gate_cache_pos=0, gate_cache_count=0;
  GlobalTensor<T> q,k,v,out,grad_out,dv;
  GlobalTensor<float> g,beta,scratch;
  Geometry shape;
  int size;
  float scale;

  __aicore__ inline void load(LocalTensor<float> dst,GlobalTensor<T>& src,uint64_t offset,int count) {
    DataCopyExtParams p{1,static_cast<uint32_t>(count*sizeof(T)),0,0,0};
    DataCopyPadExtParams<T> pad{false,0,0,0};
    DataCopyPad(raw,src[offset],p,pad);
    barrier();
    if constexpr(sizeof(T)==4) DataCopy(dst,raw.template ReinterpretCast<float>(),count);
    else Cast(dst,raw,RoundMode::CAST_NONE,count);
    barrier();
  }
  __aicore__ inline void store(GlobalTensor<T>& dst,uint64_t offset,LocalTensor<float> src,int count) {
    DataCopyExtParams p{1,static_cast<uint32_t>(count*sizeof(T)),0,0,0};
    if constexpr(sizeof(T)==4) {
      DataCopyPad(dst[offset],src.template ReinterpretCast<T>(),p);
    } else {
      Cast(raw,src,RoundMode::CAST_RINT,count);
      barrier();
      DataCopyPad(dst[offset],raw,p);
    }
    barrier();
  }
  __aicore__ inline void read_gates(uint64_t row,float& decay,float& strength) {
    DataCopyPadExtParams<float> pad{false,0,0,0};
    if(shape.heads==1 && gate_cache_next==~uint64_t(0)) {
      const int left=shape.tokens-static_cast<int>(row%uint64_t(shape.tokens));
      const int count=left<8?left:8;
      DataCopyExtParams block{1,static_cast<uint32_t>(count*sizeof(float)),0,0,0};
      DataCopyPad(gate,g[row],block,pad);
      DataCopyPad(gate[8],beta[row],block,pad);
      barrier();
      Exp(gate[16],gate,count);
      barrier();
      gate_cache_pos=0;
      gate_cache_count=count;
    } else if(shape.heads!=1 || row!=gate_cache_next || gate_cache_pos>=gate_cache_count) {
      DataCopyExtParams one{1,4,0,0,0};
      DataCopyPad(gate,g[row],one,pad);
      DataCopyPad(gate[8],beta[row],one,pad);
      barrier();
      Exp(gate[16],gate,1);
      barrier();
      gate_cache_pos=0;
      gate_cache_count=1;
    }
    const int pos=gate_cache_pos;
    decay=gate[16+pos].GetValue(0);
    strength=gate[8+pos].GetValue(0);
    ++gate_cache_pos;
    gate_cache_next=row+1;
    if(gate_cache_pos>=gate_cache_count) gate_cache_next=~uint64_t(0);
  }
  __aicore__ inline void load_vector(LocalTensor<float> dst,GlobalTensor<T>& src,uint64_t row) {
    load(input,src,row*shape.key,shape.key);
    Brcb(dst,input,static_cast<uint8_t>(shape.key/8),BrcbRepeatParams{1,8});
    barrier();
  }
  // Sum the key rows of a Dk x 8 matrix into the first value tile.
  __aicore__ inline void reduce_rows(LocalTensor<float> matrix) {
    for(int half=shape.key/2;half>0;half/=2) {
      Add(matrix,matrix,matrix[half*kTile],half*kTile);
      barrier();
    }
  }
  // Repeat the same eight value coefficients in every 32B vector block.
  __aicore__ inline void mul_columns(LocalTensor<float> dst,LocalTensor<float> matrix,LocalTensor<float> values) {
    Mul(dst,matrix,values,64,static_cast<uint8_t>(size/64),BinaryRepeatParams{1,1,0,8,8,0});
    barrier();
  }
  __aicore__ inline void predict_residual(uint64_t row,int col,float strength) {
    Mul(product_scratch,state,key_broadcast,size);
    barrier();
    reduce_rows(product_scratch);
    load(value,v,row*shape.value+col,kTile);
    Sub(residual,value,product_scratch,kTile);
    barrier();
    Muls(u,residual,strength,kTile);
    barrier();
  }
  __aicore__ inline void advance(uint64_t row,int col,float strength) {
    predict_residual(row,col,strength);
    mul_columns(product_scratch,key_broadcast,u);
    Add(state,state,product_scratch,size);
    barrier();
  }
  __aicore__ inline float sum_vector(LocalTensor<float> x,int count) {
    ReduceSum(scalar,x,reduce_work,count);
    barrier();
    return scalar.GetValue(0);
  }
  __aicore__ inline void backward_token(uint64_t row,int col,float decay,float strength,uint64_t partial_offset) {
    load_vector(key_broadcast,k,row);
    load_vector(query_broadcast,q,row);
    load(dy,grad_out,row*shape.value+col,kTile);
    Muls(dy,dy,scale,kTile);
    barrier();
    // A = adjoint of updated state including the observed output.
    mul_columns(product_scratch,query_broadcast,dy);
    Add(adj,adj,product_scratch,size);
    barrier();
    predict_residual(row,col,strength);
    Mul(product_scratch,adj,key_broadcast,size);
    barrier();
    reduce_rows(product_scratch);
    DataCopy(du,product_scratch,kTile); barrier();
    Muls(dr,du,strength,kTile); barrier();
    store(dv,row*shape.value+col,dr,kTile);
    Duplicate(partial,0.0f,shape.partial_size()); barrier();
    // dq tile: sum value columns of (R + k*u) * dy/sqrt(Dk).
    mul_columns(product_scratch,key_broadcast,u);
    Add(product_scratch,product_scratch,state,size);barrier();
    mul_columns(product_scratch,product_scratch,dy);
    BlockReduceSum(partial,product_scratch,shape.key/8,64,1,1,8);barrier();
    // dk tile: sum value columns of A*u - R*dr.
    mul_columns(product_scratch,adj,u);
    mul_columns(other,state,dr);
    Sub(product_scratch,product_scratch,other,size);barrier();
    BlockReduceSum(partial[shape.key],product_scratch,shape.key/8,64,1,1,8);barrier();
    // The reverse state update and both scalar gate derivatives.
    mul_columns(other,key_broadcast,dr);
    Sub(adj,adj,other,size);barrier();
    Mul(product_scratch,adj,state,size);barrier();
    const float dg=sum_vector(product_scratch,size);
    Mul(product_scratch,du,residual,kTile);barrier();
    const float dbeta=sum_vector(product_scratch,kTile);
    partial.SetValue(2*shape.key,dg);
    partial.SetValue(2*shape.key+1,dbeta);
    barrier();
    DataCopy(scratch[partial_offset],partial,shape.partial_size());
    barrier();
    Muls(adj,adj,decay,size);barrier();
  }
public:
  __aicore__ inline void Init(Geometry geometry,float multiplier,GM_ADDR Q,GM_ADDR K,GM_ADDR V,
                              GM_ADDR G,GM_ADDR Beta,GM_ADDR Out,GM_ADDR GradOut,GM_ADDR DV,GM_ADDR Workspace,bool allocate_history) {
    shape=geometry;size=shape.state_size();scale=multiplier;
    gate_cache_next=~uint64_t(0);gate_cache_pos=0;gate_cache_count=0;
    pipe.InitBuffer(state_buf,kMaxState*sizeof(float));pipe.InitBuffer(adj_buf,kMaxState*sizeof(float));
    pipe.InitBuffer(temp_buf,kMaxState*sizeof(float));pipe.InitBuffer(other_buf,kMaxState*sizeof(float));
    pipe.InitBuffer(key_buf,kMaxState*sizeof(float));pipe.InitBuffer(query_buf,kMaxState*sizeof(float));
    pipe.InitBuffer(input_buf,kMaxKey*sizeof(float));pipe.InitBuffer(raw_buf,kMaxKey*sizeof(T));
    pipe.InitBuffer(gate_buf,24*sizeof(float));pipe.InitBuffer(val_buf,32);pipe.InitBuffer(res_buf,32);
    pipe.InitBuffer(u_buf,32);pipe.InitBuffer(du_buf,32);pipe.InitBuffer(dr_buf,32);pipe.InitBuffer(dy_buf,32);
    pipe.InitBuffer(partial_buf,kMaxPartial*sizeof(float));pipe.InitBuffer(reduce_buf,kMaxState*sizeof(float));
    pipe.InitBuffer(scalar_buf,32);
    state=state_buf.Get<float>();adj=adj_buf.Get<float>();product_scratch=temp_buf.Get<float>();other=other_buf.Get<float>();
    key_broadcast=key_buf.Get<float>();query_broadcast=query_buf.Get<float>();input=input_buf.Get<float>();
    raw=raw_buf.Get<T>();gate=gate_buf.Get<float>();value=val_buf.Get<float>();residual=res_buf.Get<float>();
    u=u_buf.Get<float>();du=du_buf.Get<float>();dr=dr_buf.Get<float>();dy=dy_buf.Get<float>();
    partial=partial_buf.Get<float>();reduce_work=reduce_buf.Get<float>();scalar=scalar_buf.Get<float>();
    q.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(Q));k.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(K));
    v.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(V));g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(G));
    beta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(Beta));
    if(Out) out.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(Out));
    if(GradOut) grad_out.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(GradOut));
    if(DV) dv.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(DV));
    if(Workspace) {
      scratch.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(Workspace));
      if(allocate_history) {
        pipe.InitBuffer(history_buf,kLocalHistoryCapacity*sizeof(float));
        history=history_buf.Get<float>();
      }
    }
  }
  __aicore__ inline void forward_tile(int group,int tile) {
    const int col=tile*kTile;
    Duplicate(state,0.0f,size);barrier();
    for(int t=0;t<shape.tokens;++t) {
      const auto row=shape.row(group,t);
      float decay,strength;
      read_gates(row,decay,strength);
      load_vector(key_broadcast,k,row);
      Muls(state,state,decay,size);barrier();
      advance(row,col,strength);
      load_vector(query_broadcast,q,row);
      Mul(product_scratch,state,query_broadcast,size);barrier();
      reduce_rows(product_scratch);
      Muls(product_scratch,product_scratch,scale,kTile);barrier();
      store(out,row*shape.value+col,product_scratch,kTile);
    }
  }
  __aicore__ inline void reconstruct_token(int group,int token,int col) {
    const auto row=shape.row(group,token);
    float decay,strength;
    read_gates(row,decay,strength);
    load_vector(key_broadcast,k,row);
    Muls(state,state,decay,size);barrier();
    advance(row,col,strength);
  }
  __aicore__ inline void checkpoint_tile(int group,int tile) {
    const int col=tile*kTile;
    const uint64_t base=(uint64_t(group)*shape.tiles()+tile)*shape.tile_workspace();
    Duplicate(state,0.0f,size);barrier();
    for(int t=0;t<(shape.windows()-1)*shape.window;++t) {
      reconstruct_token(group,t,col);
      if((t+1)%shape.window==0) {
        DataCopy(scratch[base+uint64_t(t/shape.window)*size],state,size);barrier();
      }
    }
  }
  __aicore__ inline void run_checkpoint() {
    const int pairs=(shape.tiles()+1)/2;
    const uint64_t tasks=uint64_t(shape.batch)*shape.heads*pairs;
    for(uint64_t task=GetBlockIdx();task<tasks;task+=GetBlockNum()) {
      const int group=task/pairs;
      const int tile=2*(task%pairs);
      checkpoint_tile(group,tile);
      if(tile+1<shape.tiles())checkpoint_tile(group,tile+1);
    }
  }
  __aicore__ inline void backward_tile(int group,int tile) {
    const int col=tile*kTile;
    const uint64_t base=(uint64_t(group)*shape.tiles()+tile)*shape.tile_workspace();
    const uint64_t partial_base=base+shape.history_size();
    const int windows=shape.windows();
    const bool local_full=shape.history_size()<=uint64_t(kLocalHistoryCapacity);
    const int capacity=kLocalHistoryCapacity/size;
    const int replay_slots=shape.window<capacity?shape.window:capacity;
    const int replay_base=local_full?(windows-1)*size:0;
    if(local_full) {
      Duplicate(state,0.0f,size);barrier();
      for(int t=0;t<(windows-1)*shape.window;++t) {
        reconstruct_token(group,t,col);
        if((t+1)%shape.window==0) {
          DataCopy(history[(t/shape.window)*size],state,size);barrier();
        }
      }
    }
    Duplicate(adj,0.0f,size);barrier();
    for(int segment=windows-1;segment>=0;--segment) {
      const int start=segment*shape.window;
      const int count=(shape.tokens-start<shape.window)?shape.tokens-start:shape.window;
      // For larger histories, checkpoints were completed by the preceding
      // kernel on the same stream. They remain read-only throughout backward.
      // Replay always stays in UB. Each sub-window reconstructs in original
      // token order from its segment checkpoint.
      for(int chunk=((count-1)/replay_slots)*replay_slots;chunk>=0;chunk-=replay_slots) {
        const int chunk_count=(count-chunk<replay_slots)?count-chunk:replay_slots;
        if(segment) {
          if(local_full)DataCopy(state,history[(segment-1)*size],size);
          else DataCopy(state,scratch[base+uint64_t(segment-1)*size],size);
        } else Duplicate(state,0.0f,size);
        barrier();
        for(int j=0;j<chunk;++j)reconstruct_token(group,start+j,col);
        for(int j=0;j<chunk_count;++j) {
          const auto row=shape.row(group,start+chunk+j);
          float decay,strength;
          read_gates(row,decay,strength);
          load_vector(key_broadcast,k,row);
          Muls(state,state,decay,size);barrier();
          DataCopy(history[replay_base+j*size],state,size);barrier();
          advance(row,col,strength);
        }
        for(int j=chunk_count-1;j>=0;--j) {
          const int t=start+chunk+j;
          const auto row=shape.row(group,t);
          float decay,strength;
          read_gates(row,decay,strength);
          DataCopy(state,history[replay_base+j*size],size);barrier();
          backward_token(row,col,decay,strength,partial_base+uint64_t(t)*shape.partial_size());
        }
      }
    }
  }
  template<bool Backward>
  __aicore__ inline void run() {
    // Pair adjacent BF16 value tiles on one core: each pair covers 32B.
    const int pairs=(shape.tiles()+1)/2;
    const uint64_t tasks=uint64_t(shape.batch)*shape.heads*pairs;
    for(uint64_t task=GetBlockIdx();task<tasks;task+=GetBlockNum()) {
      const int group=task/pairs;
      const int tile=2*(task%pairs);
      if constexpr(Backward) {
        backward_tile(group,tile);if(tile+1<shape.tiles()) backward_tile(group,tile+1);
      } else {
        forward_tile(group,tile);if(tile+1<shape.tiles()) forward_tile(group,tile+1);
      }
    }
  }
};

template<class T>
__aicore__ inline void finish(GM_ADDR Workspace,GM_ADDR DQ,GM_ADDR DK,GM_ADDR DG,GM_ADDR DBeta,Geometry shape) {
  TPipe pipe;
  TBuf<TPosition::VECCALC> accum_buf,input_buf,raw_buf,gates_buf,beta_buf;
  pipe.InitBuffer(accum_buf,kMaxPartial*sizeof(float));pipe.InitBuffer(input_buf,kMaxPartial*sizeof(float));
  pipe.InitBuffer(raw_buf,kMaxKey*sizeof(T));pipe.InitBuffer(gates_buf,32);pipe.InitBuffer(beta_buf,32);
  auto accum=accum_buf.Get<float>();auto input=input_buf.Get<float>();auto raw=raw_buf.Get<T>();
  auto gates=gates_buf.Get<float>();auto strength=beta_buf.Get<float>();
  GlobalTensor<float> workspace,dg,dbeta;GlobalTensor<T> dq,dk;
  workspace.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(Workspace));
  dq.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(DQ));dk.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(DK));
  dg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(DG));dbeta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(DBeta));
  const uint64_t rows=uint64_t(shape.batch)*shape.tokens*shape.heads;
  const int partial_size=shape.partial_size();
  DataCopyExtParams grad_copy{1,static_cast<uint32_t>(shape.key*sizeof(T)),0,0,0};
  for(uint64_t task=GetBlockIdx();task<(rows+7)/8;task+=GetBlockNum()) {
    const uint64_t first=task*8;
    const int count=(rows-first<8)?rows-first:8;
    for(int r=0;r<count;++r) {
      const uint64_t row=first+r;
      const int batch=row/(uint64_t(shape.tokens)*shape.heads);
      const int token=(row/shape.heads)%shape.tokens;
      const int group=batch*shape.heads+row%shape.heads;
      Duplicate(accum,0.0f,partial_size);barrier();
      for(int tile=0;tile<shape.tiles();++tile) {
        const auto offset=(uint64_t(group)*shape.tiles()+tile)*shape.tile_workspace()
            +shape.history_size()+uint64_t(token)*partial_size;
        DataCopy(input,workspace[offset],partial_size);barrier();
        Add(accum,accum,input,partial_size);barrier();
      }
      if constexpr(sizeof(T)==4) {
        DataCopyPad(dq[row*shape.key],accum.template ReinterpretCast<T>(),grad_copy);
        DataCopyPad(dk[row*shape.key],accum[shape.key].template ReinterpretCast<T>(),grad_copy);barrier();
      } else {
        Cast(raw,accum,RoundMode::CAST_RINT,shape.key);barrier();
        DataCopyPad(dq[row*shape.key],raw,grad_copy);barrier();
        Cast(raw,accum[shape.key],RoundMode::CAST_RINT,shape.key);barrier();
        DataCopyPad(dk[row*shape.key],raw,grad_copy);barrier();
      }
      gates.SetValue(r,accum.GetValue(2*shape.key));
      strength.SetValue(r,accum.GetValue(2*shape.key+1));barrier();
    }
    DataCopyExtParams gate_copy{1,static_cast<uint32_t>(count*sizeof(float)),0,0,0};
    DataCopyPad(dg[first],gates,gate_copy);DataCopyPad(dbeta[first],strength,gate_copy);barrier();
  }
}
}

#ifdef GDR_AIV_ONLY
#define GDR_TASK_TYPE KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#else
#define GDR_TASK_TYPE
#endif

#define DEFINE_DELTA(Suffix,Type) \
extern "C" __global__ __aicore__ void infini_gdr_forward_##Suffix(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR out, \
 int B,int T,int H,int K,int V,float scale) { \
  GDR_TASK_TYPE \
  Delta<Type> kernel;kernel.Init({B,T,H,K,V,1},scale,q,k,v,g,beta,out,nullptr,nullptr,nullptr,false);kernel.run<false>(); \
} \
extern "C" __global__ __aicore__ void infini_gdr_checkpoint_##Suffix(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR workspace, \
 int B,int T,int H,int K,int V,int W,float scale) { \
  GDR_TASK_TYPE \
  Delta<Type> kernel;kernel.Init({B,T,H,K,V,W},scale,q,k,v,g,beta,nullptr,nullptr,nullptr,workspace,false);kernel.run_checkpoint(); \
} \
extern "C" __global__ __aicore__ void infini_gdr_backward_##Suffix(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR dy,GM_ADDR dv,GM_ADDR workspace, \
 int B,int T,int H,int K,int V,int W,float scale) { \
  GDR_TASK_TYPE \
  Delta<Type> kernel;kernel.Init({B,T,H,K,V,W},scale,q,k,v,g,beta,nullptr,dy,dv,workspace,true);kernel.run<true>(); \
} \
extern "C" __global__ __aicore__ void infini_gdr_finish_##Suffix(GM_ADDR workspace,GM_ADDR dq,GM_ADDR dk,GM_ADDR dg,GM_ADDR dbeta, \
 int B,int T,int H,int K,int V,int W) { \
  GDR_TASK_TYPE \
  finish<Type>(workspace,dq,dk,dg,dbeta,{B,T,H,K,V,W}); \
}

DEFINE_DELTA(bf16,bfloat16_t)
DEFINE_DELTA(f32,float)
