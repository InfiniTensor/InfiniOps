
#include <infini/ops/contracts/embedding_dense_backward.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
namespace {
using namespace infini::ops;using Contract=contracts::EmbeddingDenseBackward;
constexpr auto device=Device::Type::kHygon;constexpr std::size_t max_tokens=4096;
void check(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
template<class T> __device__ float as_float(T x){return static_cast<float>(x);}
template<> __device__ float as_float<__nv_bfloat16>(__nv_bfloat16 x){return __bfloat162float(x);}
template<class T> __device__ T as_output(float x){return static_cast<T>(x);}
template<> __device__ __nv_bfloat16 as_output<__nv_bfloat16>(float x){return __float2bfloat16_rn(x);}
template<class I> __global__ void validate_indices(const I* ids,std::size_t n,std::size_t vocab,int* bad){
 for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x){
  const auto id=static_cast<std::int64_t>(ids[i]);if(id<0||static_cast<std::uint64_t>(id)>=vocab)atomicExch(bad,1);
 }
}
template<class T,class I> __global__ void gather_rows(const T* grad,const I* ids,T* output,
                              std::size_t n,std::size_t width,std::int64_t padding){
 __shared__ int matches[max_tokens];__shared__ int count;__shared__ int execute_row;
 const auto pos=std::size_t(blockIdx.x);
 if(threadIdx.x==0){
  const auto id=static_cast<std::int64_t>(ids[pos]);execute_row=(id!=padding);count=0;
  for(std::size_t j=0;j<pos&&execute_row;++j)if(static_cast<std::int64_t>(ids[j])==id)execute_row=0;
  if(execute_row)for(std::size_t j=pos;j<n;++j)if(static_cast<std::int64_t>(ids[j])==id)matches[count++]=static_cast<int>(j);
 }
 __syncthreads();if(!execute_row)return;
 const auto id=static_cast<std::size_t>(ids[pos]);
 for(std::size_t col=threadIdx.x;col<width;col+=blockDim.x){
  float value=0.f;for(int j=0;j<count;++j)value+=as_float(grad[std::size_t(matches[j])*width+col]);
  output[id*width+col]=as_output<T>(value);
 }
}
// Each lane owns 32 consecutive positions. Scan the match counts to assign
// disjoint, ordered slices of rows[] without sorting or racing on the sum.
template<class T, class I>
__global__ void ordered_rows(const T *grad, const I *ids, T *output,
                             unsigned n, std::size_t width, std::int64_t padding) {
  constexpr unsigned lanes = max_tokens / 32;
  __shared__ unsigned ends[lanes];
  __shared__ unsigned short rows[max_tokens];
  const unsigned pos = blockIdx.x, lane = threadIdx.x;
  const I id = ids[pos];
  if (id == padding) return;

  // A repeated token is often already present near the start. Reject
  // duplicate owners before the more expensive scan, using coalesced loads.
  bool seen = false;
#pragma unroll
  for (unsigned j = lane; j < 4 * lanes; j += lanes)
    if (j < pos && ids[j] == id) seen = true;
  if (__syncthreads_or(seen)) return;

  unsigned mask = 0;
  const unsigned first = lane * 32;
#pragma unroll
  for (unsigned j = 0; j < 32; ++j)
    if (first + j < n && ids[first + j] == id) mask |= 1u << j;
  // A token can first appear past the prefix. Only that first position
  // may proceed to the scan, including when its bit is at a chunk edge.
  if (__syncthreads_or(mask && first + __ffs(mask) - 1 < pos)) return;
  unsigned end = __popc(mask);
  ends[lane] = end;
  __syncthreads();
#pragma unroll
  for (unsigned step = 1; step < lanes; step *= 2) {
    if (lane >= step) end += ends[lane - step];
    __syncthreads();
    ends[lane] = end;
    __syncthreads();
  }
  unsigned offset = end - __popc(mask);
  while (mask) {
    rows[offset++] = first + __ffs(mask) - 1;
    mask &= mask - 1;
  }
  __syncthreads();
  // Only the first occurrence owns this row. Each block in y handles
  // different columns, so even a single hot token can use multiple blocks.
  const unsigned count = ends[lanes - 1];
  for (std::size_t col = blockIdx.y * lanes + lane; col < width; col += gridDim.y * lanes) {
    float sum = 0.f;
    unsigned j = 0;
    // Issue independent reads together while retaining the FP32 left fold.
    for (; j + 16 <= count; j += 16) {
      float values[16];
#pragma unroll
      for (unsigned k = 0; k < 16; ++k)
        values[k] = as_float(grad[rows[j + k] * width + col]);
#pragma unroll
      for (unsigned k = 0; k < 16; ++k) sum += values[k];
    }
    if (j + 8 <= count) {
      float values[8];
#pragma unroll
      for (unsigned k = 0; k < 8; ++k)
        values[k] = as_float(grad[rows[j + k] * width + col]);
#pragma unroll
      for (unsigned k = 0; k < 8; ++k) sum += values[k];
      j += 8;
    }
    for (; j < count; ++j) sum += as_float(grad[rows[j] * width + col]);
    output[std::size_t(id) * width + col] = as_output<T>(sum);
  }
}

template<class T, class I>
void launch(cudaStream_t stream, const T *grad, const I *ids, T *output,
            std::size_t n, std::size_t width, std::int64_t padding) {
  if (n < 128) {
    gather_rows<<<unsigned(n), 256, 0, stream>>>(grad, ids, output, n, width, padding);
    return;
  }
  constexpr unsigned lanes = max_tokens / 32;
  const unsigned tiles = width >= 4 * lanes ? 4 : (width + lanes - 1) / lanes;
  ordered_rows<<<dim3(unsigned(n), tiles), lanes, 0, stream>>>(grad, ids, output, n, width, padding);
}

Support supports(const Context &c,const Contract::Args &a,const Contract::Attrs &v){
 int current=-1;auto t=a.grad_weight.dtype();
 if(c.device.type()!=device||!c.stream||cudaGetDevice(&current)!=cudaSuccess||current!=c.device.index()||
    v.scale_grad_by_freq||a.indices.numel()>max_tokens||
    (t!=DataType::kFloat32&&t!=DataType::kBFloat16)||
    a.grad_output.device()!=c.device||a.indices.device()!=c.device||a.grad_weight.device()!=c.device||
    !a.grad_output.IsContiguous()||!a.indices.IsContiguous()||!a.grad_weight.IsContiguous()||
    a.grad_weight.numel()>std::numeric_limits<std::ptrdiff_t>::max()/a.grad_weight.element_size())
  return Support::No("DTK embedding backward requires contiguous FP32/BF16, active stream, <=4096 tokens and no frequency scaling");
 return Support::Yes();
}
class Plan final:public sdk::Implementation<Contract>{
 public:std::size_t workspace_size_in_bytes()const override{return sizeof(int);}
 bool capture_safe()const override{return false;}
 void execute(const Context&c,const Contract::Args&a,const Contract::Attrs&v)override{
  auto stream=static_cast<cudaStream_t>(c.stream);auto bad=static_cast<int*>(c.workspace);
  const auto w=reinterpret_cast<std::uintptr_t>(c.workspace);
  if(!w||w%alignof(int)||c.workspace_size_in_bytes<sizeof(int)||
     w>std::numeric_limits<std::uintptr_t>::max()-sizeof(int))
    throw std::invalid_argument("embedding backward invalid workspace");
  for(const auto *t:{&a.grad_output,&a.indices,&a.grad_weight}){
   const auto p=reinterpret_cast<std::uintptr_t>(t->data());
   if(t->numel()>std::numeric_limits<std::size_t>::max()/t->element_size())
    throw std::invalid_argument("embedding backward tensor byte size overflow");
   const auto bytes=t->numel()*t->element_size();
   if(bytes&&(!p||p>std::numeric_limits<std::uintptr_t>::max()-bytes))
    throw std::invalid_argument("embedding backward invalid tensor span");
   if(bytes&&w<p+bytes&&p<w+sizeof(int))
    throw std::invalid_argument("embedding backward workspace overlaps tensor");
  }
  auto n=a.indices.numel();auto width=a.grad_weight.size(1),vocab=a.grad_weight.size(0);
  if(n){
   check(cudaMemsetAsync(bad,0,sizeof(int),stream));
   auto blocks=static_cast<unsigned>((n+255)/256);
   if(a.indices.dtype()==DataType::kInt64)validate_indices<<<blocks,256,0,stream>>>(static_cast<const std::int64_t*>(a.indices.data()),n,vocab,bad);
   else validate_indices<<<blocks,256,0,stream>>>(static_cast<const std::int32_t*>(a.indices.data()),n,vocab,bad);
   check(cudaGetLastError());check(cudaStreamSynchronize(stream));
   int host_bad=0;check(cudaMemcpy(&host_bad,bad,sizeof(int),cudaMemcpyDeviceToHost));
   if(host_bad)throw std::out_of_range("embedding backward index out of range");
  }
  check(cudaMemsetAsync(const_cast<void*>(a.grad_weight.data()),0,a.grad_weight.numel()*a.grad_weight.element_size(),stream));
  if(!n)return;
  if(a.grad_weight.dtype()==DataType::kFloat32){
   if(a.indices.dtype()==DataType::kInt64)launch(stream,static_cast<const float*>(a.grad_output.data()),static_cast<const std::int64_t*>(a.indices.data()),static_cast<float*>(const_cast<void*>(a.grad_weight.data())),n,width,v.padding_idx);
   else launch(stream,static_cast<const float*>(a.grad_output.data()),static_cast<const std::int32_t*>(a.indices.data()),static_cast<float*>(const_cast<void*>(a.grad_weight.data())),n,width,v.padding_idx);
  }else{
   if(a.indices.dtype()==DataType::kInt64)launch(stream,static_cast<const __nv_bfloat16*>(a.grad_output.data()),static_cast<const std::int64_t*>(a.indices.data()),static_cast<__nv_bfloat16*>(const_cast<void*>(a.grad_weight.data())),n,width,v.padding_idx);
   else launch(stream,static_cast<const __nv_bfloat16*>(a.grad_output.data()),static_cast<const std::int32_t*>(a.indices.data()),static_cast<__nv_bfloat16*>(const_cast<void*>(a.grad_weight.data())),n,width,v.padding_idx);
  }
  check(cudaGetLastError());
 }
};
struct hygon_dtk_embedding_dense_backward final {
  static void publish(sdk::Registry&r);
};

void hygon_dtk_embedding_dense_backward::publish(sdk::Registry&r) {auto id=std::string("hygon.dtk.embedding_dense_backward:")+Contract::hash;
 r.add<Contract>({id,Contract::hash,supports,[](const Context&,const Contract::Args&,const Contract::Attrs&){return std::make_unique<Plan>();},device});r.set_default<Contract>(device,id);}
}
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_embedding_dense_backward)
