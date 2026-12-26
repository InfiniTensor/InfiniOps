#include <infini/ops/contracts/sum.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "text_rows.cuh"
#include <climits>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

extern "C" int hipStreamGetDevice(void *, int *);

namespace {
using namespace infini::ops;
using Contract = contracts::Sum;
constexpr auto device = Device::Type::kHygon;
template<class T> __device__ float read_value(T x);
template<> __device__ float read_value<float>(float x){return x;}
template<> __device__ float read_value<__nv_bfloat16>(__nv_bfloat16 x){return __bfloat162float(x);}
template<class T> __device__ T cast_value(float x);
template<> __device__ float cast_value<float>(float x){return x;}
template<> __device__ __nv_bfloat16 cast_value<__nv_bfloat16>(float x){return __float2bfloat16_rn(x);}
// Sequential FP32 accumulation preserves the previous FP32 summation order.
template<class T> __global__ void sum_axis(const T* input,T* out,std::size_t count,
                                           std::size_t reduction,std::size_t inner){
 for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=std::size_t(gridDim.x)*blockDim.x){
  float value=0;const auto base=(i/inner)*reduction*inner+i%inner;
  for(std::size_t j=0;j<reduction;++j)value+=read_value(input[base+j*inner]);
  out[i]=cast_value<T>(value);
 }
}
// Load a slab in parallel, then let one lane per column consume it in
// row order. Splitting the additions into partial sums would change rounding.
constexpr unsigned tile_columns = 8;
constexpr unsigned tile_rows = 256;
constexpr unsigned column_threads = 256;

template <class T>
__global__ void sum_columns(const T *input, T *out, unsigned rows, unsigned columns) {
  __shared__ float tile[tile_rows][tile_columns];
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid % tile_columns;
  const unsigned col = blockIdx.x * tile_columns + lane;
  float value = 0;
  for (unsigned start = 0; start < rows; start += tile_rows) {
#pragma unroll
    for (unsigned i = tid / tile_columns; i < tile_rows; i += column_threads / tile_columns) {
      if (start + i < rows && col < columns)
        tile[i][lane] = read_value(input[(start + i) * columns + col]);
    }
    __syncthreads();
    if (tid < tile_columns && col < columns) {
      const unsigned valid = rows - start < tile_rows ? rows - start : tile_rows;
#pragma unroll 32
      for (unsigned i = 0; i < valid; ++i)
        value += tile[i][lane];
    }
    __syncthreads();
  }
  if (tid < tile_columns && col < columns)
    out[col] = cast_value<T>(value);
}

template <class T>
void launch_sum(const Contract::Args &a, std::size_t count, std::size_t reduction,
                std::size_t inner, cudaStream_t stream) {
  const auto *input = static_cast<const T *>(a.input.data());
  auto *out = static_cast<T *>(const_cast<void *>(a.out.data()));
  if (count == inner && inner >= 256 && inner <= 8192 && reduction >= 128 && reduction <= 4096) {
    const auto blocks = static_cast<unsigned>((inner + tile_columns - 1) / tile_columns);
    sum_columns<<<blocks, column_threads, 0, stream>>>(
        input, out, static_cast<unsigned>(reduction), static_cast<unsigned>(inner));
  } else {
    const auto blocks = static_cast<unsigned>(std::min<std::size_t>(65535, 1 + (count - 1) / 256));
    sum_axis<<<blocks, 256, 0, stream>>>(input, out, count, reduction, inner);
  }
}

// Same rank-4..8 logical-index mapping as the qualified MetaX provider.
struct NDInfo { long long sizes[8], strides[8], axis_size; int rank, axis; unsigned long long count; };
template<class T> __global__ void reduce_nd(const T* in,T* out,NDInfo m) {
 for(unsigned long long i=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;i<m.count;i+=(unsigned long long)gridDim.x*blockDim.x){
  auto t=i;long long offset=0;
  for(int k=m.rank-1;k>=0;--k){auto c=t%m.sizes[k];t/=m.sizes[k];offset+=c*m.strides[k];}
  float value=0;for(long long j=0;j<m.axis_size;++j)value+=read_value(in[offset+j*m.strides[m.axis]]);
  out[i]=cast_value<T>(value);
 }
}
bool nd_qualified(const Contract::Args&a,const Contract::Attrs&attrs) {
 const auto& x=a.input;const auto& y=a.out;
 bool nd=x.ndim()>=4&&x.ndim()<=8&&y.ndim()==x.ndim()&&attrs.keepdim&&attrs.dim&&attrs.dim->size()==1;
 std::int64_t axis=nd?attrs.dim->at(0):0;if(nd&&axis<0)axis+=static_cast<std::int64_t>(x.ndim());
 nd=nd&&axis>=0&&axis<static_cast<std::int64_t>(x.ndim());
 long long max_offset=0;
 for(std::size_t i=0;nd&&i<x.ndim();++i){
  auto size=x.size(i);auto stride=x.stride(i);
  nd=size>0&&size<=INT_MAX&&stride>0&&stride<=INT_MAX&&y.size(i)==(i==static_cast<std::size_t>(axis)?1:size)&&y.stride(i)>0&&y.stride(i)<=INT_MAX;
  if(nd){auto term=static_cast<long long>(size-1)*stride;if(term>LLONG_MAX-max_offset)return false;max_offset+=term;}
 }
 const auto unit=x.dtype()==DataType::kFloat32?sizeof(float):sizeof(__nv_bfloat16);
 if(max_offset>std::numeric_limits<std::ptrdiff_t>::max()/static_cast<std::ptrdiff_t>(unit))return false;
 return nd&&x.numel()&&x.numel()<=INT_MAX&&y.IsContiguous()&&x.dtype()==y.dtype()&&
  (x.dtype()==DataType::kFloat32||x.dtype()==DataType::kBFloat16)&&
  (!x.IsContiguous()||x.dtype()==DataType::kBFloat16);
}
bool geometry(const Contract::Args &a,const Contract::Attrs &attrs,
              std::size_t &reduction,std::size_t &inner) {
  const auto rank=a.input.ndim();
  if(!rank || rank>static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()) ||
     !attrs.dim || attrs.dim->size()!=1) return false;
  auto axis=attrs.dim->at(0);
  if(axis < -static_cast<std::int64_t>(rank) || axis>=static_cast<std::int64_t>(rank)) return false;
  if(axis<0)axis+=static_cast<std::int64_t>(rank);
  const auto limit=std::numeric_limits<std::size_t>::max();
  inner=1;
  for(std::size_t i=static_cast<std::size_t>(axis)+1;i<rank;++i){
    const auto extent=static_cast<std::size_t>(a.input.size(i));
    if(extent && inner>limit/extent)return false;
    inner*=extent;
  }
  reduction=static_cast<std::size_t>(a.input.size(static_cast<std::size_t>(axis)));
  if(reduction && inner>limit/reduction)return false;
  const auto slab=inner*reduction;
  const auto count=a.out.numel();
  if(count && !inner)return false;
  if(count && slab && (count-1)/inner>(limit-(inner-1))/slab)return false;
  return true;
}
Support supports(const Context &c,const Contract::Args &a,const Contract::Attrs &attrs) {
  int current=-1;
  if(!c.stream || c.device.type()!=device || cudaGetDevice(&current)!=cudaSuccess || current!=c.device.index())
    return Support::No("Hygon Sum requires its active device and a stream");
  int owner = -1;
  if (hipStreamGetDevice(c.stream, &owner) != 0 || owner != current)
    return Support::No("Hygon Sum requires a stream on the active device");
  if(a.input.device()!=c.device||a.out.device()!=c.device)
    return Support::No("Hygon Sum requires same-device tensors");
  if(nd_qualified(a,attrs))return Support::Yes();
  if(a.input.dtype()!=a.out.dtype())return Support::No("Hygon Sum dtype mismatch");
  for(const auto *t:{&a.input,&a.out})
    if((t->dtype()!=DataType::kFloat32&&t->dtype()!=DataType::kBFloat16) || !t->IsContiguous())
      return Support::No("Hygon Sum requires same-device contiguous FP32/BF16 or qualified strided FP32/BF16 tensors");
  std::size_t reduction=0,inner=0;
  if(!geometry(a,attrs,reduction,inner))
    return Support::No("Hygon Sum requires one valid axis and representable contiguous geometry");
  return Support::Yes();
}
#include "ordered_gqa.cuh"

class Plan final:public sdk::Implementation<Contract> {
 public:
  void execute(const Context &c,const Contract::Args &a,const Contract::Attrs &attrs) override {
    if(nd_qualified(a,attrs)){
      NDInfo m{};m.rank=static_cast<int>(a.input.ndim());m.axis=static_cast<int>(attrs.dim->at(0));if(m.axis<0)m.axis+=m.rank;
      m.axis_size=a.input.size(m.axis);m.count=a.out.numel();
      for(int i=0;i<m.rank;++i){m.sizes[i]=a.out.size(i);m.strides[i]=a.input.stride(i);}
      auto blocks=static_cast<unsigned>(std::min<unsigned long long>(65535,(m.count+255)/256));
      if(!blocks)return;
      auto stream=static_cast<cudaStream_t>(c.stream);
      if(a.input.dtype()==DataType::kFloat32)reduce_nd<float><<<blocks,256,0,stream>>>(static_cast<const float*>(a.input.data()),static_cast<float*>(const_cast<void*>(a.out.data())),m);
      else reduce_nd<__nv_bfloat16><<<blocks,256,0,stream>>>(static_cast<const __nv_bfloat16*>(a.input.data()),static_cast<__nv_bfloat16*>(const_cast<void*>(a.out.data())),m);
      auto status=cudaGetLastError();if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));return;
    }
    const auto count=a.out.numel();if(!count)return;
    std::size_t reduction=0,inner=0;
    if(!geometry(a,attrs,reduction,inner))throw std::invalid_argument("Hygon Sum invalid geometry");
    auto stream = static_cast<cudaStream_t>(c.stream);
    if (a.input.dtype() == DataType::kFloat32) {
      if (!hygon::launch_text_rows(a, count, reduction, inner, stream))
        launch_sum<float>(a, count, reduction, inner, stream);
    } else {
      launch_sum<__nv_bfloat16>(a, count, reduction, inner, stream);
    }
    const auto status=cudaPeekAtLastError();
    if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
  }
};
struct hygon_dtk_sum_axis final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_sum_axis::publish(sdk::Registry &registry) {
 const auto id=std::string("hygon.dtk.sum_axis:")+Contract::hash;
 registry.add<Contract>({id,Contract::hash,supports,
  [](const Context &,const Contract::Args &,const Contract::Attrs &){return std::make_unique<Plan>();},device});
 registry.set_default<Contract>(device,id);
 registry.add<Contract>({std::string("hygon.dtk.sum_gqa_ordered:") + Contract::hash,
  Contract::hash, supports_gqa,
  [](const Context &, const Contract::Args &, const Contract::Attrs &) {
    return std::make_unique<OrderedGqaPlan>();
  }, device});
}
}
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_sum_axis)
