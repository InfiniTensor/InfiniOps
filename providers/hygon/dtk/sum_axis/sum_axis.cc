#include <infini/ops/contracts/sum.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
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
// Flatten [1, heads, repeats, tokens, width] into planes. Each thread
// owns one output. Keep reduce_nd's initial +0 and FP32 addition order.
template <unsigned Repeats>
__global__ void sum_repeated_heads(const __nv_bfloat16 *input, __nv_bfloat16 *out,
                                   unsigned plane) {
  const unsigned column = blockIdx.x * blockDim.x + threadIdx.x;
  if (column >= plane) return;
  const unsigned base = blockIdx.y * Repeats * plane + column;
  float value = 0;
#pragma unroll
  for (unsigned j = 0; j < Repeats; ++j)
    value += read_value(input[base + j * plane]);
  out[blockIdx.y * plane + column] = cast_value<__nv_bfloat16>(value);
}

// Called only for qualified keepdim reductions with contiguous output.
bool try_repeated_heads(const Context &c, const Contract::Args &a, const Contract::Attrs &attrs) {
  const auto &x = a.input;
  if (x.dtype() != DataType::kBFloat16 || x.ndim() != 5 || x.size(0) != 1 ||
      (attrs.dim->front() != 2 && attrs.dim->front() != -3) || !x.IsContiguous())
    return false;
  const auto heads = x.size(1), repeats = x.size(2), width = x.size(4);
  if (!((heads == 4 && repeats == 2 && width == 256) ||
        (heads == 4 && repeats == 4 && width == 128) ||
        (heads == 2 && repeats == 4 && width == 256)))
    return false;
  // nd_qualified bounds the entire input by INT_MAX.
  const auto plane = static_cast<unsigned>(x.size(3) * width);
  if (plane < 32768 || plane > 131072) return false;

  constexpr unsigned threads = 256;
  const dim3 grid((plane + threads - 1) / threads, static_cast<unsigned>(heads));
  auto *input = static_cast<const __nv_bfloat16 *>(x.data());
  auto *output = static_cast<__nv_bfloat16 *>(const_cast<void *>(a.out.data()));
  auto stream = static_cast<cudaStream_t>(c.stream);
  if (repeats == 2)
    sum_repeated_heads<2><<<grid, threads, 0, stream>>>(input, output, plane);
  else
    sum_repeated_heads<4><<<grid, threads, 0, stream>>>(input, output, plane);
  return true;
}

// Stage contiguous FP32 rows cooperatively. Each result still has exactly
// one accumulator; parallelism is in the loads, never the reduction tree.
template <unsigned Rows, unsigned Tile>
__global__ void sum_ordered_rows(const float *input, float *out, unsigned count, unsigned width) {
  static_assert(Tile % 64 == 0 && Rows <= 64);
  __shared__ float tile[Rows][Tile + 1];
  const unsigned first = blockIdx.x * Rows;
  const unsigned lane = threadIdx.x;
  float value = 0;
  for (unsigned j = 0; j < width; j += Tile) {
#pragma unroll
    for (unsigned i = 0; i < Rows * Tile; i += 64) {
      const unsigned r = (i + lane) / Tile, col = (i + lane) % Tile;
      if (first + r < count)
        tile[r][col] = input[(first + r) * width + j + col];
    }
    __syncthreads();
    if (lane < Rows && first + lane < count) {
#pragma unroll 32
      for (unsigned k = 0; k < Tile; ++k)
        value += tile[lane][k];
    }
    __syncthreads();
  }
  if (lane < Rows && first + lane < count) out[first + lane] = value;
}

// The contiguous geometry has already been validated. Each launch uses
// complete tiles, bounded 32-bit offsets and at most 8192 blocks.
bool try_ordered_rows(const Context &c, const Contract::Args &a, std::size_t count,
                      std::size_t width, std::size_t inner) {
  if (inner != 1 || a.input.dtype() != DataType::kFloat32) return false;
  auto *input = static_cast<const float *>(a.input.data());
  auto *output = static_cast<float *>(const_cast<void *>(a.out.data()));
  auto stream = static_cast<cudaStream_t>(c.stream);
  if (width == 2560 && count >= 256 && count <= 512)
    sum_ordered_rows<1, 256><<<count, 64, 0, stream>>>(input, output, count, width);
  else if (width == 256 && count >= 1024 && count <= 4096)
    sum_ordered_rows<2, 256><<<(count + 1) / 2, 64, 0, stream>>>(input, output, count, width);
  else if (width == 4096 && count >= 32768 && count <= 65536)
    sum_ordered_rows<8, 128><<<(count + 7) / 8, 64, 0, stream>>>(input, output, count, width);
  else
    return false;
  return true;
}

class Plan final:public sdk::Implementation<Contract> {
 public:
  void execute(const Context &c,const Contract::Args &a,const Contract::Attrs &attrs) override {
    if(nd_qualified(a,attrs)){
      if (try_repeated_heads(c, a, attrs)) {
        const auto status = cudaGetLastError();
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        return;
      }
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
    if (try_ordered_rows(c, a, count, reduction, inner)) {
      const auto status = cudaPeekAtLastError();
      if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
      return;
    }
    const auto blocks=static_cast<unsigned>(std::min<std::size_t>(65535,1+(count-1)/256));
    if(a.input.dtype()==DataType::kFloat32)
      sum_axis<float><<<blocks,256,0,static_cast<cudaStream_t>(c.stream)>>>(
       static_cast<const float *>(a.input.data()),static_cast<float *>(const_cast<void *>(a.out.data())),count,reduction,inner);
    else sum_axis<__nv_bfloat16><<<blocks,256,0,static_cast<cudaStream_t>(c.stream)>>>(
       static_cast<const __nv_bfloat16 *>(a.input.data()),static_cast<__nv_bfloat16 *>(const_cast<void *>(a.out.data())),count,reduction,inner);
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
}
}
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_sum_axis)
