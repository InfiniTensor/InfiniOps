
#include <infini/ops/contracts/cast.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include "../../../common/cuda_style/mask_cast/convert.cuh"
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
namespace {
using namespace infini::ops;
using Contract = contracts::Cast;
constexpr auto device = Device::Type::kHygon;
std::size_t width(DataType t) { return t == DataType::kInt64 ? 8 : (t == DataType::kBFloat16 ? 2 : (t == DataType::kBool ? 1 : 4)); }
bool contiguous(const Tensor &t, std::size_t &bytes) {
  if (t.shape().size() != t.strides().size()) return false;
  for (std::size_t i=0; i<t.ndim(); ++i) {
    if (t.stride(i)<0) return false;
    if (!t.size(i)) { bytes=0; return true; }
  }
  const auto limit=static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max())/width(t.dtype());
  std::size_t n=1;
  for (std::size_t a=t.ndim(); a>0; --a) {
    auto size=t.size(a-1);
    if ((size>1 && t.stride(a-1)!=static_cast<std::ptrdiff_t>(n)) || size>limit/n) return false;
    n*=size;
  }
  bytes=n*width(t.dtype());
  auto p=reinterpret_cast<std::uintptr_t>(t.data());
  return !bytes || (p && p%width(t.dtype())==0 && p<=std::numeric_limits<std::uintptr_t>::max()-bytes);
}
bool supports(const Context &ctx,const Contract::Args &a) {
  if (ctx.device.type()!=device || a.input.device()!=ctx.device || a.out.device()!=ctx.device ||
      a.input.shape()!=a.out.shape()) return false;
  auto i=a.input.dtype(), o=a.out.dtype();
  if (!(cuda_style::mask_cast::supports(i, o) ||
        (i==DataType::kInt64 && o==DataType::kInt32) ||
        (i==DataType::kInt32 && o==DataType::kInt64) ||
        ((i==DataType::kInt32 || i==DataType::kInt64) && o==DataType::kFloat32) ||
        (i==DataType::kBool && o==DataType::kFloat32) ||
        (i==DataType::kBFloat16 && o==DataType::kFloat32) ||
        (i==DataType::kFloat32 && o==DataType::kBFloat16))) return false;
  std::size_t ib=0,ob=0;
  if (!contiguous(a.input,ib) || !contiguous(a.out,ob)) return false;
  auto ip=reinterpret_cast<std::uintptr_t>(a.input.data()),op=reinterpret_cast<std::uintptr_t>(a.out.data());
  if (ib && ob && ip<op+ob && op<ip+ib) return false;
  int current=-1;
  return cudaGetDevice(&current)==cudaSuccess && current==ctx.device.index();
}
__global__ void narrow(const std::int64_t *src,std::uint32_t *dst,std::size_t first,std::size_t n) {
  auto i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n) dst[first+i]=static_cast<std::uint32_t>(static_cast<std::uint64_t>(src[first+i]));
}
__global__ void widen(const std::int32_t *src,std::int64_t *dst,std::size_t first,std::size_t n) {
  auto i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n) dst[first+i]=static_cast<std::int64_t>(src[first+i]);
}
template<class Int>
__global__ void integer_to_float(const Int *src,float *dst,std::size_t first,std::size_t n) {
  auto i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n) dst[first+i]=static_cast<float>(src[first+i]);
}
__global__ void bf16_to_float(const __nv_bfloat16 *src,float *dst,std::size_t first,std::size_t n) {
  auto i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n) dst[first+i]=__bfloat162float(src[first+i]);
}
__global__ void float_to_bf16(const float *src,__nv_bfloat16 *dst,std::size_t first,std::size_t n) {
  auto i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n) dst[first+i]=__float2bfloat16_rn(src[first+i]);
}
class Plan final : public sdk::Implementation<Contract> {
 public:
  explicit Plan(const Contract::Args &args)
      : n_(args.out.numel()), capture_(!cuda_style::mask_cast::supports(args.input.dtype(), args.out.dtype()) &&
                                      (args.out.dtype() != DataType::kFloat32 ||
                                       args.input.dtype() == DataType::kBFloat16)) {}
  // New integer-to-float conversions have eager qualification only.
  bool capture_safe() const override { return n_ > 0 && capture_; }
  void execute(const Context &ctx,const Contract::Args &a,const Contract::Attrs &) override {
    if (cuda_style::mask_cast::supports(a.input.dtype(), a.out.dtype())) {
      cuda_style::mask_cast::launch(static_cast<cudaStream_t>(ctx.stream), a.input, a.out);
      const auto status = cudaPeekAtLastError();
      if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
      return;
    }
    constexpr std::size_t cap=65535u*256u;
    for(std::size_t first=0;first<n_;) {
      auto n=std::min(cap,n_-first); auto blocks=static_cast<unsigned>((n+255)/256);
      auto stream=static_cast<cudaStream_t>(ctx.stream);
      if(a.input.dtype()==DataType::kBool && a.out.dtype()==DataType::kFloat32)
        integer_to_float<<<blocks,256,0,stream>>>(static_cast<const bool*>(a.input.data()),static_cast<float*>(const_cast<void*>(a.out.data())),first,n);
      else if(a.input.dtype()==DataType::kInt64 && a.out.dtype()==DataType::kFloat32)
        integer_to_float<<<blocks,256,0,stream>>>(static_cast<const std::int64_t*>(a.input.data()),static_cast<float*>(const_cast<void*>(a.out.data())),first,n);
      else if(a.input.dtype()==DataType::kInt32 && a.out.dtype()==DataType::kFloat32)
        integer_to_float<<<blocks,256,0,stream>>>(static_cast<const std::int32_t*>(a.input.data()),static_cast<float*>(const_cast<void*>(a.out.data())),first,n);
      else if(a.input.dtype()==DataType::kInt64)
        narrow<<<blocks,256,0,stream>>>(static_cast<const std::int64_t*>(a.input.data()),static_cast<std::uint32_t*>(const_cast<void*>(a.out.data())),first,n);
      else if(a.input.dtype()==DataType::kInt32)
        widen<<<blocks,256,0,stream>>>(static_cast<const std::int32_t*>(a.input.data()),static_cast<std::int64_t*>(const_cast<void*>(a.out.data())),first,n);
      else if(a.input.dtype()==DataType::kBFloat16)
        bf16_to_float<<<blocks,256,0,stream>>>(static_cast<const __nv_bfloat16*>(a.input.data()),static_cast<float*>(const_cast<void*>(a.out.data())),first,n);
      else
        float_to_bf16<<<blocks,256,0,stream>>>(static_cast<const float*>(a.input.data()),static_cast<__nv_bfloat16*>(const_cast<void*>(a.out.data())),first,n);
      auto status=cudaGetLastError();
      if(status!=cudaSuccess) throw std::runtime_error(std::string("Hygon Cast launch failed: ")+cudaGetErrorString(status));
      first+=n;
    }
  }
 private: std::size_t n_;
  const bool capture_;
};
struct hygon_dtk_int_cast final {
  static void publish(sdk::Registry &r);
};

void hygon_dtk_int_cast::publish(sdk::Registry &r) {
  const auto id=std::string("pilot.hygon.int_cast.0:")+Contract::hash;
  r.add<Contract>({id,Contract::hash,
    [](const Context &c,const Contract::Args &a,const Contract::Attrs &) {
      return supports(c,a)?Support::Yes():Support::No("Hygon Cast supports contiguous nonoverlapping integer and bfloat16/float32 conversions on owning device"); },
    [](const Context &,const Contract::Args &a,const Contract::Attrs &) {return std::make_unique<Plan>(a);},
    device});
  r.set_default<Contract>(device,id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_int_cast)
