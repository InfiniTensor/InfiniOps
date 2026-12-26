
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
extern "C" int hipStreamGetDevice(void *, int *);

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
  int owner = -1;
  return cudaGetDevice(&current)==cudaSuccess && current==ctx.device.index() &&
         (!ctx.stream || (hipStreamGetDevice(ctx.stream, &owner) == 0 && owner == current));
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
// Use the same DTK conversions as the scalar path, including NaN handling.
__device__ float convert_lane(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __nv_bfloat16 convert_lane(float x) { return __float2bfloat16_rn(x); }

template<class In, class Out>
__global__ void cast_packed(const In *__restrict__ src, Out *__restrict__ dst, unsigned n) {
  const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned step = gridDim.x * blockDim.x;
  for (unsigned i = tid * 4; i < (n & ~3u); i += step * 4) {
    In x[4];
    Out y[4];
    __builtin_memcpy(x, __builtin_assume_aligned(src + i, sizeof(x)), sizeof(x));
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) y[j] = convert_lane(x[j]);
    __builtin_memcpy(__builtin_assume_aligned(dst + i, sizeof(y)), y, sizeof(y));
  }
  if (tid < n % 4) {
    const unsigned i = (n & ~3u) + tid;
    dst[i] = convert_lane(src[i]);
  }
}

template<class In, class Out>
bool launch_packed(const Contract::Args &a, unsigned n, cudaStream_t stream) {
  const auto *src = static_cast<const In *>(a.input.data());
  auto *dst = static_cast<Out *>(const_cast<void *>(a.out.data()));
  // A prepared plan can be rebound with different offsets on either side.
  if (reinterpret_cast<std::uintptr_t>(src) % (4 * sizeof(In)) ||
      reinterpret_cast<std::uintptr_t>(dst) % (4 * sizeof(Out))) return false;
  // Reuse each block for up to four packs per lane when narrowing a
  // medium shard. Wider stores and larger shards benefit from more blocks.
  const unsigned limit = sizeof(In) == 4 && n <= (1u << 26) ? 16384u : 65535u;
  unsigned blocks = std::min(limit, (n + 1023) / 1024);
#ifdef INFINIOPS_HYGON_CAST_SCORE_PACKED
  // Two full packs per lane with no partial wave on the exact score shape.
  if (n == (1u << 28)) blocks = 1u << 17;
#endif
  cast_packed<<<blocks, 256, 0, stream>>>(src, dst, n);
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  return true;
}

__global__ void bf16_to_float(const __nv_bfloat16 *src,float *dst,std::size_t first,std::size_t n) {
  auto i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n) dst[first+i]=__bfloat162float(src[first+i]);
}
__global__ void float_to_bf16(const float *src,__nv_bfloat16 *dst,std::size_t first,std::size_t n) {
  auto i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n) dst[first+i]=__float2bfloat16_rn(src[first+i]);
}
#ifdef INFINIOPS_HYGON_CAST_SCORE_ROWS
// One block per attention row. Keep the scalar DTK conversion, including
// its NaN handling, and issue one launch instead of 17 capped fragments.
__global__ void cast_score_rows(const float *src, __nv_bfloat16 *dst) {
  const unsigned row = blockIdx.y * gridDim.x + blockIdx.x;
#pragma unroll
  for (unsigned k = 0; k < 4096; k += 1024) {
    const unsigned i = row * 4096 + k + threadIdx.x * 4;
    float x[4];
    __nv_bfloat16 y[4];
    __builtin_memcpy(x, __builtin_assume_aligned(src + i, 16), sizeof(x));
#pragma unroll
    for (int j = 0; j < 4; ++j) y[j] = __float2bfloat16_rn(x[j]);
    __builtin_memcpy(__builtin_assume_aligned(dst + i, 8), y, sizeof(y));
  }
}

#endif

class Plan final : public sdk::Implementation<Contract> {
 public:
  explicit Plan(const Contract::Args &args)
      : n_(args.out.numel()), capture_(!cuda_style::mask_cast::supports(args.input.dtype(), args.out.dtype()) &&
                                      (args.out.dtype() != DataType::kFloat32 ||
                                       args.input.dtype() == DataType::kBFloat16)) {}
  // New integer-to-float conversions have eager qualification only.
  bool capture_safe() const override { return n_ > 0 && capture_; }
  void execute(const Context &ctx,const Contract::Args &a,const Contract::Attrs &) override {
    // Bound the grid-stride offsets before narrowing to unsigned. Keep the
    // largest attention scores and small tensors on their existing routes.
    if (n_ >= (1u << 20) && n_ < (1u << 28)) {
      const auto stream = static_cast<cudaStream_t>(ctx.stream);
      if (a.input.dtype() == DataType::kFloat32 && a.out.dtype() == DataType::kBFloat16 &&
          launch_packed<float, __nv_bfloat16>(a, unsigned(n_), stream)) return;
      if (a.input.dtype() == DataType::kBFloat16 && a.out.dtype() == DataType::kFloat32 &&
          launch_packed<__nv_bfloat16, float>(a, unsigned(n_), stream)) return;
    }
    if (cuda_style::mask_cast::supports(a.input.dtype(), a.out.dtype())) {
      cuda_style::mask_cast::launch(static_cast<cudaStream_t>(ctx.stream), a.input, a.out);
      const auto status = cudaPeekAtLastError();
      if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
      return;
    }
#if defined(INFINIOPS_HYGON_CAST_SCORE_ROWS) || defined(INFINIOPS_HYGON_CAST_SCORE_PACKED)
    // Check both live addresses on each binding. Other layouts, offsets
    // and dtype pairs continue through the original launch loop.
    if (n_ == (std::size_t(1) << 28) && a.input.dtype() == DataType::kFloat32 &&
        a.out.dtype() == DataType::kBFloat16 && a.input.ndim() == 4 &&
        a.input.size(0) == 1 && a.input.size(1) == 16 &&
        a.input.size(2) == 4096 && a.input.size(3) == 4096) {
#ifdef INFINIOPS_HYGON_CAST_SCORE_PACKED
      // 2^28 + 2^17 * 256 * 4 fits in unsigned, including the final
      // grid-stride increment. launch_packed rechecks both alignments.
      if (launch_packed<float, __nv_bfloat16>(a, unsigned(n_), static_cast<cudaStream_t>(ctx.stream))) return;
#else
      if (reinterpret_cast<std::uintptr_t>(a.input.data()) % 16 == 0 &&
          reinterpret_cast<std::uintptr_t>(a.out.data()) % 8 == 0) {
        cast_score_rows<<<dim3(4096, 16), 256, 0, static_cast<cudaStream_t>(ctx.stream)>>>(
            static_cast<const float *>(a.input.data()),
            static_cast<__nv_bfloat16 *>(const_cast<void *>(a.out.data())));
        const auto status = cudaGetLastError();
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        return;
      }
#endif
    }
#endif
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
