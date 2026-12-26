
#include <infini/ops/contracts/softmax_backward.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

extern "C" int hipStreamGetDevice(void *, int *);

namespace {
using namespace infini::ops;
using Contract=contracts::SoftmaxBackward;
constexpr auto device=Device::Type::kHygon;
template<class T> __device__ float f32(T x) { return static_cast<float>(x); }
template<> __device__ float f32<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }
template<class T> __device__ T cv(float x) { return static_cast<T>(x); }
template<> __device__ __nv_bfloat16 cv<__nv_bfloat16>(float x) { return __float2bfloat16_rn(x); }
template<class T>
__global__ void row_kernel(const T* grad,const T* y,T* out,std::size_t width,std::size_t first,std::size_t rows){
 __shared__ float sums[256];
 auto row=first+blockIdx.x;
 if(row>=rows)return;
 auto base=row*width;
 float sum=0;
 for(std::size_t j=threadIdx.x;j<width;j+=blockDim.x)sum+=f32(grad[base+j])*f32(y[base+j]);
 sums[threadIdx.x]=sum;__syncthreads();
 for(unsigned step=128;step;step>>=1){if(threadIdx.x<step)sums[threadIdx.x]+=sums[threadIdx.x+step];__syncthreads();}
 for(std::size_t j=threadIdx.x;j<width;j+=blockDim.x)out[base+j]=cv<T>(f32(y[base+j])*(f32(grad[base+j])-sums[0]));
}
// Each original thread accumulated columns t, t + 256, ... in that order.
// Keep these independent partials even if one lane now owns several of them.
template <class T, unsigned Threads, unsigned Items>
__global__ void cached_rows(const T *grad, const T *y, T *__restrict__ out,
                            unsigned width, unsigned count) {
  constexpr unsigned groups = 256 / Threads;
  static_assert(Threads == 64 || Threads == 256);
  constexpr bool full = Items * Threads == 4096;
  const unsigned row = blockIdx.x + blockIdx.y * gridDim.x;
  if (row >= count) return;
  const unsigned lane = threadIdx.x;
  const auto base = std::size_t(row) * width + lane;
  // Only the final tile can be partial.
  const unsigned tail = lane + (Items - 1) * Threads;
  float dy[Items], prob[Items], partial[groups] = {};
#pragma unroll
  for (unsigned i = 0; i < Items; ++i) {
    if (full || i + 1 < Items || tail < width) {
      auto p = base + i * Threads;
      dy[i] = f32(grad[p]);
      prob[i] = f32(y[p]);
      partial[i % groups] += dy[i] * prob[i];
    }
  }

  // Reproduce row_kernel's 128, 64, ..., 1 tree. Never skip a zero
  // probability: it may be paired with a nonfinite gradient.
  float dot;
  if constexpr (Threads == 64) {
    dot = (partial[0] + partial[2]) + (partial[1] + partial[3]);
  } else {
    __shared__ float sums[256];
    sums[lane] = partial[0];
    __syncthreads();
    if (lane < 128) sums[lane] += sums[lane + 128];
    __syncthreads();
    const auto k = lane % 64;
    dot = sums[k] + sums[k + 64];
  }
#pragma unroll
  for (int step = 32; step; step >>= 1)
    dot += __shfl_down(dot, step, 64);
  dot = __shfl(dot, 0, 64);
#pragma unroll
  for (unsigned i = 0; i < Items; ++i)
    if (full || i + 1 < Items || tail < width)
      out[base + i * Threads] = cv<T>(prob[i] * (dy[i] - dot));
}

template <class T>
void launch_cached(cudaStream_t stream, const Contract::Args &a, unsigned width, unsigned rows) {
  // Balance even 65536 rows across both grid dimensions.
  const unsigned ny = 1 + (rows - 1) / 65535;
  const dim3 grid(1 + (rows - 1) / ny, ny);
  auto g = static_cast<const T *>(a.grad_output.data());
  auto y = static_cast<const T *>(a.output.data());
  auto out = static_cast<T *>(const_cast<void *>(a.grad_input.data()));
  // Dispatch by ceil(width / Threads), so all but the last tile are full.
  if (width == 4096)
    cached_rows<T, 256, 16><<<grid, 256, 0, stream>>>(g, y, out, width, rows);
  else if (width <= 320)
    cached_rows<T, 64, 5><<<grid, 64, 0, stream>>>(g, y, out, width, rows);
  else if (width <= 384)
    cached_rows<T, 64, 6><<<grid, 64, 0, stream>>>(g, y, out, width, rows);
  else if (width <= 448)
    cached_rows<T, 64, 7><<<grid, 64, 0, stream>>>(g, y, out, width, rows);
  else if (width <= 512)
    cached_rows<T, 64, 8><<<grid, 64, 0, stream>>>(g, y, out, width, rows);
  else if (width <= 576)
    cached_rows<T, 64, 9><<<grid, 64, 0, stream>>>(g, y, out, width, rows);
  else if (width <= 640)
    cached_rows<T, 64, 10><<<grid, 64, 0, stream>>>(g, y, out, width, rows);
  else if (width <= 704)
    cached_rows<T, 64, 11><<<grid, 64, 0, stream>>>(g, y, out, width, rows);
  else if (width <= 768)
    cached_rows<T, 64, 12><<<grid, 64, 0, stream>>>(g, y, out, width, rows);
  else if (width <= 1024)
    cached_rows<T, 256, 4><<<grid, 256, 0, stream>>>(g, y, out, width, rows);
  else
    cached_rows<T, 256, 5><<<grid, 256, 0, stream>>>(g, y, out, width, rows);
  const auto error = cudaGetLastError();
  if (error != cudaSuccess)
    throw std::runtime_error(std::string("DTK softmax backward launch: ") + cudaGetErrorString(error));
}

// Each original thread accumulated columns t, t + 256, ... in that order.
// Keep these independent partials even if one lane now owns several of them.
template <class T, unsigned Threads, unsigned Items, unsigned Full = Items - 1>
__global__ void tail_rows(const T *grad, const T *y, T *__restrict__ out,
                            unsigned width, unsigned count) {
  constexpr unsigned groups = 256 / Threads;
  static_assert(Threads == 64 || Threads == 256);
  static_assert(Full <= Items);
  const unsigned row = blockIdx.x + blockIdx.y * gridDim.x;
  if (row >= count) return;
  const unsigned lane = threadIdx.x;
  const auto base = std::size_t(row) * width + lane;
  // Full counts the guaranteed complete tiles. Guard each remaining tile
  // on both passes so that an absent element never enters the dot product.
  float dy[Items], prob[Items], partial[groups] = {};
#pragma unroll
  for (unsigned i = 0; i < Items; ++i) {
    if (i < Full || lane + i * Threads < width) {
      auto p = base + i * Threads;
      dy[i] = f32(grad[p]);
      prob[i] = f32(y[p]);
      partial[i % groups] += dy[i] * prob[i];
    }
  }

  // Reproduce row_kernel's 128, 64, ..., 1 tree. Never skip a zero
  // probability: it may be paired with a nonfinite gradient.
  float dot;
  if constexpr (Threads == 64) {
    dot = (partial[0] + partial[2]) + (partial[1] + partial[3]);
  } else {
    __shared__ float sums[256];
    sums[lane] = partial[0];
    __syncthreads();
    if (lane < 128) sums[lane] += sums[lane + 128];
    __syncthreads();
    const auto k = lane % 64;
    dot = sums[k] + sums[k + 64];
  }
#pragma unroll
  for (int step = 32; step; step >>= 1)
    dot += __shfl_down(dot, step, 64);
  dot = __shfl(dot, 0, 64);
#pragma unroll
  for (unsigned i = 0; i < Items; ++i)
    if (i < Full || lane + i * Threads < width)
      out[base + i * Threads] = cv<T>(prob[i] * (dy[i] - dot));
}

template <class T>
void launch_tail(cudaStream_t stream, const Contract::Args &a, unsigned width, unsigned rows) {
  // Balance even 65536 rows across both grid dimensions.
  const unsigned ny = 1 + (rows - 1) / 65535;
  const dim3 grid(1 + (rows - 1) / ny, ny);
  auto g = static_cast<const T *>(a.grad_output.data());
  auto y = static_cast<const T *>(a.output.data());
  auto out = static_cast<T *>(const_cast<void *>(a.grad_input.data()));
    // Group adjacent widths to bound the number of kernel instantiations.
    if (width <= 2048)
      tail_rows<T, 256, 8, 5><<<grid, 256, 0, stream>>>(g, y, out, width, rows);
    else if (width <= 3072)
      tail_rows<T, 256, 12, 8><<<grid, 256, 0, stream>>>(g, y, out, width, rows);
    else if (width < 4096)
      tail_rows<T, 256, 16, 12><<<grid, 256, 0, stream>>>(g, y, out, width, rows);
    else
      tail_rows<T, 256, 17><<<grid, 256, 0, stream>>>(g, y, out, width, rows);
  const auto error = cudaGetLastError();
  if (error != cudaSuccess)
    throw std::runtime_error(std::string("DTK softmax backward launch: ") + cudaGetErrorString(error));
}


bool use_tail(const Contract::Args &a) {
  const auto width = a.output.size(-1);
  if (a.output.dtype() != DataType::kFloat32 || width <= 1280 || width > 4352 ||
      width == 4096 || !a.output.numel() || a.output.numel() / width > 65535u * 65535u)
    return false;
  cudaDeviceProp info{};
  return cudaGetDeviceProperties(&info, a.output.device().index()) == cudaSuccess &&
         info.warpSize == 64;
}

Support supports(const Context& c,const Contract::Args& a,const Contract::Attrs& v){
 auto &x=a.output;auto rank=static_cast<std::int64_t>(x.ndim());auto axis=v.dim<0?v.dim+rank:v.dim;
 auto t=x.dtype();
 if(c.device.type()!=device||!c.stream||rank<=0||axis!=rank-1||(t!=DataType::kFloat32&&t!=DataType::kBFloat16))
  return Support::No("DTK softmax backward requires FP32/BF16 contiguous last axis and active stream");
 for(auto *z:{&a.grad_output,&a.output,&a.grad_input})
  if(z->device()!=c.device||z->dtype()!=t||z->shape()!=x.shape()||!z->IsContiguous())
   return Support::No("DTK softmax backward tensor mismatch");
 std::size_t n=x.numel(),unit=t==DataType::kFloat32?4:2;
 if(n>std::numeric_limits<std::size_t>::max()/unit)return Support::No("DTK softmax backward size overflow");
 auto bytes=n*unit;
 auto valid=[&](const Tensor &z){auto p=reinterpret_cast<std::uintptr_t>(z.data());return !bytes||(p&&p<=std::numeric_limits<std::uintptr_t>::max()-bytes);};
 if(!valid(a.grad_output)||!valid(a.output)||!valid(a.grad_input))return Support::No("DTK softmax backward invalid storage span");
 auto o=reinterpret_cast<std::uintptr_t>(a.grad_input.data());
 for(auto *z:{&a.grad_output,&a.output}){auto p=reinterpret_cast<std::uintptr_t>(z->data());if(bytes&&o<p+bytes&&p<o+bytes)return Support::No("DTK softmax backward overlapping output");}
 int current=-1;if(cudaGetDevice(&current)!=cudaSuccess||current!=c.device.index())return Support::No("DTK softmax backward wrong device");
 int owner = -1;
 if (hipStreamGetDevice(c.stream, &owner) != 0 || owner != current)
   return Support::No("DTK softmax backward requires a stream on the current device");
 return Support::Yes();
}
class Plan final:public sdk::Implementation<Contract>{
  bool tail_;
 public:
  explicit Plan(const Contract::Args &a)
      : tail_(use_tail(a)), width_(a.output.size(a.output.ndim() - 1)),
        rows_(width_ ? a.output.numel() / width_ : 0), dtype_(a.output.dtype()) {
    if (rows_ && rows_ <= cap * cap && (width_ == 4096 || (width_ > 256 && width_ <= 1280))) {
      cudaDeviceProp info{};
      cached_ = cudaGetDeviceProperties(&info, a.output.device().index()) == cudaSuccess &&
                info.warpSize == 64;
    }
  }
  void execute(const Context &c, const Contract::Args &a, const Contract::Attrs &) override {
    if (tail_)
      return launch_tail<float>(static_cast<cudaStream_t>(c.stream), a, width_, rows_);

    auto stream = static_cast<cudaStream_t>(c.stream);
    if (cached_) {
      if (dtype_ == DataType::kFloat32)
        launch_cached<float>(stream, a, width_, rows_);
      else
        launch_cached<__nv_bfloat16>(stream, a, width_, rows_);
      return;
    }
    for (std::size_t first = 0; first < rows_;) {
      auto blocks = static_cast<unsigned>(rows_ - first < cap ? rows_ - first : cap);
      auto g = a.grad_output.data();
      auto y = a.output.data();
      auto out = const_cast<void *>(a.grad_input.data());
      if (dtype_ == DataType::kFloat32)
        row_kernel<<<blocks, 256, 0, stream>>>(static_cast<const float *>(g),
            static_cast<const float *>(y), static_cast<float *>(out), width_, first, rows_);
      else
        row_kernel<<<blocks, 256, 0, stream>>>(static_cast<const __nv_bfloat16 *>(g),
            static_cast<const __nv_bfloat16 *>(y), static_cast<__nv_bfloat16 *>(out),
            width_, first, rows_);
      auto error = cudaGetLastError();
      if (error != cudaSuccess)
        throw std::runtime_error(std::string("DTK softmax backward launch: ") + cudaGetErrorString(error));
      first += blocks;
    }
  }

 private:
  static constexpr std::size_t cap = 65535;
  std::size_t width_, rows_;
  DataType dtype_;
  bool cached_ = false;
};
struct hygon_dtk_softmax_backward final {
  static void publish(sdk::Registry&r);
};

void hygon_dtk_softmax_backward::publish(sdk::Registry&r) {const auto id=std::string("hygon.dtk.softmax_backward:")+Contract::hash;
 r.add<Contract>({id,Contract::hash,supports,[](const Context&,const Contract::Args&a,const Contract::Attrs&){return std::make_unique<Plan>(a);},device});r.set_default<Contract>(device,id);}
}
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_softmax_backward)
