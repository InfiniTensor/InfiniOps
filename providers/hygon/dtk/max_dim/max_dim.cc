#include <infini/ops/contracts/max_dim.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

extern "C" int hipStreamGetDevice(void *, int *);

namespace {
using namespace infini::ops;
using Contract=contracts::MaxDim;
constexpr auto device=Device::Type::kHygon;
// First NaN wins, otherwise first maximal value, including negative infinity.
__global__ void reduce_rows(const float *input,float *values,std::int64_t *indices,
                            std::int64_t rows,std::int64_t width) {
 __shared__ float best_values[256]; __shared__ std::int64_t best_indices[256];
 for(std::int64_t row=blockIdx.x;row<rows;row+=gridDim.x) {
  const int tid=threadIdx.x; float best=-INFINITY; std::int64_t pos=INT64_MAX;
  for(std::int64_t col=tid;col<width;col+=blockDim.x) {
   const float v=input[row*width+col];
   if((isnan(v)&&(!isnan(best)||col<pos))||(!isnan(best)&&(v>best||(v==best&&col<pos)))){best=v;pos=col;}
  }
  best_values[tid]=best;best_indices[tid]=pos;__syncthreads();
  for(int stride=128;stride;stride/=2) {
   if(tid<stride){const float v=best_values[tid+stride];const auto j=best_indices[tid+stride];
    if((isnan(v)&&(!isnan(best_values[tid])||j<best_indices[tid]))||
       (!isnan(best_values[tid])&&(v>best_values[tid]||(v==best_values[tid]&&j<best_indices[tid])))){
      best_values[tid]=v;best_indices[tid]=j;}}
   __syncthreads();
  }
  if(!tid){indices[row]=best_indices[0];values[row]=input[row*width+best_indices[0]];}
  __syncthreads();
 }
}

namespace wide {
constexpr unsigned width = 4096;
constexpr unsigned threads = 512;
constexpr unsigned group = 32;
constexpr unsigned groups = threads / group;

struct Winner {
  unsigned key, column, bits;
};

// Both signs of zero map to the midpoint. All NaNs outrank +inf.
// Carry the original bits through the tree to retain payloads and zero signs.
__device__ inline unsigned order(unsigned bits) {
  constexpr unsigned sign = 0x80000000u;
  const unsigned magnitude = bits & (sign - 1);
  if (magnitude > 0x7f800000u) return 0xffffffffu;
  return (bits & sign) ? sign - magnitude : sign + magnitude;
}

__device__ inline Winner lane_max(const uint4 *line, unsigned lane) {
  // Zero is strictly below order(-inf). Visit columns in increasing order
  // so an equal key never replaces an earlier column in this lane.
  Winner best{};
#pragma unroll
  for (unsigned k = 0; k < width / (4 * threads); ++k) {
    const unsigned i = lane + k * threads;
    const uint4 pack = line[i];
    const unsigned words[] = {pack.x, pack.y, pack.z, pack.w};
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
      const auto key = order(words[j]);
      if (key > best.key) best = {key, i * 4 + j, words[j]};
    }
  }
  return best;
}

__device__ inline Winner combine(Winner a, Winner b) {
  return b.key > a.key || (b.key == a.key && b.column < a.column) ? b : a;
}

template <unsigned N>
__device__ inline Winner reduce(Winner best) {
#pragma unroll
  for (int step = N / 2; step; step >>= 1) {
    const Winner other{__shfl_xor(best.key, step, group),
                       __shfl_xor(best.column, step, group),
                       __shfl_xor(best.bits, step, group)};
    best = combine(best, other);
  }
  return best;
}

__global__ void __launch_bounds__(threads) reduce_rows_4096(
    const uint4 *input, unsigned *values, std::int64_t *indices, unsigned rows) {
  __shared__ Winner partial[groups];
  const unsigned row = blockIdx.x + gridDim.x * blockIdx.y;
  if (row >= rows) return;
  const unsigned tid = threadIdx.x;
  const auto *line = input + std::size_t(row) * (width / 4);
  Winner best = reduce<group>(lane_max(line, tid));
  if (tid % group == 0) partial[tid / group] = best;
  __syncthreads();
  if (tid < group) {
    // Replicate the leaders to keep the full shuffle group active.
    best = reduce<groups>(partial[tid % groups]);
    if (tid == 0) {
      indices[row] = best.column;
      values[row] = best.bits;
    }
  }
}
} // namespace wide

class Plan final:public sdk::Implementation<Contract>{
 public:void execute(const Context &ctx,const Contract::Args &a,const Contract::Attrs &) override {
  const auto width=a.input.size(-1),rows=a.input.numel()/width;if(!rows)return;
  const auto stream = static_cast<cudaStream_t>(ctx.stream);
  const auto *input = a.input.data();
  auto *values = const_cast<void *>(a.values.data());
  auto *indices = static_cast<std::int64_t *>(const_cast<void *>(a.indices.data()));
  // Recheck the address on every binding. Each 4096-element row preserves alignment.
  if (width == wide::width && reinterpret_cast<std::uintptr_t>(input) % alignof(uint4) == 0) {
    // Both grid dimensions fit 65535 for all admitted row counts (<= INT_MAX).
    const unsigned count = static_cast<unsigned>(rows);
    const unsigned y = 1 + (count - 1) / 65535;
    const unsigned x = 1 + (count - 1) / y;
    wide::reduce_rows_4096<<<dim3(x, y), wide::threads, 0, stream>>>(
        static_cast<const uint4 *>(input), static_cast<unsigned *>(values), indices, count);
  } else {
    const auto blocks=static_cast<unsigned>(std::min<std::size_t>(rows,65535));
    reduce_rows<<<blocks,256,0,stream>>>(static_cast<const float *>(input),
                                        static_cast<float *>(values), indices, rows, width);
  }
  auto status=cudaPeekAtLastError();if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
 }
};
struct hygon_dtk_max_dim final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_max_dim::publish(sdk::Registry &registry) {
 const auto id=std::string("hygon.dtk.max_dim:")+Contract::hash;
 registry.add<Contract>({id,Contract::hash,
 [](const Context &ctx,const Contract::Args &a,const Contract::Attrs &attrs){
  int current=-1;const auto rank=static_cast<std::int64_t>(a.input.ndim());
  if(ctx.device.type()!=device||a.input.device()!=ctx.device||a.values.device()!=ctx.device||
     a.indices.device()!=ctx.device||a.input.dtype()!=DataType::kFloat32||!rank||
     (attrs.dim!=-1&&attrs.dim!=rank-1)||!a.input.IsContiguous()||!a.values.IsContiguous()||
     !a.indices.IsContiguous()||!ctx.stream||cudaGetDevice(&current)!=cudaSuccess||
     current!=ctx.device.index()||!a.input.size(-1)||
     a.input.size(-1)>std::numeric_limits<int>::max()||
     a.input.numel()/a.input.size(-1)>std::numeric_limits<int>::max())
   return Support::No("Hygon MaxDim requires contiguous FP32 last-axis reduction on an active device and stream");
  // Prepared plans may be rebound to another stream on the same device.
  int owner = -1;
  if (hipStreamGetDevice(ctx.stream, &owner) != 0 || owner != current)
    return Support::No("Hygon MaxDim requires a stream on the active device");
  return Support::Yes();},
 [](const Context &,const Contract::Args &,const Contract::Attrs &){return std::make_unique<Plan>();},device});
 registry.set_default<Contract>(device,id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_max_dim)
