#include <infini/ops/contracts/rms_norm_residual_fp32.h>

#include <cub/block/block_reduce.cuh>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>

namespace {
using namespace infini::ops;
using Contract = contracts::RmsNormResidualFp32;
constexpr auto device_type = Device::Type::kNvidia;
constexpr unsigned threads = 256;
constexpr unsigned max_blocks = 65535;
using BFloat = __nv_bfloat16;

__device__ float as_float(BFloat value) { return __bfloat162float(value); }
__device__ float as_float(float value) { return value; }
template <class T> __device__ T as_output(float value);
template <> __device__ float as_output<float>(float value) { return value; }
template <> __device__ BFloat as_output<BFloat>(float value) { return __float2bfloat16_rn(value); }

template <class Input, class Residual, class ResidualOutput>
__global__ void rms_norm_residual_fp32_kernel(
    const Input* input, const Residual* residual, const Input* weight, Input* output,
    ResidualOutput* residual_output, std::size_t rows, std::size_t width, float epsilon) {
  using BlockReduce = cub::BlockReduce<float, threads>;
  __shared__ typename BlockReduce::TempStorage reduction;
  __shared__ float inv_rms;
  for (std::size_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const auto base = row * width;
    float squared = 0.0f;
    for (std::size_t column = threadIdx.x; column < width; column += blockDim.x) {
      const auto index = base + column;
      const float sum = as_float(input[index]) + as_float(residual[index]);
      squared += sum * sum;
      residual_output[index] = as_output<ResidualOutput>(sum);
    }
    const float total = BlockReduce(reduction).Sum(squared);
    if (threadIdx.x == 0) inv_rms = rsqrtf(total / static_cast<float>(width) + epsilon);
    __syncthreads();
    for (std::size_t column = threadIdx.x; column < width; column += blockDim.x) {
      const auto index = base + column;
      // Recompute the FP32 sum so a BF16 residual output never feeds normalization.
      const float sum = as_float(input[index]) + as_float(residual[index]);
      const float normalized = sum * inv_rms;
      output[index] = as_output<Input>(normalized * as_float(weight[column]));
    }
    __syncthreads();
  }
}

constexpr unsigned vector_lanes = 8;
constexpr unsigned vector_threads = threads;
// Bound the live FP32 sums to 32 per thread. Short rows leave extra lanes
// idle, but every thread still participates in the block-wide reduction.
constexpr unsigned vectors_per_thread = 4;
constexpr unsigned max_vector_width = vector_threads * vector_lanes * vectors_per_thread;

template <typename T>
struct Vector {
  T lanes[vector_lanes];
};

__device__ __forceinline__ uint4 load_packet(const void* ptr) {
  uint4 words;
  asm volatile("ld.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(words.x), "=r"(words.y), "=r"(words.z), "=r"(words.w)
               : "l"(__cvta_generic_to_global(ptr))
               : "memory");
  return words;
}

__device__ __forceinline__ void store_packet(void* ptr, const uint4 words) {
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(__cvta_generic_to_global(ptr)), "r"(words.x), "r"(words.y),
                 "r"(words.z), "r"(words.w)
               : "memory");
}

__device__ __forceinline__ Vector<BFloat> load_vector(const BFloat* ptr) {
  const auto packet = load_packet(ptr);
  const unsigned words[] = {packet.x, packet.y, packet.z, packet.w};
  Vector<BFloat> value;
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    value.lanes[2 * i] = __ushort_as_bfloat16(static_cast<unsigned short>(words[i]));
    value.lanes[2 * i + 1] = __ushort_as_bfloat16(static_cast<unsigned short>(words[i] >> 16));
  }
  return value;
}

__device__ __forceinline__ Vector<float> load_vector(const float* ptr) {
  const auto low = load_packet(ptr);
  const auto high = load_packet(ptr + 4);
  return {{__uint_as_float(low.x), __uint_as_float(low.y), __uint_as_float(low.z),
           __uint_as_float(low.w), __uint_as_float(high.x), __uint_as_float(high.y),
           __uint_as_float(high.z), __uint_as_float(high.w)}};
}

__device__ __forceinline__ unsigned pack_bfloat16(BFloat low, BFloat high) {
  return static_cast<unsigned>(__bfloat16_as_ushort(low)) |
         (static_cast<unsigned>(__bfloat16_as_ushort(high)) << 16);
}

__device__ __forceinline__ void store_vector(BFloat* ptr, const Vector<BFloat>& value) {
  const auto& lanes = value.lanes;
  store_packet(ptr, make_uint4(pack_bfloat16(lanes[0], lanes[1]), pack_bfloat16(lanes[2], lanes[3]),
                               pack_bfloat16(lanes[4], lanes[5]), pack_bfloat16(lanes[6], lanes[7])));
}

__device__ __forceinline__ void store_vector(float* ptr, const Vector<float>& value) {
  const auto& lanes = value.lanes;
  store_packet(ptr, make_uint4(__float_as_uint(lanes[0]), __float_as_uint(lanes[1]),
                               __float_as_uint(lanes[2]), __float_as_uint(lanes[3])));
  store_packet(ptr + 4, make_uint4(__float_as_uint(lanes[4]), __float_as_uint(lanes[5]),
                                   __float_as_uint(lanes[6]), __float_as_uint(lanes[7])));
}

template <typename Residual, typename ResidualOutput>
__global__ void rms_norm_residual_fp32_vector_kernel(
    const BFloat* input, const Residual* residual, const BFloat* weight, BFloat* output,
    ResidualOutput* residual_output, unsigned width, float epsilon) {
  using BlockReduce = cub::BlockReduce<float, vector_threads>;
  __shared__ typename BlockReduce::TempStorage reduction;
  __shared__ float inv_rms;
  const auto row = static_cast<std::size_t>(blockIdx.x) * width;
  float sums[vectors_per_thread][vector_lanes];
  float squared = 0.0f;
#pragma unroll
  for (unsigned v = 0; v < vectors_per_thread; ++v) {
    const auto column = (threadIdx.x + v * vector_threads) * vector_lanes;
    if (column >= width) continue;
    const auto at = row + column;
    const auto x = load_vector(input + at);
    const auto r = load_vector(residual + at);
    Vector<ResidualOutput> saved;
#pragma unroll
    for (unsigned lane = 0; lane < vector_lanes; ++lane) {
      const float sum = as_float(x.lanes[lane]) + as_float(r.lanes[lane]);
      sums[v][lane] = sum;
      squared += sum * sum;
      saved.lanes[lane] = as_output<ResidualOutput>(sum);
    }
    store_vector(residual_output + at, saved);
  }
  const float total = BlockReduce(reduction).Sum(squared);
  if (threadIdx.x == 0) inv_rms = rsqrtf(total / static_cast<float>(width) + epsilon);
  __syncthreads();
#pragma unroll
  for (unsigned v = 0; v < vectors_per_thread; ++v) {
    const auto column = (threadIdx.x + v * vector_threads) * vector_lanes;
    if (column >= width) continue;
    const auto w = load_vector(weight + column);
    Vector<BFloat> y;
#pragma unroll
    for (unsigned lane = 0; lane < vector_lanes; ++lane) {
      const float normalized = sums[v][lane] * inv_rms;
      y.lanes[lane] = as_output<BFloat>(normalized * as_float(w.lanes[lane]));
    }
    store_vector(output + row + column, y);
  }
}

bool vector_aligned(const Contract::Args& args) {
  const void* values[] = {args.input.data(), args.residual.data(), args.weight.data(),
                          args.out.data(), args.residual_out.data()};
  return std::all_of(values, values + 5,
                     [](const void* ptr) {
                       return reinterpret_cast<std::uintptr_t>(ptr) % 16 == 0;
                     });
}

bool owned_stream(const Context& context) {
  if (context.device.type() != device_type || !context.stream) return false;
  CUcontext current = nullptr, owner = nullptr;
  CUdevice current_device = -1;
  return cuCtxGetCurrent(&current) == CUDA_SUCCESS && current &&
      cuCtxGetDevice(&current_device) == CUDA_SUCCESS && current_device >= 0 &&
      static_cast<std::size_t>(current_device) == context.device.index() &&
      cuStreamGetCtx(static_cast<CUstream>(context.stream), &owner) == CUDA_SUCCESS &&
      current == owner;
}

Support supports(const Context& context, const Contract::Args& args, const Contract::Attrs&) {
  if (!owned_stream(context))
    return Support::No("NVIDIA FP32 residual RMSNorm requires an owning device stream");
  if (args.weight.dtype() != args.input.dtype() ||
      (args.input.dtype() != DataType::kBFloat16 && args.input.dtype() != DataType::kFloat32) ||
      args.post_residual || (args.residual.dtype() != DataType::kBFloat16 &&
                              args.residual.dtype() != DataType::kFloat32))
    return Support::No("NVIDIA residual RMSNorm requires matching BF16 or FP32 input and weight, BF16 or FP32 residual, and no post-residual");
  if (args.input.numel() > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(float))
    return Support::No("NVIDIA FP32 residual RMSNorm exceeds the qualified byte span");
  return Support::Yes();
}

template <class Input, class Residual, class ResidualOutput>
void launch_scalar(const Context& context, const Contract::Args& args, float epsilon,
                   unsigned blocks, std::size_t rows) {
  rms_norm_residual_fp32_kernel
      <<<blocks, threads, 0, static_cast<cudaStream_t>(context.stream)>>>(
      static_cast<const Input*>(args.input.data()), static_cast<const Residual*>(args.residual.data()),
      static_cast<const Input*>(args.weight.data()), static_cast<Input*>(const_cast<void*>(args.out.data())),
      static_cast<ResidualOutput*>(const_cast<void*>(args.residual_out.data())),
      rows, args.input.size(1), epsilon);
}

template <class Residual, class ResidualOutput>
void launch(const Context& context, const Contract::Args& args, float epsilon) {
  const auto rows = args.input.size(0);
  const auto blocks = static_cast<unsigned>(std::min<std::size_t>(rows, max_blocks));
  // One CTA per row. Complete packets keep every row aligned, including
  // residuals with a different element size. Otherwise use the scalar kernel.
  const auto width = args.input.size(1);
  if (rows <= max_blocks && width <= max_vector_width &&
      width % vector_lanes == 0 && vector_aligned(args)) {
    rms_norm_residual_fp32_vector_kernel<Residual, ResidualOutput>
        <<<blocks, vector_threads, 0, static_cast<cudaStream_t>(context.stream)>>>(
        static_cast<const BFloat*>(args.input.data()), static_cast<const Residual*>(args.residual.data()),
        static_cast<const BFloat*>(args.weight.data()), static_cast<BFloat*>(const_cast<void*>(args.out.data())),
        static_cast<ResidualOutput*>(const_cast<void*>(args.residual_out.data())),
        static_cast<unsigned>(width), epsilon);
    return;
  }
  launch_scalar<BFloat, Residual, ResidualOutput>(context, args, epsilon, blocks, rows);
}

template <class Residual>
void launch_for_output(const Context& context, const Contract::Args& args, float epsilon) {
  if (args.input.dtype() == DataType::kFloat32) {
    const auto rows = args.input.size(0);
    const auto blocks = static_cast<unsigned>(std::min<std::size_t>(rows, max_blocks));
    launch_scalar<float, Residual, float>(context, args, epsilon, blocks, rows);
  } else if (args.residual_out.dtype() == DataType::kFloat32)
    launch<Residual, float>(context, args, epsilon);
  else
    launch<Residual, BFloat>(context, args, epsilon);
}

class Plan final : public sdk::Implementation<Contract> {
 public:
  bool capture_safe() const override { return true; }
  void execute(const Context& context, const Contract::Args& args, const Contract::Attrs& attrs) override {
    if (!args.input.numel()) return;
    const auto epsilon = static_cast<float>(attrs.eps);
    if (args.residual.dtype() == DataType::kFloat32) launch_for_output<float>(context, args, epsilon);
    else launch_for_output<BFloat>(context, args, epsilon);
    const auto error = cudaPeekAtLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
  }
};

struct nvidia_cuda_rms_norm_residual_fp32 final {
  static void publish(sdk::Registry& registry);
};

void nvidia_cuda_rms_norm_residual_fp32::publish(sdk::Registry& registry) {
  const std::string id = "nvidia.cuda.rms_norm_residual_fp32";
  registry.add<Contract>({id, Contract::hash, supports,
    [](const Context&, const Contract::Args&, const Contract::Attrs&) {
      return std::make_unique<Plan>();
    }, device_type});
  registry.set_default<Contract>(device_type, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_rms_norm_residual_fp32)
