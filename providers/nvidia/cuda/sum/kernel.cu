// Ported from InfiniOps 1ca4777610d77e9063fffdb975ab35da8466104d, MIT.
#include "submission.h"
#include "kernel.cuh"
#ifndef INFINIOPS_NVIDIA_SUM_FROZEN_PROFILE
#include "../../../common/cuda_style/sum/parallel.cuh"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>

namespace infini::ops::nvidia_sum {
namespace {
#ifndef INFINIOPS_NVIDIA_SUM_FROZEN_PROFILE
// When a short reduction is the entire output, keep the tree in one warp.
// Widen partials before addition so cancellation is not dominated by the
// order of FP32 additions. All lanes participate, including an uneven tail.
__global__ void ShortScalarSum(const float *input, float *out,
                               std::int64_t stride, int length) {
  double total = 0.0;
  for (int i = threadIdx.x; i < length; i += warpSize)
    total += static_cast<double>(input[i * stride]);
  for (int delta = warpSize / 2; delta; delta /= 2)
    total += __shfl_down_sync(0xffffffffu, total, delta);
  if (threadIdx.x == 0) *out = __double2float_rn(total);
}

// In the strided-reduction case, the innermost non-reduced dimension
// must be unit stride so adjacent output lanes load adjacent input elements.
bool has_contiguous_output_axis(const Layout &layout, std::size_t tile) {
  for (int d = layout.rank - 1; d >= 0; --d) {
    if (d == layout.axis || layout.shape[d] == 1) continue;
    return layout.stride[d] == 1 && std::size_t(layout.shape[d]) >= tile;
  }
  return false;
}

template <unsigned OutputLanes, unsigned ReduceLanes, typename T>
void SubmitParallel(const void *input, void *out, Layout layout,
                    std::size_t output_count, cudaStream_t stream) {
  const dim3 block = OutputLanes == 1 ? dim3(ReduceLanes) : dim3(OutputLanes, ReduceLanes);
  const auto blocks = static_cast<unsigned>((output_count - 1) / OutputLanes + 1);
  cuda_style::parallel_sum_kernel<T, Layout, SumConversion<T>, OutputLanes, ReduceLanes>
      <<<blocks, block, 0, stream>>>(static_cast<const T *>(input), static_cast<T *>(out),
                                    layout, output_count);
}

#endif

template <typename T>
void Submit(const void* input, void* out, Layout layout,
            std::size_t output_count, cudaStream_t stream) {
#ifndef INFINIOPS_NVIDIA_SUM_FROZEN_PROFILE
  // Many independent outputs already saturate the one-thread path.
  // Bound outputs per reduced element more tightly for strided reads.
  // Divide the bounded output count to avoid overflow with large extents.
  if (layout.reduce_length >= 256 && output_count >= 64 && output_count <= 8192) {
    const auto length = static_cast<std::size_t>(layout.reduce_length);
    if (layout.stride[layout.axis] == 1 && (output_count - 1) / 16 < length) {
      SubmitParallel<1, 256, T>(input, out, layout, output_count, stream);
      return;
    }
    if (layout.stride[layout.axis] > 1 && (output_count - 1) / 4 < length &&
        has_contiguous_output_axis(layout, 8)) {
      SubmitParallel<8, 32, T>(input, out, layout, output_count, stream);
      return;
    }
  }
#endif
  constexpr unsigned kThreads = 256;
  const auto blocks = static_cast<unsigned>(
      std::min<std::size_t>((output_count - 1) / kThreads + 1, 65535));
  SumKernel<T><<<blocks, kThreads, 0, stream>>>(
      static_cast<const T*>(input), static_cast<T*>(out), layout, output_count);
}
}  // namespace

void Launch(const void* input, void* out, DataType dtype, Layout layout,
            std::size_t output_count, cudaStream_t stream) {
  if (!output_count) return;
  switch (dtype) {
    case DataType::kFloat16:
      Submit<__half>(input, out, layout, output_count, stream);
      break;
    case DataType::kBFloat16:
      Submit<__nv_bfloat16>(input, out, layout, output_count, stream);
      break;
    case DataType::kFloat32:
#ifndef INFINIOPS_NVIDIA_SUM_FROZEN_PROFILE
      // Bound the work to eight loads per lane. All non-reduced extents
      // are one, so only the reduced stride is needed to compute addresses.
      if (output_count == 1 && layout.reduce_length > 1 && layout.reduce_length <= 256) {
        ShortScalarSum<<<1, 32, 0, stream>>>(
            static_cast<const float *>(input), static_cast<float *>(out),
            layout.stride[layout.axis], static_cast<int>(layout.reduce_length));
        break;
      }
#endif
      Submit<float>(input, out, layout, output_count, stream);
      break;
    default:
      throw std::invalid_argument("NVIDIA Sum unsupported dtype");
  }
  const auto status = cudaPeekAtLastError();
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
}  // namespace infini::ops::nvidia_sum
