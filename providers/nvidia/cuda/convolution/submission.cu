// Device kernel from InfiniOps 1ca4777610d77e9063fffdb975ab35da8466104d.
#include "submission.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <type_traits>

namespace infini::ops::nvidia_convolution {
namespace {

template <Device::Type>
struct Caster {
  template <class Dst, class Src>
  __device__ static __forceinline__ Dst Cast(Src x) {
    if constexpr (std::is_same_v<Dst, Src>)
      return x;
    else if constexpr (std::is_same_v<Src, half>)
      return __half2float(x);
    else if constexpr (std::is_same_v<Src, __nv_bfloat16>)
      return __bfloat162float(x);
    else if constexpr (std::is_same_v<Dst, half>)
      return __float2half(x);
    else
      return __float2bfloat16(x);
  }
};

} // namespace

namespace {

__device__ __forceinline__ size_t
OffsetFromCoordinates(const size_t* __restrict__ coords, size_t ndim,
                      const ptrdiff_t* __restrict__ strides) {
  size_t offset = 0;
  for (size_t i = 0; i < ndim; ++i) {
    offset += coords[i] * strides[i];
  }
  return offset;
}

}  // namespace

template <Device::Type kDev, typename T, unsigned int block_size>
__global__ void ConvKernel(T* __restrict__ out, const T* __restrict__ input,
                           const T* __restrict__ weight,
                           const T* __restrict__ bias,
                           const size_t* __restrict__ input_shape,
                           const size_t* __restrict__ weight_shape,
                           const size_t* __restrict__ out_shape,
                           const ptrdiff_t* __restrict__ input_strides,
                           const ptrdiff_t* __restrict__ weight_strides,
                           const ptrdiff_t* __restrict__ out_strides,
                           const ptrdiff_t* __restrict__ bias_strides,
                           const int64_t* __restrict__ padding,
                           const int64_t* __restrict__ stride,
                           const int64_t* __restrict__ dilation,
                           size_t output_size, size_t spatial_ndim,
                           size_t kernel_size, int64_t groups, bool has_bias) {
  size_t linear = blockIdx.x * blockDim.x + threadIdx.x;
  if (linear >= output_size) {
    return;
  }

  size_t coords[5] = {0, 0, 0, 0, 0};
  size_t tmp = linear;
  size_t ndim = spatial_ndim + 2;
  for (size_t axis = ndim; axis > 0; --axis) {
    size_t i = axis - 1;
    coords[i] = tmp % out_shape[i];
    tmp /= out_shape[i];
  }

  size_t batch = coords[0];
  size_t out_channel = coords[1];
  size_t out_offset = OffsetFromCoordinates(coords, ndim, out_strides);
  size_t out_channels_per_group = weight_shape[0] / groups;
  size_t input_channels_per_group = weight_shape[1];
  size_t group = out_channel / out_channels_per_group;

  float acc = 0.0f;
  if (has_bias) {
    acc =
        Caster<kDev>::template Cast<float>(bias[out_channel * bias_strides[0]]);
  }

  for (size_t in_group_channel = 0; in_group_channel < input_channels_per_group;
       ++in_group_channel) {
    size_t input_channel = group * input_channels_per_group + in_group_channel;

    for (size_t kernel_linear = 0; kernel_linear < kernel_size;
         ++kernel_linear) {
      size_t kernel_coords[3] = {0, 0, 0};
      size_t rem = kernel_linear;
      bool inside = true;
      size_t input_spatial[3] = {0, 0, 0};

      for (size_t rev = spatial_ndim; rev > 0; --rev) {
        size_t d = rev - 1;
        kernel_coords[d] = rem % weight_shape[d + 2];
        rem /= weight_shape[d + 2];
      }

      for (size_t d = 0; d < spatial_ndim; ++d) {
        int64_t pos = static_cast<int64_t>(coords[d + 2]) * stride[d] -
                      padding[d] +
                      static_cast<int64_t>(kernel_coords[d]) * dilation[d];
        if (pos < 0 || pos >= static_cast<int64_t>(input_shape[d + 2])) {
          inside = false;
          break;
        }
        input_spatial[d] = static_cast<size_t>(pos);
      }

      if (!inside) {
        continue;
      }

      size_t input_coords[5] = {batch, input_channel, 0, 0, 0};
      size_t weight_coords[5] = {out_channel, in_group_channel, 0, 0, 0};
      for (size_t d = 0; d < spatial_ndim; ++d) {
        input_coords[d + 2] = input_spatial[d];
        weight_coords[d + 2] = kernel_coords[d];
      }

      float x = Caster<kDev>::template Cast<float>(
          input[OffsetFromCoordinates(input_coords, ndim, input_strides)]);
      float w = Caster<kDev>::template Cast<float>(
          weight[OffsetFromCoordinates(weight_coords, ndim, weight_strides)]);
      acc += x * w;
    }
  }

  out[out_offset] = Caster<kDev>::template Cast<T>(acc);
}


Submission::Submission(const Tensor &input, const Tensor &weight, const std::optional<Tensor> &bias,
                       const Tensor &out, const std::vector<std::int64_t> &stride,
                       const std::vector<std::int64_t> &padding, const std::vector<std::int64_t> &dilation,
                       std::int64_t groups)
    : dtype_(out.dtype()), output_size_(out.numel()), spatial_dims_(input.ndim() - 2),
      groups_(groups), has_bias_(bias.has_value()), block_size_(128) {
  int max_threads = 0;
  if (cudaDeviceGetAttribute(&max_threads, cudaDevAttrMaxThreadsPerBlock,
                             out.device().index()) == cudaSuccess)
    block_size_ = block_size(max_threads);
  for (std::size_t d = 0; d < spatial_dims_; ++d)
    kernel_elements_ *= weight.size(d + 2);

  views_ = cuda_style::stage_convolution_metadata(input, weight, bias, out, stride, padding,
      dilation, [&](const std::byte *host, std::size_t bytes) {
        const auto allocation = cudaMalloc(reinterpret_cast<void **>(&metadata_), bytes);
        if (allocation != cudaSuccess || !metadata_) {
          if (metadata_)
            cudaFree(metadata_);
          throw std::runtime_error("CudaConv failed to allocate device metadata");
        }
        if (cudaMemcpy(metadata_, host, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
          cudaFree(metadata_);
          throw std::runtime_error("CudaConv failed to upload device metadata");
        }
        return metadata_;
      });
}

Submission::~Submission() { cudaFree(metadata_); }

template <class T, unsigned int Block>
void Submission::launch(cudaStream_t stream, const void *input, const void *weight,
                        const void *bias, void *out) const {
  const auto width = std::min<std::size_t>(Block, output_size_);
  const dim3 block(static_cast<unsigned int>(width));
  const dim3 grid(static_cast<unsigned int>((output_size_ - 1) / width + 1));
  ConvKernel<Device::Type::kNvidia, T, Block><<<grid, block, 0, stream>>>(
      static_cast<T *>(out), static_cast<const T *>(input), static_cast<const T *>(weight),
      static_cast<const T *>(bias), views_.input_shape, views_.weight_shape, views_.out_shape,
      views_.input_strides, views_.weight_strides, views_.out_strides, views_.bias_stride,
      views_.padding, views_.stride, views_.dilation,
      output_size_, spatial_dims_, kernel_elements_, groups_, has_bias_);
}

template <class T>
void Submission::dispatch_block(cudaStream_t stream, const void *input, const void *weight,
                                const void *bias, void *out) const {
  switch (block_size_) {
    case 1024: launch<T, 1024>(stream, input, weight, bias, out); break;
    case 512: launch<T, 512>(stream, input, weight, bias, out); break;
    case 256: launch<T, 256>(stream, input, weight, bias, out); break;
    default: launch<T, 128>(stream, input, weight, bias, out); break;
  }
}

void Submission::run(cudaStream_t stream, const void *input, const void *weight,
                     const void *bias, void *out) const {
  if (!output_size_) return;
  switch (dtype_) {
    case DataType::kFloat32: dispatch_block<float>(stream, input, weight, bias, out); break;
    case DataType::kFloat16: dispatch_block<half>(stream, input, weight, bias, out); break;
    case DataType::kBFloat16: dispatch_block<__nv_bfloat16>(stream, input, weight, bias, out); break;
    default: throw std::invalid_argument("CudaConv::operator()");
  }
}

} // namespace infini::ops::nvidia_convolution
