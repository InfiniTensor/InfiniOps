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
  size_t remaining_index = linear;
  size_t ndim = spatial_ndim + 2;
  for (size_t axis = ndim; axis > 0; --axis) {
    size_t i = axis - 1;
    coords[i] = remaining_index % out_shape[i];
    remaining_index /= out_shape[i];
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


#ifndef INFINIOPS_NVIDIA_CONVOLUTION_FROZEN_PROFILE
template <typename T>
__global__ void conv2d(T *out, const T *input, const T *weight, const T *bias,
                       Layout2D l, size_t count) {
  using Convert = Caster<Device::Type::kNvidia>;
  const auto i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const size_t ox = i % l.out_w, oy = (i / l.out_w) % l.out_h;
  const size_t nc = i / (l.out_w * l.out_h);
  const size_t n = nc / l.out_channels, oc = nc % l.out_channels;
  const size_t first = (oc / l.outputs_per_group) * l.channels_per_group;
  const auto y0 = int64_t(oy) * l.step_h - l.pad_h;
  const auto x0 = int64_t(ox) * l.step_w - l.pad_w;
  float acc = bias ? Convert::Cast<float>(bias[oc * l.bias]) : 0.f;
  for (size_t ic = 0; ic < l.channels_per_group; ++ic) {
    const auto xbase = n * l.x[0] + (first + ic) * l.x[1];
    const auto wbase = oc * l.w[0] + ic * l.w[1];
    for (size_t ky = 0; ky < l.kernel_h; ++ky) {
      const auto y = size_t(y0 + int64_t(ky) * l.dil_h);
      if (y >= l.input_h) continue;
      for (size_t kx = 0; kx < l.kernel_w; ++kx) {
        const auto x = size_t(x0 + int64_t(kx) * l.dil_w);
        if (x >= l.input_w) continue;
        acc += Convert::Cast<float>(input[xbase + y * l.x[2] + x * l.x[3]]) *
               Convert::Cast<float>(weight[wbase + ky * l.w[2] + kx * l.w[3]]);
      }
    }
  }
  out[n * l.y[0] + oc * l.y[1] + oy * l.y[2] + ox * l.y[3]] = Convert::Cast<T>(acc);
}
#endif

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

#ifndef INFINIOPS_NVIDIA_CONVOLUTION_FROZEN_PROFILE
  if (spatial_dims_ == 2) {
    layout_ = {input.size(2), input.size(3), out.size(1), out.size(2), out.size(3),
               weight.size(1), weight.size(0) / size_t(groups), weight.size(2), weight.size(3),
               padding[0], padding[1], stride[0], stride[1], dilation[0], dilation[1],
               {}, {}, {}, bias ? bias->stride(0) : 0};
    for (int i = 0; i < 4; ++i) {
      layout_.x[i] = input.stride(i);
      layout_.w[i] = weight.stride(i);
      layout_.y[i] = out.stride(i);
    }
    return;
  }
#endif
  views_ = cuda_style::stage_convolution_metadata(input, weight, bias, out, stride, padding,
      dilation, [&](const std::byte *host, std::size_t bytes) {
        auto *data = metadata_.Allocate(bytes);
        if (cudaMemcpy(data, host, bytes, cudaMemcpyHostToDevice) != cudaSuccess)
          throw std::runtime_error("CudaConv failed to upload device metadata");
        metadata_.publish();
        return data;
      });
}

template <class T, unsigned int Block>
void Submission::launch(cudaStream_t stream, const void *input, const void *weight,
                        const void *bias, void *out) const {
  const auto width = std::min<std::size_t>(Block, output_size_);
  const dim3 block(static_cast<unsigned int>(width));
  const dim3 grid(static_cast<unsigned int>((output_size_ - 1) / width + 1));
#ifndef INFINIOPS_NVIDIA_CONVOLUTION_FROZEN_PROFILE
  if (spatial_dims_ == 2) {
    conv2d<T><<<grid, block, 0, stream>>>(static_cast<T *>(out), static_cast<const T *>(input),
        static_cast<const T *>(weight), static_cast<const T *>(bias), layout_, output_size_);
    return;
  }
#endif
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
  metadata_.validate(stream);
  metadata_.check_launch();
  switch (dtype_) {
    case DataType::kFloat32: dispatch_block<float>(stream, input, weight, bias, out); break;
    case DataType::kFloat16: dispatch_block<half>(stream, input, weight, bias, out); break;
    case DataType::kBFloat16: dispatch_block<__nv_bfloat16>(stream, input, weight, bias, out); break;
    default: throw std::invalid_argument("CudaConv::operator()");
  }
  metadata_.check_launch();
}

} // namespace infini::ops::nvidia_convolution
