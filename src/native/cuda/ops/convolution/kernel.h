#ifndef INFINI_OPS_CUDA_CONVOLUTION_KERNEL_H_
#define INFINI_OPS_CUDA_CONVOLUTION_KERNEL_H_

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <vector>

#include "base/conv1d.h"
#include "base/conv2d.h"
#include "base/conv3d.h"
#include "base/convolution.h"
#include "common/generic_utils.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/convolution/kernel.cuh"
#include "native/cuda/runtime_utils.h"
#ifdef INFINIOPS_ENABLE_NT_CONV2D_R14
#include "nt_gemm_conv2d_r14_verify.h"
#include "nt_pack_patch_embed_r14.h"
#endif

namespace infini::ops {

template <typename Backend, typename Op>
class CudaConv : public Op {
 public:
  using Op::operator();

  template <typename Padding>
  CudaConv(const Tensor input, const Tensor weight, std::optional<Tensor> bias,
           const std::vector<int64_t> stride, const Padding padding,
           const std::vector<int64_t> dilation, const int64_t groups,
           Tensor out)
      : Op{input, weight, bias, stride, padding, dilation, groups, out} {
    InitializeMetadata();
  }

  CudaConv(const Tensor input, const Tensor weight, std::optional<Tensor> bias,
           const std::vector<int64_t> stride,
           const std::vector<int64_t> padding,
           const std::vector<int64_t> dilation, const bool transposed,
           const std::vector<int64_t> output_padding, const int64_t groups,
           Tensor out)
      : Op{input,    weight,     bias,           stride, padding,
           dilation, transposed, output_padding, groups, out} {
    InitializeMetadata();
  }

  ~CudaConv() { Backend::Free(d_metadata_); }

  void operator()(const Tensor input, const Tensor weight,
                  std::optional<Tensor> bias, const std::vector<int64_t> stride,
                  const std::vector<int64_t> padding,
                  const std::vector<int64_t> dilation, const int64_t /*groups*/,
                  Tensor out) const {
    const auto& metadata = this->metadata_;
    if (metadata.output_size == 0) {
      return;
    }

    auto cuda_stream = static_cast<typename Backend::Stream>(
        this->stream_ ? this->stream_ : 0);

#ifdef INFINIOPS_ENABLE_NT_CONV2D_R14
    if (metadata.spatial_ndim == 2 && metadata.groups == 1 &&
        bias.has_value() &&
        (metadata.out_type == DataType::kBFloat16 ||
         metadata.out_type == DataType::kFloat16) &&
        input.dtype() == metadata.out_type &&
        weight.dtype() == metadata.out_type &&
        bias->dtype() == metadata.out_type && stride.size() == 2 &&
        padding.size() == 2 && dilation.size() == 2) {
      const auto& in_s = input.shape();
      const auto& in_st = input.strides();
      const auto& w_s = weight.shape();
      const auto& w_st = weight.strides();
      const auto& out_s = out.shape();
      const auto& out_st = out.strides();
      const auto& b_st = bias->strides();

      int64_t B = in_s[0], C_in = in_s[1], H = in_s[2], W = in_s[3];
      int64_t C_out = w_s[0], kH = w_s[2], kW = w_s[3];
      int64_t Ho = out_s[2], Wo = out_s[3];
      int64_t P = Ho * Wo, K = C_in * kH * kW, N = C_out;

      bool conv_match = B > 0 && C_in > 0 && C_out > 0 && Ho > 0 && Wo > 0 &&
                        kH > 0 && kW > 0 && stride[0] == kH &&
                        stride[1] == kW && padding[0] == 0 && padding[1] == 0 &&
                        dilation[0] == 1 && dilation[1] == 1 && H == Ho * kH &&
                        W == Wo * kW;
      bool layout_match = w_st[3] == 1 && w_st[2] == kW && w_st[1] == kH * kW &&
                          w_st[0] == K && b_st[0] == 1 && out_st[3] == 1 &&
                          out_st[2] == Wo && out_st[1] == P &&
                          out_st[0] == N * P;

      if (conv_match && layout_match &&
          std::getenv("R14_NATIVE_CONV") == nullptr) {
        void* d_lhs = nullptr;
        size_t bytes = static_cast<size_t>(B) * P * K * 2;
        if (cudaMallocAsync(&d_lhs, bytes, cuda_stream) != cudaSuccess) {
          throw std::runtime_error("R14-B cudaMallocAsync failed");
        }
        NineToothedStream nt_stream{cuda_stream};
        int nt_dtype = (metadata.out_type == DataType::kBFloat16) ? 9 : 8;

        uint64_t src_shape[6] = {
            static_cast<uint64_t>(B),  static_cast<uint64_t>(Ho),
            static_cast<uint64_t>(Wo), static_cast<uint64_t>(C_in),
            static_cast<uint64_t>(kH), static_cast<uint64_t>(kW)};
        int64_t src_strides[6] = {in_st[0], kH * in_st[2], kW * in_st[3],
                                  in_st[1], in_st[2],      in_st[3]};
        uint64_t dst_shape[6] = {
            static_cast<uint64_t>(B),  static_cast<uint64_t>(Ho),
            static_cast<uint64_t>(Wo), static_cast<uint64_t>(C_in),
            static_cast<uint64_t>(kH), static_cast<uint64_t>(kW)};
        int64_t dst_strides[6] = {P * K, Wo * K, K, kH * kW, kW, 1};
        NineToothedTensor src_nt{const_cast<void*>(input.data()), src_shape,
                                 src_strides};
        NineToothedTensor dst_nt{d_lhs, dst_shape, dst_strides};

        auto rc_pack =
            launch_nt_pack_patch_embed_r14(nt_stream, src_nt, dst_nt, nt_dtype);
        if (rc_pack != 0) {
          cudaFreeAsync(d_lhs, cuda_stream);
          throw std::runtime_error(
              "R14-B nt_pack_patch_embed_r14 launch failed");
        }

        uint64_t lhs_shape[3] = {static_cast<uint64_t>(B),
                                 static_cast<uint64_t>(P),
                                 static_cast<uint64_t>(K)};
        int64_t lhs_strides[3] = {P * K, K, 1};
        uint64_t rhs_shape[3] = {1, static_cast<uint64_t>(K),
                                 static_cast<uint64_t>(N)};
        int64_t rhs_strides[3] = {0, 1, K};
        uint64_t bias_shape[3] = {1, 1, static_cast<uint64_t>(N)};
        int64_t bias_strides[3] = {0, 0, 1};
        uint64_t out_shape[3] = {static_cast<uint64_t>(B),
                                 static_cast<uint64_t>(P),
                                 static_cast<uint64_t>(N)};
        int64_t out_strides[3] = {N * P, 1, P};

        NineToothedTensor lhs_nt{d_lhs, lhs_shape, lhs_strides};
        NineToothedTensor rhs_nt{const_cast<void*>(weight.data()), rhs_shape,
                                 rhs_strides};
        NineToothedTensor bias_nt{const_cast<void*>(bias->data()), bias_shape,
                                  bias_strides};
        NineToothedTensor out_nt{out.data(), out_shape, out_strides};

        auto rc_conv = launch_nt_gemm_conv2d_r14_verify(
            nt_stream, lhs_nt, rhs_nt, bias_nt, out_nt, nt_dtype);
        cudaFreeAsync(d_lhs, cuda_stream);
        if (rc_conv == 0) return;
        throw std::runtime_error(
            "R14-B nt_gemm_conv2d_r14_verify launch failed");
      }
    }
#endif

    int block_size = std::min(
        RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize(), 1024);
    dim3 block(
        std::min(static_cast<Tensor::Size>(block_size), metadata.output_size));
    dim3 grid(utils::CeilDiv(metadata.output_size, block.x));

    DispatchFunc<ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>,
                 List<128, 256, 512, 1024>>(
        {static_cast<int64_t>(metadata.out_type), block_size},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kBlockSize = ListGet<1>(list_tag);
          const T* bias_ptr = bias.has_value()
                                  ? reinterpret_cast<const T*>(bias->data())
                                  : nullptr;

          ConvKernel<Backend::kDeviceType, T, kBlockSize>
              <<<grid, block, 0, cuda_stream>>>(
                  reinterpret_cast<T*>(out.data()),
                  reinterpret_cast<const T*>(input.data()),
                  reinterpret_cast<const T*>(weight.data()), bias_ptr,
                  d_input_shape_, d_weight_shape_, d_out_shape_,
                  d_input_strides_, d_weight_strides_, d_out_strides_,
                  d_bias_strides_, d_padding_, d_stride_, d_dilation_,
                  metadata.output_size, metadata.spatial_ndim,
                  metadata.kernel_size, metadata.groups, metadata.has_bias);
        },
        "CudaConv::operator()");
  }

  void operator()(const Tensor input, const Tensor weight,
                  std::optional<Tensor> bias, const std::vector<int64_t> stride,
                  const std::vector<int64_t> padding,
                  const std::vector<int64_t> dilation,
                  const bool /*transposed*/,
                  const std::vector<int64_t> /*output_padding*/,
                  const int64_t groups, Tensor out) const {
    (*this)(input, weight, bias, stride, padding, dilation, groups, out);
  }

 private:
  void InitializeMetadata() {
    const auto& metadata = this->metadata_;
    size_t input_shape_size =
        metadata.input_shape.size() * sizeof(*d_input_shape_);
    size_t weight_shape_size =
        metadata.weight_shape.size() * sizeof(*d_weight_shape_);
    size_t out_shape_size = metadata.out_shape.size() * sizeof(*d_out_shape_);
    size_t input_strides_size =
        metadata.input_strides.size() * sizeof(*d_input_strides_);
    size_t weight_strides_size =
        metadata.weight_strides.size() * sizeof(*d_weight_strides_);
    size_t out_strides_size =
        metadata.out_strides.size() * sizeof(*d_out_strides_);
    size_t bias_strides_size = sizeof(*d_bias_strides_);
    size_t attrs_size = metadata.spatial_ndim * sizeof(*d_padding_);
    const size_t metadata_size = input_shape_size + weight_shape_size +
                                 out_shape_size + input_strides_size +
                                 weight_strides_size + out_strides_size +
                                 bias_strides_size + 3 * attrs_size;
    std::vector<std::byte> host_metadata(metadata_size);

    if (Backend::Malloc((void**)&d_metadata_, metadata_size) != 0 ||
        d_metadata_ == nullptr) {
      if (d_metadata_ != nullptr) {
        Backend::Free(d_metadata_);
        d_metadata_ = nullptr;
      }
      throw std::runtime_error("CudaConv failed to allocate device metadata");
    }

    size_t offset = 0;
    d_input_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + offset);
    std::memcpy(host_metadata.data() + offset, metadata.input_shape.data(),
                input_shape_size);
    offset += input_shape_size;

    d_weight_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + offset);
    std::memcpy(host_metadata.data() + offset, metadata.weight_shape.data(),
                weight_shape_size);
    offset += weight_shape_size;

    d_out_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + offset);
    std::memcpy(host_metadata.data() + offset, metadata.out_shape.data(),
                out_shape_size);
    offset += out_shape_size;

    d_input_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(host_metadata.data() + offset, metadata.input_strides.data(),
                input_strides_size);
    offset += input_strides_size;

    d_weight_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(host_metadata.data() + offset, metadata.weight_strides.data(),
                weight_strides_size);
    offset += weight_strides_size;

    d_out_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(host_metadata.data() + offset, metadata.out_strides.data(),
                out_strides_size);
    offset += out_strides_size;

    d_bias_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    Tensor::Stride bias_stride =
        metadata.has_bias ? metadata.bias_strides[0] : 0;
    std::memcpy(host_metadata.data() + offset, &bias_stride, bias_strides_size);
    offset += bias_strides_size;

    d_padding_ = reinterpret_cast<int64_t*>(d_metadata_ + offset);
    std::memcpy(host_metadata.data() + offset, metadata.padding.data(),
                attrs_size);
    offset += attrs_size;

    d_stride_ = reinterpret_cast<int64_t*>(d_metadata_ + offset);
    std::memcpy(host_metadata.data() + offset, metadata.stride.data(),
                attrs_size);
    offset += attrs_size;

    d_dilation_ = reinterpret_cast<int64_t*>(d_metadata_ + offset);
    std::memcpy(host_metadata.data() + offset, metadata.dilation.data(),
                attrs_size);

    if (Backend::Memcpy(d_metadata_, host_metadata.data(), metadata_size,
                        Backend::kMemcpyHostToDevice) != 0) {
      Backend::Free(d_metadata_);
      d_metadata_ = nullptr;
      throw std::runtime_error("CudaConv failed to upload device metadata");
    }
  }

  std::byte* d_metadata_{nullptr};

  Tensor::Size* d_input_shape_{nullptr};

  Tensor::Size* d_weight_shape_{nullptr};

  Tensor::Size* d_out_shape_{nullptr};

  Tensor::Stride* d_input_strides_{nullptr};

  Tensor::Stride* d_weight_strides_{nullptr};

  Tensor::Stride* d_out_strides_{nullptr};

  Tensor::Stride* d_bias_strides_{nullptr};

  int64_t* d_padding_{nullptr};

  int64_t* d_stride_{nullptr};

  int64_t* d_dilation_{nullptr};
};

}  // namespace infini::ops

#endif
