#pragma once
#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/ops/silu_and_mul/buffer.cuh"
#include "native/cuda/hygon/ops/silu_and_mul/fastbits.cuh"
#include "native/cuda/hygon/ops/silu_and_mul/rows.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "native/cuda/ops/silu_and_mul/kernel.h"
namespace infini::ops {
template <>
class Operator<SiluAndMul, Device::Type::kHygon>
    : public CudaSiluAndMul<Runtime<Device::Type::kHygon>> {
 public:
  bool capture_safe() const override { return true; }

  using CudaSiluAndMul<Runtime<Device::Type::kHygon>>::CudaSiluAndMul;
  void operator()(const Tensor input, Tensor out) const override {
    if (!output_size_) return;
    if (is_input_contiguous_ && is_out_contiguous_ && hidden_size_ > 0 &&
        hidden_size_ <= UINT32_MAX / 2 &&
        output_size_ / hidden_size_ <= 65535 &&
        (out_type_ == DataType::kFloat16 || out_type_ == DataType::kBFloat16 ||
         out_type_ == DataType::kFloat32)) {
      auto launch = [&](auto* type) {
        using T = std::remove_pointer_t<decltype(type)>;
        if (out_type_ == DataType::kBFloat16 && hidden_size_ == 3072 &&
            output_size_ / hidden_size_ <= 32) {
          hygon_silu_buffer::Rows<>
              <<<dim3((hidden_size_ + 127) / 128, output_size_ / hidden_size_),
                 128, 0, static_cast<cudaStream_t>(stream_)>>>(
                  static_cast<__nv_bfloat16*>(out.data()),
                  static_cast<const __nv_bfloat16*>(input.data()), hidden_size_,
                  output_size_ / hidden_size_);
          return;
        }
        hygon_silu_contiguous::Rows<T>
            <<<dim3((hidden_size_ + 255) / 256, output_size_ / hidden_size_),
               256, 0, static_cast<cudaStream_t>(stream_)>>>(
                static_cast<T*>(out.data()),
                static_cast<const T*>(input.data()), hidden_size_);
      };
      if (out_type_ == DataType::kFloat16)
        launch(static_cast<half*>(nullptr));
      else if (out_type_ == DataType::kBFloat16)
        launch(static_cast<__nv_bfloat16*>(nullptr));
      else
        launch(static_cast<float*>(nullptr));
      if (cudaGetLastError() != cudaSuccess)
        throw std::runtime_error("Hygon contiguous SiLU launch failed");
      return;
    }
    CudaSiluAndMul<Runtime<Device::Type::kHygon>>::operator()(input, out);
  }
};
}  // namespace infini::ops
