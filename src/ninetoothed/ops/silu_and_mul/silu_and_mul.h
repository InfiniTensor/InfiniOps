#ifndef INFINI_OPS_NINETOOTHED_SILU_AND_MUL_H_
#define INFINI_OPS_NINETOOTHED_SILU_AND_MUL_H_

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "base/silu_and_mul.h"
#include "data_type.h"
#include "ninetoothed/tensor.h"
#include "silu_and_mul/infini_ops_ninetoothed_silu_and_mul.h"

namespace infini::ops {

template <>
class Operator<SiluAndMul, Device::Type::kNvidia, 9> : public SiluAndMul {
 public:
  using SiluAndMul::SiluAndMul;
  using SiluAndMul::operator();

  static bool supports(const Tensor input, Tensor out) {
    const std::size_t ndim = out.ndim();
    if (ndim < 2 || out.numel() == 0) {
      return false;
    }
    if (input.ndim() != ndim || input.dtype() != out.dtype()) {
      return false;
    }
    if (ninetoothed::DataTypeIndex(out.dtype()) < 0) {
      return false;
    }
    if (input.HasBroadcastDim() || out.HasBroadcastDim()) {
      return false;
    }
    // Route contiguous BF16 to slot-0 packed-BF16 CUDA fast path.
    if (out.dtype() == DataType::kBFloat16 && input.IsContiguous() &&
        out.IsContiguous()) {
      return false;
    }
    const auto hidden_size = out.size(ndim - 1);
    if (hidden_size == 0 || input.size(ndim - 1) != 2 * hidden_size) {
      return false;
    }
    for (std::size_t i = 0; i + 1 < ndim; ++i) {
      if (input.size(i) != out.size(i)) {
        return false;
      }
    }
    return IsCollapsible2DRowLayout(input, 2 * hidden_size) &&
           IsCollapsible2DRowLayout(out, hidden_size);
  }

  void operator()(const Tensor input, Tensor out) const override {
    const int dtype_index = ninetoothed::DataTypeIndex(out_type_);
    assert(dtype_index >= 0 &&
           "NineToothed `SiluAndMul` supports only float16, bfloat16, float32");

    const uint64_t m = static_cast<uint64_t>(output_size_ / hidden_size_);
    const uint64_t h = static_cast<uint64_t>(hidden_size_);
    const int64_t in_row_stride =
        static_cast<int64_t>(input_strides_[ndim_ - 2]);
    const int64_t out_row_stride =
        static_cast<int64_t>(out_strides_[ndim_ - 2]);
    const std::size_t elem_bytes = (out_type_ == DataType::kFloat32) ? 4 : 2;

    const auto* gate_bytes = static_cast<const std::uint8_t*>(input.data());
    const auto* up_bytes = gate_bytes + hidden_size_ * elem_bytes;

    uint64_t shape[2] = {m, h};
    int64_t in_strides[2] = {in_row_stride, 1};
    int64_t out_strides[2] = {out_row_stride, 1};

    ninetoothed::Tensor nt_gate(const_cast<std::uint8_t*>(gate_bytes), shape,
                                in_strides);
    ninetoothed::Tensor nt_up(const_cast<std::uint8_t*>(up_bytes), shape,
                              in_strides);
    ninetoothed::Tensor nt_out(out.data(), shape, out_strides);

    const auto result = launch_infini_ops_ninetoothed_silu_and_mul(
        static_cast<NineToothedStream>(stream_), nt_gate, nt_up, nt_out,
        dtype_index);
    if (result != 0) {
      std::abort();
    }
  }

 private:
  static bool IsCollapsible2DRowLayout(const Tensor t,
                                       const Tensor::Size min_row_stride) {
    const std::size_t ndim = t.ndim();
    if (ndim < 2 || t.stride(ndim - 1) != 1) {
      return false;
    }
    if (t.stride(ndim - 2) < static_cast<Tensor::Stride>(min_row_stride)) {
      return false;
    }
    for (std::size_t d = 0; d + 2 < ndim; ++d) {
      const auto expected =
          static_cast<Tensor::Stride>(t.size(d + 1)) * t.stride(d + 1);
      if (t.stride(d) != expected) {
        return false;
      }
    }
    return true;
  }
};

}  // namespace infini::ops

#endif
