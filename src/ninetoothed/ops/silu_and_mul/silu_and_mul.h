#ifndef INFINI_OPS_NINETOOTHED_SILU_AND_MUL_H_
#define INFINI_OPS_NINETOOTHED_SILU_AND_MUL_H_

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <vector>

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

  static bool supports(const Tensor input, const Tensor out) {
    if (input.ndim() < 2 || input.ndim() > 4) {
      return false;
    }
    if (out.size(-1) == 0 || input.size(-1) != 2 * out.size(-1)) {
      return false;
    }
    for (Tensor::Size i = 0; i + 1 < input.ndim(); ++i) {
      if (input.size(i) != out.size(i)) {
        return false;
      }
    }
    if (input.dtype() != out.dtype()) {
      return false;
    }
    // The wrapper slices gate/up with a pointer offset, so the last dimension
    // must be laid out with unit stride.
    if (input.stride(-1) != 1) {
      return false;
    }
    return ninetoothed::DataTypeIndex(input.dtype()) >= 0;
  }

  void operator()(const Tensor input, Tensor out) const override {
    if (input.numel() == 0) {
      return;
    }
    assert(input.ndim() == out.ndim() &&
           "NineToothed `SiluAndMul` requires input and output ranks to "
           "match");
    assert(input.dtype() == out.dtype() &&
           "NineToothed `SiluAndMul` requires input and output dtypes to "
           "match");
    assert(input.size(-1) == 2 * out.size(-1) &&
           "NineToothed `SiluAndMul` requires the input last dimension to be "
           "twice the output last dimension");
    for (Tensor::Size i = 0; i + 1 < input.ndim(); ++i) {
      assert(input.size(i) == out.size(i) &&
             "NineToothed `SiluAndMul` requires matching leading dimensions");
    }
    assert((input.ndim() == 2 || input.ndim() == 3 || input.ndim() == 4) &&
           "NineToothed `SiluAndMul` currently supports rank-2, rank-3, and "
           "rank-4 tensors");

    const int dtype_index = ninetoothed::DataTypeIndex(input.dtype());
    assert(dtype_index >= 0 &&
           "NineToothed `SiluAndMul` supports only float16, bfloat16, and "
           "float32");

    const Tensor::Size hidden_size = out.size(-1);
    std::vector<std::uint64_t> view_sizes(input.ndim());
    std::vector<std::int64_t> input_strides(input.ndim());
    std::vector<std::int64_t> out_strides(input.ndim());
    for (Tensor::Size i = 0; i < input.ndim(); ++i) {
      view_sizes[i] = static_cast<std::uint64_t>(out.size(i));
      input_strides[i] = static_cast<std::int64_t>(input.stride(i));
      out_strides[i] = static_cast<std::int64_t>(out.stride(i));
    }

    // NOTE(verify-on-gpu): `gate` and `up` are two views into the [..., 2H]
    // input: the first H columns of each row are `gate`, the last H are `up`.
    // Pointer offsets in elements are converted to bytes with the input
    // element size; the view strides are the input strides, so the kernel
    // sees the same row pitch as the original [..., 2H] tensor.
    // The pointer arguments are passed as prvalues so the scalar `T&`
    // constructor of `ninetoothed::Tensor` does not capture them.
    auto* base = static_cast<std::byte*>(const_cast<void*>(input.data()));
    // Gate/up are split along the last (unit-stride) dimension, so the byte
    // offset is hidden_size * stride(-1) * element_size; supports() rejects a
    // non-unit last stride.
    const auto offset = static_cast<std::ptrdiff_t>(hidden_size) *
                        static_cast<std::ptrdiff_t>(input.stride(-1)) *
                        static_cast<std::ptrdiff_t>(input.element_size());

    ninetoothed::Tensor gate_tensor(static_cast<void*>(base), view_sizes.data(),
                                    input_strides.data());
    ninetoothed::Tensor up_tensor(static_cast<void*>(base + offset),
                                  view_sizes.data(), input_strides.data());
    ninetoothed::Tensor out_tensor(static_cast<void*>(out.data()),
                                   view_sizes.data(), out_strides.data());

    // NOTE(verify-on-gpu): public tensor order mirrors `silu_and_mul/build.py`
    // (gate, up, output); the trailing runtime arguments mirror the non-meta
    // configuration entries (ndim, dtype).
    NineToothedResult result = launch_infini_ops_ninetoothed_silu_and_mul(
        static_cast<NineToothedStream>(stream_), gate_tensor, up_tensor,
        out_tensor, static_cast<int>(input.ndim()), dtype_index);

    assert(result == 0 && "NineToothed `SiluAndMul` launch failed");
  }
};

}  // namespace infini::ops

#endif
