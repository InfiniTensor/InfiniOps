#ifndef INFINI_OPS_NINETOOTHED_ADD_H_
#define INFINI_OPS_NINETOOTHED_ADD_H_

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>

#include "add/infini_ops_ninetoothed_add.h"
#include "base/add.h"
#include "data_type.h"
#include "ninetoothed/tensor.h"

namespace infini::ops {

template <>
class Operator<Add, Device::Type::kNvidia, 9> : public Add {
 public:
  using Add::Add;
  using Add::operator();

  static bool supports(const Tensor input, const Tensor other,
                       const double alpha, Tensor out) {
    if (alpha != 1.0 || out.numel() < 65536 || out.ndim() == 0) {
      return false;
    }
    if (!out.IsContiguous() || out.HasBroadcastDim()) {
      return false;
    }
    const DataType dtype = out.dtype();
    if (dtype != DataType::kFloat16 && dtype != DataType::kBFloat16) {
      return false;
    }
    if (input.dtype() != dtype || other.dtype() != dtype) {
      return false;
    }
    if (input.ndim() > out.ndim() || other.ndim() > out.ndim()) {
      return false;
    }
    const bool in_contig = input.shape() == out.shape() && input.IsContiguous();
    const bool ot_contig = other.shape() == out.shape() && other.IsContiguous();
    if (in_contig && ot_contig) {
      // Route 1D flat tensors to slot-0 vectorized CUDA Add (0.88x on v1).
      return out.ndim() >= 2;
    }
    const auto out_strides_view = out.strides();
    const auto out_shape_view = out.shape();
    const Tensor::Strides out_strides(out_strides_view.begin(),
                                      out_strides_view.end());
    const Tensor::Shape out_shape(out_shape_view.begin(), out_shape_view.end());
    int64_t m = 0;
    int64_t n = 0;
    if (in_contig) {
      return MatchSuffixBroadcast(other, out_shape, out_strides, m, n);
    }
    if (ot_contig) {
      return MatchSuffixBroadcast(input, out_shape, out_strides, m, n);
    }
    return false;
  }

  static bool supports(const Tensor input, const Tensor other, Tensor out) {
    return supports(input, other, 1.0, out);
  }

  void operator()(const Tensor input, const Tensor other, const double alpha,
                  Tensor out) const override {
    assert(alpha == 1.0 &&
           "NineToothed `Add` currently supports only alpha == 1.0");
    const int dtype_index = ninetoothed::DataTypeIndex(out_type_);
    assert(dtype_index >= 0 &&
           "NineToothed `Add` supports only float16 and bfloat16");

    int64_t nt_m = 1;
    int64_t nt_n = static_cast<int64_t>(output_size_);
    bool swap_xy = false;
    if (!(is_input_contiguous_ && is_other_contiguous_)) {
      if (is_input_contiguous_) {
        const bool ok = MatchSuffixBroadcastStrides(other_strides_, out_shape_,
                                                    out_strides_, nt_m, nt_n);
        assert(ok && "NineToothed `Add` broadcast layout mismatch");
      } else {
        swap_xy = true;
        const bool ok = MatchSuffixBroadcastStrides(input_strides_, out_shape_,
                                                    out_strides_, nt_m, nt_n);
        assert(ok && "NineToothed `Add` broadcast layout mismatch");
      }
    }

    const void* x_ptr = swap_xy ? other.data() : input.data();
    const void* y_ptr = swap_xy ? input.data() : other.data();
    uint64_t shape[2] = {static_cast<uint64_t>(nt_m),
                         static_cast<uint64_t>(nt_n)};
    const int64_t row_stride = (nt_m == 1) ? 0 : nt_n;
    int64_t x_strides[2] = {row_stride, 1};
    int64_t y_strides[2] = {0, 1};
    int64_t o_strides[2] = {row_stride, 1};

    ninetoothed::Tensor nt_x(const_cast<void*>(x_ptr), shape, x_strides);
    ninetoothed::Tensor nt_y(const_cast<void*>(y_ptr), shape, y_strides);
    ninetoothed::Tensor nt_o(out.data(), shape, o_strides);

    const auto result = launch_infini_ops_ninetoothed_add(
        static_cast<NineToothedStream>(stream_), nt_x, nt_y, nt_o, dtype_index);
    assert(result == 0 && "NineToothed `Add` launch failed");
  }

 private:
  static bool MatchSuffixBroadcastStrides(const Tensor::Strides& b_strides,
                                          const Tensor::Shape& out_shape,
                                          const Tensor::Strides& out_strides,
                                          int64_t& out_m, int64_t& out_n) {
    const std::size_t ndim = out_shape.size();
    if (ndim == 0 || b_strides.size() != ndim) {
      return false;
    }
    std::size_t split = 0;
    while (split < ndim && b_strides[split] == 0) {
      ++split;
    }
    if (split == ndim) {
      return false;
    }
    for (std::size_t d = split; d < ndim; ++d) {
      if (out_shape[d] != 1 && b_strides[d] != out_strides[d]) {
        return false;
      }
    }
    int64_t m = 1;
    for (std::size_t d = 0; d < split; ++d) {
      m *= static_cast<int64_t>(out_shape[d]);
    }
    int64_t n = 1;
    for (std::size_t d = split; d < ndim; ++d) {
      n *= static_cast<int64_t>(out_shape[d]);
    }
    if (m <= 1) {
      return false;
    }
    out_m = m;
    out_n = n;
    return true;
  }

  static bool MatchSuffixBroadcast(const Tensor b,
                                   const Tensor::Shape& out_shape,
                                   const Tensor::Strides& out_strides,
                                   int64_t& out_m, int64_t& out_n) {
    const std::size_t ndim = out_shape.size();
    if (b.ndim() > ndim) {
      return false;
    }
    Tensor::Strides b_strides(ndim, 0);
    const std::size_t offset = ndim - b.ndim();
    for (std::size_t i = 0; i < b.ndim(); ++i) {
      const std::size_t od = i + offset;
      if (b.size(i) != 1 && b.size(i) != out_shape[od]) {
        return false;
      }
      b_strides[od] = (b.size(i) == 1) ? 0 : b.stride(i);
    }
    return MatchSuffixBroadcastStrides(b_strides, out_shape, out_strides, out_m,
                                       out_n);
  }
};

}  // namespace infini::ops

#endif
