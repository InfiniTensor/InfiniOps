#ifndef INFINI_OPS_BASE_GROUPED_RMS_NORM_H_
#define INFINI_OPS_BASE_GROUPED_RMS_NORM_H_

#include <cassert>
#include <cstddef>

#include "data_type.h"
#include "operator.h"
namespace infini::ops {

// Grouped RMS normalization over the last dimension.
// Each group of group_size elements is normalized independently.
// The weight has the same total size as the input's last dimension.
// Output = (x * rsqrt(mean(x^2) + eps)) * weight
// Weight semantics: the caller must pre-offset Qwen4 (1+w) weights
// to standard RMSNorm w' = 1 + w before calling this operator.
class GroupedRmsNorm : public Operator<GroupedRmsNorm> {
 public:
  GroupedRmsNorm(const Tensor input, const Tensor weight, Tensor out,
                 double eps, size_t group_size)
      : ndim_{out.ndim()},
        output_size_{out.numel()},
        normalized_size_{out.shape().back()},
        group_size_{group_size},
        eps_{eps},
        input_type_{input.dtype()},
        weight_type_{weight.dtype()},
        out_type_{out.dtype()},
        input_shape_{input.shape()},
        out_shape_{out.shape()},
        input_strides_{input.strides()},
        out_strides_{out.strides()},
        is_input_contiguous_{input.IsContiguous()},
        is_out_contiguous_{out.IsContiguous()} {
    assert(input.shape() == out.shape() &&
           "GroupedRmsNorm requires matching input/output shapes");
    assert(weight.ndim() == 1 && weight.numel() == normalized_size_ &&
           "GroupedRmsNorm weight must be 1D matching last dim");
    assert(normalized_size_ % group_size == 0 &&
           "last dimension must be divisible by group_size");
    assert(input_type_ == out_type_ &&
           "GroupedRmsNorm requires matching input/output dtypes");
    assert((input_type_ == DataType::kFloat16 ||
            input_type_ == DataType::kBFloat16 ||
            input_type_ == DataType::kFloat32) &&
           "GroupedRmsNorm supports float16, bfloat16, and float32 only");
  }

  virtual void operator()(const Tensor input, const Tensor weight, Tensor out,
                          double eps, size_t group_size) const = 0;

 protected:
  Tensor::Size ndim_{0};
  Tensor::Size output_size_{0};
  Tensor::Size normalized_size_{0};
  Tensor::Size group_size_{0};
  double eps_{1e-6};
  DataType input_type_;
  DataType weight_type_;
  DataType out_type_;
  Tensor::Shape input_shape_;
  Tensor::Shape out_shape_;
  Tensor::Strides input_strides_;
  Tensor::Strides out_strides_;
  bool is_input_contiguous_{false};
  bool is_out_contiguous_{false};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_GROUPED_RMS_NORM_H_
