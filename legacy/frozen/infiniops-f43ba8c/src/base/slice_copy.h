#ifndef INFINI_OPS_BASE_SLICE_COPY_H_
#define INFINI_OPS_BASE_SLICE_COPY_H_

#include <optional>
#include "operator.h"

namespace infini::ops {

class SliceCopy : public Operator<SliceCopy> {
 public:
  SliceCopy(const Tensor input, const int64_t dim, const std::optional<int64_t> start, const std::optional<int64_t> end, const int64_t step, Tensor out)
      : input_shape_{input.shape()},
        input_strides_{input.strides()},
        input_type_{input.dtype()},
        out_shape_{out.shape()},
        out_strides_{out.strides()},
        out_type_{out.dtype()},
        dim_{dim},
        start_{start},
        end_{end},
        step_{step},
        device_index_{out.device().index()} {}

  virtual void operator()(const Tensor input, const int64_t dim, const std::optional<int64_t> start, const std::optional<int64_t> end, const int64_t step, Tensor out) const = 0;

 protected:
  Tensor::Shape input_shape_;

  Tensor::Strides input_strides_;

  DataType input_type_;

  Tensor::Shape out_shape_;

  Tensor::Strides out_strides_;

  DataType out_type_;

  int64_t dim_{};

  std::optional<int64_t> start_{};

  std::optional<int64_t> end_{};

  int64_t step_{};

  int device_index_{0};
};

}  // namespace infini::ops

#endif
