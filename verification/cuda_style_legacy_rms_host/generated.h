#pragma once
#include <base/rms_norm.h>
namespace infini::ops {
class Add : public Operator<Add> {
public:
  Add(Tensor, Tensor, double, Tensor) {}
  virtual void operator()(Tensor, Tensor, double, Tensor) const = 0;
protected:
  Tensor::Strides input_strides_, other_strides_;
  bool is_input_contiguous_=false, is_other_contiguous_=false;
};
}
