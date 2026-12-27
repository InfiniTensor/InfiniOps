#ifndef INFINI_OPS_BASE_COPY_BATCH_H_
#define INFINI_OPS_BASE_COPY_BATCH_H_

#include "operator.h"

namespace infini::ops {
// Independent copies between contiguous tensors of matching shape and dtype.
class CopyBatch : public Operator<CopyBatch> {
 public:
  CopyBatch(const std::vector<Tensor> inputs, std::vector<Tensor> outputs) {
    assert(inputs.size() == outputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
      assert(inputs[i].shape() == outputs[i].shape());
      assert(inputs[i].dtype() == outputs[i].dtype());
      assert(inputs[i].IsContiguous() && outputs[i].IsContiguous());
      assert(inputs[i].device() == outputs[i].device());
      assert(inputs[i].device() == inputs.front().device());
    }
  }
  virtual void operator()(const std::vector<Tensor> inputs,
                          std::vector<Tensor> outputs) const = 0;
  // Copy input rows to device-selected output rows; negative indices skip
  // writes.
  CopyBatch(const std::vector<Tensor> inputs, const Tensor indices,
            std::vector<Tensor> outputs) {
    assert(indices.ndim() == 1 && indices.dtype() == DataType::kInt64 &&
           indices.IsContiguous());
    assert(inputs.size() == outputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
      assert(inputs[i].ndim() == 2 && outputs[i].ndim() == 2);
      assert(inputs[i].size(0) == indices.numel() &&
             inputs[i].size(1) == outputs[i].size(1));
      assert(inputs[i].dtype() == outputs[i].dtype());
      assert(inputs[i].IsContiguous() && outputs[i].IsContiguous());
      assert(inputs[i].device() == indices.device() &&
             outputs[i].device() == indices.device());
    }
  }
  virtual void operator()(const std::vector<Tensor> inputs,
                          const Tensor indices,
                          std::vector<Tensor> outputs) const = 0;
};
}  // namespace infini::ops
#endif
