#ifndef INFINI_OPS_TORCH_SPLIT_H_
#define INFINI_OPS_TORCH_SPLIT_H_

#include "base/split.h"

namespace infini::ops {

template <Device::Type kDev>
class Operator<Split, kDev, 1> : public Split {
 public:
  Operator(const Tensor input, const int64_t split_size, const int64_t dim,
           std::vector<Tensor> outs);

  Operator(const Tensor input, std::vector<int64_t> split_sizes,
           const int64_t dim, std::vector<Tensor> outs);

  void operator()(const Tensor input, const int64_t split_size,
                  const int64_t dim, std::vector<Tensor> outs) const override;

  void operator()(const Tensor input, std::vector<int64_t> split_sizes,
                  const int64_t dim, std::vector<Tensor> outs) const override;

 private:
  void CopyParts(const Tensor& input, std::vector<Tensor>& outs) const;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_TORCH_SPLIT_H_
