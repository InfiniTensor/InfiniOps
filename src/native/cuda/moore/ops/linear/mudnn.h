#ifndef INFINI_OPS_MOORE_LINEAR_MUDNN_H_
#define INFINI_OPS_MOORE_LINEAR_MUDNN_H_

#include <mudnncxx/mudnn.h>

#include "base/linear.h"

namespace infini::ops {

template <>
class Operator<Linear, Device::Type::kMoore, 3> : public Linear {
 public:
  static bool supports(Tensor input, Tensor weight, std::optional<Tensor> bias,
                       Tensor out) {
    if (!bias || input.ndim() == 0 || weight.ndim() != 2 ||
        input.dtype() != DataType::kBFloat16 || !input.IsContiguous() ||
        weight.size(1) != input.size(-1) || !input.numel() || !weight.numel())
      return false;
    if (out.ndim() != input.ndim() || out.size(-1) != weight.size(0))
      return false;
    for (const Tensor& t : {weight, *bias, out}) {
      if (t.device() != input.device() || t.dtype() != input.dtype() ||
          !t.IsContiguous())
        return false;
    }
    return std::equal(input.shape().begin(), input.shape().end() - 1,
                      out.shape().begin()) &&
           bias->shape() == Tensor::Shape{weight.size(0)};
  }

  Operator(Tensor input, Tensor weight, std::optional<Tensor> bias, Tensor out)
      : Linear(input, weight, bias, out), handle_(input.device().index()) {
    const int64_t m = rows_, k = weight.size(1), n = weight.size(0);
    Describe(a_, {m, k});
    Describe(b_, {n, k});
    Describe(c_, {m, n});
    Describe(bias_, {n});
    Check(matmul_.SetTranspose(false, true));
    Check(matmul_.SetAlpha(1.0));
    Check(matmul_.SetBeta(0.0));
    Check(matmul_.SetGamma(1.0));
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor input, Tensor weight, std::optional<Tensor> bias,
                  Tensor out) const override {
    Check(handle_.SetStream(static_cast<musaStream_t>(stream_)));
    Check(a_.SetAddr(input.data()));
    Check(b_.SetAddr(weight.data()));
    Check(c_.SetAddr(out.data()));
    Check(bias_.SetAddr(bias->data()));
    Check(matmul_.RunWithBiasAdd(handle_, c_, a_, b_, bias_));
  }

 private:
  static void Check(musa::dnn::Status status) {
    if (status != musa::dnn::Status::SUCCESS)
      throw std::runtime_error("muDNN Linear failed with status " +
                               std::to_string(static_cast<int>(status)));
  }

  static void Describe(musa::dnn::Tensor& t,
                       std::initializer_list<int64_t> shape) {
    Check(t.SetType(musa::dnn::Tensor::Type::BFLOAT16));
    Check(t.SetNdInfo(shape));
  }

  mutable musa::dnn::Handle handle_;
  musa::dnn::MatMul matmul_;
  mutable musa::dnn::Tensor a_, b_, c_, bias_;
};

}  // namespace infini::ops

#endif
