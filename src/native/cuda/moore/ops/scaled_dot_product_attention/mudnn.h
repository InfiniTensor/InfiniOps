#ifndef INFINI_OPS_MOORE_SCALED_DOT_PRODUCT_ATTENTION_KERNEL_H_
#define INFINI_OPS_MOORE_SCALED_DOT_PRODUCT_ATTENTION_KERNEL_H_

#include <mudnncxx/mudnn.h>

#include <array>
#include <climits>

#include "base/scaled_dot_product_attention.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/moore/runtime_.h"

namespace infini::ops {

template <>
class Operator<ScaledDotProductAttention, Device::Type::kMoore, 3>
    : public ScaledDotProductAttention {
 public:
  using ScaledDotProductAttention::operator();

  static bool supports(Tensor q, Tensor k, Tensor v,
                       const std::optional<Tensor>& mask, double dropout,
                       bool causal, const std::optional<double>&, bool gqa,
                       Tensor out) {
    if (mask || dropout != 0.0 || !causal || gqa || q.ndim() != 4 ||
        q.numel() == 0 || q.size(3) > 128 || q.size(1) > INT_MAX / q.size(3) ||
        q.size(2) > INT_MAX ||
        (q.dtype() != DataType::kBFloat16 && q.dtype() != DataType::kFloat16))
      return false;
    for (const auto& t : {q, k, v, out}) {
      if (t.device() != q.device() || t.shape() != q.shape() ||
          t.dtype() != q.dtype() || t.stride(-1) != 1 || t.HasBroadcastDim())
        return false;
    }
    return true;
  }

  Operator(Tensor q, Tensor k, Tensor v, const std::optional<Tensor> mask,
           double dropout, bool causal, const std::optional<double> scale,
           bool gqa, Tensor out)
      : ScaledDotProductAttention(q, k, v, mask, dropout, causal, scale, gqa,
                                  out),
        handle_(q.device().index()) {
    const auto type = q.dtype() == DataType::kBFloat16
                          ? musa::dnn::Tensor::Type::BFLOAT16
                          : musa::dnn::Tensor::Type::HALF;
    Describe(query_, q, type);
    Describe(key_, k, type);
    Describe(value_, v, type);
    Describe(out_, out, type);
    Check(lse_.SetType(musa::dnn::Tensor::Type::FLOAT));
    Check(lse_.SetNdInfo(
        {int64_t(q.size(0)), int64_t(q.size(1)), int64_t(q.size(2))}));
    Check(lse_.SetAddr(
        lse_buffer_.Allocate(q.numel() / q.size(3) * sizeof(float))));
    Check(attention_.SetCausal(causal));
    Check(attention_.SetHeadsNum(q.size(1)));
    Check(attention_.SetEmbedDim(q.size(1) * q.size(3)));
    if (scale) Check(attention_.SetScale(*scale));
  }

  void operator()(Tensor q, Tensor k, Tensor v, std::optional<Tensor>, double,
                  bool, std::optional<double>, bool,
                  Tensor out) const override {
    Check(handle_.SetStream(static_cast<musaStream_t>(stream_)));
    Check(query_.SetAddr(q.data()));
    Check(key_.SetAddr(k.data()));
    Check(value_.SetAddr(v.data()));
    Check(out_.SetAddr(out.data()));
    musa::dnn::Tensor mask, dropout;
    Check(attention_.RunFlash(handle_, out_, lse_, query_, key_, value_, mask,
                              dropout));
  }

 private:
  static void Check(musa::dnn::Status status) {
    if (status != musa::dnn::Status::SUCCESS)
      throw std::runtime_error("muDNN RunFlash failed with status " +
                               std::to_string(static_cast<int>(status)));
  }

  static void Describe(musa::dnn::Tensor& descriptor, Tensor tensor,
                       musa::dnn::Tensor::Type type) {
    const std::array<int64_t, 4> shape{
        int64_t(tensor.size(0)), int64_t(tensor.size(1)),
        int64_t(tensor.size(2)), int64_t(tensor.size(3))};
    Check(descriptor.SetType(type));
    Check(descriptor.SetNdInfo(4, shape.data(), tensor.strides().data()));
  }

  mutable musa::dnn::Handle handle_;
  musa::dnn::ScaledDotProductAttention attention_;
  mutable musa::dnn::Tensor query_, key_, value_, out_, lse_;
  CudaDeviceBuffer<Runtime<Device::Type::kMoore>> lse_buffer_;
};

}  // namespace infini::ops

#endif
