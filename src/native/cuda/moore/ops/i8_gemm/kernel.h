#ifndef INFINI_OPS_MOORE_I8_GEMM_KERNEL_H_
#define INFINI_OPS_MOORE_I8_GEMM_KERNEL_H_

#include <mudnn_xmma.h>

#include <climits>

#include "base/i8_gemm.h"
#include "native/cuda/moore/runtime_.h"

namespace infini::ops::moore_i8_gemm_detail {
void Epilogue(void* output, const int32_t* accumulator,
              const float* input_scale, const float* weight_scale,
              const void* bias, DataType dtype, size_t m, size_t n,
              int64_t bias_row_stride, int64_t bias_col_stride,
              musaStream_t stream);
inline void Check(musa::dnn::Status status) {
  if (status != musa::dnn::Status::SUCCESS)
    throw std::runtime_error("Moore I8Gemm muDNN error " +
                             std::to_string(int(status)));
}
}  // namespace infini::ops::moore_i8_gemm_detail

namespace infini::ops {
template <>
class Operator<I8Gemm, Device::Type::kMoore> : public I8Gemm {
 public:
  static bool supports(Tensor c, const Tensor a, const Tensor as,
                       const Tensor b, const Tensor bs,
                       const std::optional<Tensor> bias) {
    if (c.device().type() != Device::Type::kMoore || c.ndim() != 2 ||
        a.ndim() != 2 || b.ndim() != 2 || c.device() != a.device() ||
        c.device() != b.device() || c.device() != as.device() ||
        c.device() != bs.device() || a.dtype() != DataType::kInt8 ||
        b.dtype() != DataType::kInt8 || as.dtype() != DataType::kFloat32 ||
        bs.dtype() != DataType::kFloat32 ||
        (c.dtype() != DataType::kFloat16 && c.dtype() != DataType::kBFloat16 &&
         c.dtype() != DataType::kFloat32))
      return false;
    const auto m = c.size(0), n = c.size(1), k = a.size(1);
    return m <= INT_MAX && n > 0 && n <= INT_MAX && k > 0 &&
           k <= INT_MAX / 16384 && n % 8 == 0 && k % 8 == 0 &&
           a.shape() == Tensor::Shape{m, k} &&
           b.shape() == Tensor::Shape{k, n} && a.IsContiguous() &&
           b.stride(0) == 1 && b.stride(1) == int64_t(k) && c.IsContiguous() &&
           as.shape() == Tensor::Shape{m, 1} &&
           bs.shape() == Tensor::Shape{n, 1} && as.IsContiguous() &&
           bs.IsContiguous() &&
           (!bias ||
            (bias->device() == c.device() && bias->dtype() == c.dtype() &&
             bias->shape() == c.shape()));
  }
  Operator(Tensor c, const Tensor a, const Tensor as, const Tensor b,
           const Tensor bs, const std::optional<Tensor> bias)
      : I8Gemm(c, a, as, b, bs, bias),
        handle_(c.device().index()),
        use_run_lt_(c.dtype() == DataType::kBFloat16 &&
                    (!bias || (c.size(0) <= 16 && c.size(1) == 3072 &&
                               a.size(1) == 8192 && bias->stride(0) == 0 &&
                               bias->stride(1) == 1))),
        scratch_offset_(use_run_lt_ ? 0
                                    : (c.numel() * sizeof(int32_t) + 255) &
                                          ~size_t(255)) {
    using moore_i8_gemm_detail::Check;
    a_.SetType(musa::dnn::Tensor::Type::INT8);
    a_.SetAddr(a.data());
    a_.SetNdInfo({1, int64_t(a.size(0)), int64_t(a.size(1))});
    b_.SetType(musa::dnn::Tensor::Type::INT8);
    b_.SetAddr(b.data());
    b_.SetNdInfo({1, int64_t(b.size(1)), int64_t(b.size(0))});
    result_.SetType(use_run_lt_ ? musa::dnn::Tensor::Type::BFLOAT16
                                : musa::dnn::Tensor::Type::INT32);
    result_.SetAddr(c.data());
    result_.SetNdInfo({1, int64_t(c.size(0)), int64_t(c.size(1))});
    Check(gemm_.SetComputeMode(musa::dnn::BatchMatMul::ComputeMode::TENSOR));
    Check(gemm_.SetTranspose(false, true));
    gemm_.SetAlpha(1);
    gemm_.SetBeta(0);
    if (use_run_lt_) {
      // RunLt takes a vector, whereas I8Gemm accepts a full matrix.
      // Only a broadcast row can be represented without materialization.
      if (bias) {
        Check(gemm_.SetGamma(1));
        Check(bias_.SetType(musa::dnn::Tensor::Type::BFLOAT16));
        Check(bias_.SetNdInfo({int64_t(c.size(1))}));
      }
      input_scale_.SetType(musa::dnn::Tensor::Type::FLOAT);
      input_scale_.SetAddr(as.data());
      Check(input_scale_.SetNdInfo({int64_t(c.size(0)), 1}));
      weight_scale_.SetType(musa::dnn::Tensor::Type::FLOAT);
      weight_scale_.SetAddr(bs.data());
      Check(weight_scale_.SetNdInfo({int64_t(c.size(1)), 1}));
      Check(parameters_.SetScale(input_scale_, weight_scale_, empty_, empty_));
    }
    if (c.numel())
      Check(gemm_.GetWorkspaceSize(handle_, library_workspace_bytes_, result_,
                                   a_, b_, empty_, parameters_));
  }
  size_t workspace_size_in_bytes() const override {
    return scratch_offset_ + library_workspace_bytes_;
  }
  bool capture_safe() const override { return true; }
  void operator()(Tensor c, const Tensor a, const Tensor as, const Tensor b,
                  const Tensor bs,
                  const std::optional<Tensor> bias) const override {
    if (!c.numel()) return;
    if (workspace_size_in_bytes() &&
        (!workspace_ || workspace_size_in_bytes_ < workspace_size_in_bytes()))
      throw std::invalid_argument("Moore I8Gemm requires caller workspace");
    using moore_i8_gemm_detail::Check;
    const auto stream = static_cast<musaStream_t>(stream_);
    Check(handle_.SetStream(stream));
    a_.SetAddr(a.data());
    b_.SetAddr(b.data());
    const musa::dnn::MemoryMaintainer memory = [&](size_t bytes) {
      if (bytes > library_workspace_bytes_)
        throw std::runtime_error("Moore I8Gemm muDNN workspace exceeds query");
      return musa::dnn::MemoryHandler(
          scratch_offset_ ? static_cast<char*>(workspace_) + scratch_offset_
                          : workspace_,
          [](void*) {});
    };
    if (use_run_lt_) {
      result_.SetAddr(c.data());
      input_scale_.SetAddr(as.data());
      weight_scale_.SetAddr(bs.data());
      Check(parameters_.SetScale(input_scale_, weight_scale_, empty_, empty_));
      if (bias) Check(bias_.SetAddr(bias->data()));
      Check(gemm_.RunLt(handle_, result_, a_, b_, empty_, bias_, parameters_,
                        memory));
      return;
    }
    result_.SetAddr(workspace_);
    Check(gemm_.Run(handle_, result_, a_, b_, memory));
    moore_i8_gemm_detail::Epilogue(
        c.data(), static_cast<const int32_t*>(workspace_),
        static_cast<const float*>(as.data()),
        static_cast<const float*>(bs.data()), bias ? bias->data() : nullptr,
        c.dtype(), c.size(0), c.size(1), bias ? bias->stride(0) : 0,
        bias ? bias->stride(1) : 0, stream);
  }

 private:
  mutable musa::dnn::Handle handle_;
  mutable musa::dnn::Tensor a_, b_, result_, input_scale_, weight_scale_, bias_;
  musa::dnn::Tensor empty_;
  mutable musa::dnn::MatMulLtParam parameters_;
  musa::dnn::BatchMatMul gemm_;
  bool use_run_lt_;
  size_t scratch_offset_;
  size_t library_workspace_bytes_{0};
};
}  // namespace infini::ops
#endif
