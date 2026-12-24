#ifndef INFINI_OPS_ASCEND_HC_COMBINE_WEIGHTED_RMS_NORM_KERNEL_H_
#define INFINI_OPS_ASCEND_HC_COMBINE_WEIGHTED_RMS_NORM_KERNEL_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "acl/acl.h"
#ifdef INFINI_HAS_CUSTOM_KERNELS
#include "aclrtlaunch_qwen4_hc_combine_rmsnorm_bf16.h"
#endif
#include "native/ascend/qwen4_aclnn_utils_.h"
#include "base/hc_combine_weighted_rms_norm.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/qwen4_host_utils_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<HcCombineWeightedRmsNorm, Device::Type::kAscend>
    : public HcCombineWeightedRmsNorm {
 public:
  Operator(const Tensor hyper_input, const Tensor block_output,
           const Tensor injection_weight, const Tensor weight,
           size_t hidden_size, size_t hc_count, double eps, Tensor combined,
           Tensor normed)
      : HcCombineWeightedRmsNorm(hyper_input, block_output, injection_weight,
                                 weight, hidden_size, hc_count, eps, combined,
                                 normed), device_path_(hyper_input.dtype() == DataType::kBFloat16 ||
                                                       hyper_input.dtype() == DataType::kFloat16 ||
                                                       hyper_input.dtype() == DataType::kFloat32) {}

  bool capture_safe() const override { return device_path_; }

 private:
  bool device_path_;

 public:
  void operator()(const Tensor hyper_input, const Tensor block_output,
                  const Tensor injection_weight, const Tensor weight,
                  size_t hidden_size, size_t hc_count, double eps,
                  Tensor combined, Tensor normed) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    const size_t hc_h = hc_count * hidden_size;
    const size_t rows = hyper_input.numel() / hc_h;
    if (rows == 0) return;

#ifdef INFINI_HAS_CUSTOM_KERNELS
    if (hc_count == 4 && hidden_size == 2048 &&
        hyper_input.dtype() == DataType::kBFloat16 &&
        block_output.dtype() == DataType::kBFloat16 &&
        injection_weight.dtype() == DataType::kBFloat16 &&
        weight.dtype() == DataType::kBFloat16 && weight.numel() == hc_h &&
        combined.dtype() == DataType::kBFloat16 && normed.dtype() == DataType::kBFloat16 &&
        hyper_input.IsContiguous() && block_output.IsContiguous() &&
        injection_weight.IsContiguous() && weight.IsContiguous() &&
        combined.IsContiguous() && normed.IsContiguous()) {
      ascend::CheckAcl(aclrtlaunch_qwen4_hc_combine_rmsnorm_bf16(
          static_cast<uint32_t>(std::min<size_t>(40, rows * hc_count)), stream, const_cast<void*>(hyper_input.data()),
          const_cast<void*>(block_output.data()), const_cast<void*>(injection_weight.data()),
          const_cast<void*>(weight.data()), combined.data(), normed.data(),
          rows, hidden_size, hc_count, static_cast<float>(eps), 1, 1, 0, 0),
          "qwen4_hc_combine_rmsnorm_bf16 decode");
      return;
    }
#endif

    if (hyper_input.dtype() == DataType::kBFloat16 ||
        hyper_input.dtype() == DataType::kFloat16 ||
        hyper_input.dtype() == DataType::kFloat32) {
      using namespace ascend::qwen4;
      const int64_t n = rows, g = hc_count, h = hidden_size;
      const auto adt = ascend::ToAclDtype(hyper_input.dtype());
      const size_t bytes = Align256(rows * hc_h * sizeof(float));
      auto* mem = static_cast<uint8_t*>(ascend::GetWorkspacePool().Ensure(
          stream, 4 * bytes + Align256(rows * hc_count * sizeof(float)),
          "hc_combine_norm").buf);
      auto fp = [&](const Tensor& x, std::vector<int64_t> shape, void* buf) {
        auto src = MakeContigTensor(shape, ascend::ToAclDtype(x.dtype()),
                                    const_cast<void*>(x.data()));
        if (x.dtype() == DataType::kFloat32) return src;
        auto tmp = MakeContigTensor(shape, ACL_FLOAT, buf);
        RunCast(src, ACL_FLOAT, tmp, stream);
        return tmp;
      };
      auto x = fp(hyper_input, {n, g, h}, mem);
      auto blk = fp(block_output, {n, 1, h}, mem + bytes);
      auto inject = fp(injection_weight, {n, g, 1}, mem + 4 * bytes);
      auto prod = MakeContigTensor({n, g, h}, ACL_FLOAT, mem + 2 * bytes);
      auto sum = MakeContigTensor({n, g, h}, ACL_FLOAT, mem + 3 * bytes);
      RunMul(blk, inject, prod, stream);
      RunAdd(x, prod, 1.0f, sum, stream);
      auto combined_view = MakeContigTensor({n, g, h}, adt, combined.data());
      if (adt == ACL_FLOAT) {
        RunCopy(combined_view, sum, stream);
      } else {
        RunCast(sum, adt, combined_view, stream);
        RunCast(combined_view, ACL_FLOAT, sum, stream);
      }
      auto gamma = fp(weight, {1, weight.numel() == hidden_size ? 1 : g, h}, mem);
      auto inv = MakeContigTensor({n, g, 1}, ACL_FLOAT, mem + 4 * bytes);
      auto scaled = MakeContigTensor({n, g, h}, ACL_FLOAT, mem + bytes);
      RunMul(sum, sum, prod, stream);
      RunMean(prod, {2}, true, ACL_FLOAT, inv, stream);
      RunAdds(inv, static_cast<float>(eps), 1.0f, inv, stream);
      RunRsqrt(inv, inv, stream);
      RunMul(sum, inv, scaled, stream);
      RunMul(scaled, gamma, prod, stream);
      auto y = MakeContigTensor({n, g, h}, adt, normed.data());
      if (adt == ACL_FLOAT)
        RunCopy(y, prod, stream);
      else
        RunCast(prod, adt, y, stream);
      return;
    }

    const DataType dt = hyper_input.dtype();
    const size_t elem = ascend::qwen4::ElemBytes(dt);
    auto hyp_h = ascend::qwen4::CopyD2HBytes(
        hyper_input.data(), hyper_input.numel() * elem, stream);
    auto blk_h = ascend::qwen4::CopyD2HBytes(
        block_output.data(), block_output.numel() * elem, stream);
    auto inj_h = ascend::qwen4::CopyD2HBytes(
        injection_weight.data(), injection_weight.numel() * elem, stream);
    const size_t weight_elem = ascend::qwen4::ElemBytes(weight.dtype());
    auto w_h = ascend::qwen4::CopyD2HBytes(
        weight.data(), weight.numel() * weight_elem, stream);
    std::vector<uint8_t> comb_h(combined.numel() * elem);
    std::vector<uint8_t> norm_h(normed.numel() * elem);
    const float inv_h = 1.0f / static_cast<float>(hidden_size);

    for (size_t r = 0; r < rows; ++r) {
      for (size_t g = 0; g < hc_count; ++g) {
        const float iw =
            ascend::qwen4::LoadScalar(inj_h.data(), r * hc_count + g, dt);
        const size_t base = r * hc_h + g * hidden_size;
        float ss = 0.0f;
        for (size_t j = 0; j < hidden_size; ++j) {
          float h = ascend::qwen4::LoadScalar(hyp_h.data(), base + j, dt);
          float b =
              ascend::qwen4::LoadScalar(blk_h.data(), r * hidden_size + j, dt);
          float c = ascend::qwen4::RoundToDtype(h + b * iw, dt);
          ascend::qwen4::StoreScalar(comb_h.data(), base + j, dt, c);
          ss += c * c;
        }
        const float rms =
            1.0f / std::sqrt(ss * inv_h + static_cast<float>(eps));
        for (size_t j = 0; j < hidden_size; ++j) {
          float c = ascend::qwen4::LoadScalar(comb_h.data(), base + j, dt);
          const size_t weight_index =
              (weight.numel() == hidden_size) ? j : g * hidden_size + j;
          float w = ascend::qwen4::LoadScalar(
              w_h.data(), weight_index, weight.dtype());
          ascend::qwen4::StoreScalar(norm_h.data(), base + j, dt, c * rms * w);
        }
      }
    }

    ascend::qwen4::CopyH2DBytes(combined.data(), comb_h.data(), comb_h.size(),
                                stream);
    ascend::qwen4::CopyH2DBytes(normed.data(), norm_h.data(), norm_h.size(),
                                stream);
  }

};

}  // namespace infini::ops

#endif
