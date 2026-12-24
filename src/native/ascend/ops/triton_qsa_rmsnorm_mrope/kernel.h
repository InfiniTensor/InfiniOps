#pragma once

#include <algorithm>
#include "base/triton_qsa_rmsnorm_mrope.h"
#include "native/ascend/common.h"
#ifdef INFINI_HAS_CUSTOM_KERNELS
#include "aclrtlaunch_triton_qsa_rmsnorm_mrope.h"
#endif

namespace infini::ops {

template <>
class Operator<TritonQsaRmsnormMrope, Device::Type::kAscend> : public TritonQsaRmsnormMrope {
 public:
  using TritonQsaRmsnormMrope::TritonQsaRmsnormMrope;

  bool capture_safe() const override { return true; }

  void operator()(const Tensor tensor, const Tensor weight,
                  const Tensor cos_sin, const double eps,
                  const std::vector<int64_t> mrope_section, const int64_t rope_dim,
                  const std::optional<Tensor> positions, Tensor out) const override {
#ifdef INFINI_HAS_CUSTOM_KERNELS
    auto ptr = [](const Tensor& t) { return const_cast<void*>(t.data()); };
    auto stream = static_cast<aclrtStream>(stream_);
    if (!tensor.numel()) return;
    bool multi = positions ? positions->ndim() == 2 : cos_sin.ndim() == 3;
    auto status = aclrtlaunch_triton_qsa_rmsnorm_mrope(
        std::min<size_t>(48, tensor.size(0) * tensor.size(1)), stream,
        ptr(tensor), ptr(weight), ptr(cos_sin), ptr(positions ? *positions : tensor),
        ptr(out), tensor.size(0), tensor.size(1), tensor.stride(0), tensor.stride(1),
        cos_sin.size(-2), cos_sin.stride(-2), multi && !positions ? cos_sin.stride(0) : 0,
        positions ? positions->stride(-1) : 0, multi && positions ? positions->stride(0) : 0,
        positions ? positions->element_size() : 0, cos_sin.element_size(),
        multi ? mrope_section[1] : 0, multi ? mrope_section[2] : 0, rope_dim, eps);
    if (status != ACL_SUCCESS) throw std::runtime_error("triton_qsa_rmsnorm_mrope launch failed");
#else
    throw std::runtime_error("triton_qsa_rmsnorm_mrope requires AscendC kernels");
#endif
  }
};

}  // namespace infini::ops
