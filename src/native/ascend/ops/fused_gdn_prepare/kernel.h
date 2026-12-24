#pragma once

#include <algorithm>
#include "base/fused_gdn_prepare.h"
#include "native/ascend/common.h"
#ifdef INFINI_HAS_CUSTOM_KERNELS
#include "aclrtlaunch_fused_gdn_prepare.h"
#endif

namespace infini::ops {

template <>
class Operator<FusedGdnPrepare, Device::Type::kAscend> : public FusedGdnPrepare {
 public:
  using FusedGdnPrepare::FusedGdnPrepare;

  bool capture_safe() const override { return true; }

  void operator()(const Tensor mixed_qkvz, const Tensor mixed_ba,
                  const int64_t qkv_width, const int64_t num_v_heads,
                  const int64_t head_v_dim, Tensor mixed_qkv, Tensor z,
                  Tensor b, Tensor a, Tensor core_attn_out) const override {
#ifdef INFINI_HAS_CUSTOM_KERNELS
    auto ptr = [](const Tensor& t) { return const_cast<void*>(t.data()); };
    auto stream = static_cast<aclrtStream>(stream_);
    if (!mixed_qkvz.numel()) return;
    auto status = aclrtlaunch_fused_gdn_prepare(
        std::min<size_t>(48, (mixed_qkvz.size(0) + 31) / 32), stream,
        ptr(mixed_qkvz), ptr(mixed_ba), ptr(mixed_qkv), ptr(z), ptr(b),
        ptr(a), ptr(core_attn_out), mixed_qkvz.size(0), mixed_qkvz.stride(0),
        mixed_ba.stride(0), z.stride(0), qkv_width, num_v_heads, head_v_dim);
    if (status != ACL_SUCCESS) throw std::runtime_error("fused_gdn_prepare launch failed");
#else
    throw std::runtime_error("fused_gdn_prepare requires AscendC kernels");
#endif
  }
};

}  // namespace infini::ops
