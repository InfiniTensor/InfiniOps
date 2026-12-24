#ifndef INFINI_OPS_ASCEND_MOE_APPEND_SHARED_ROUTE_KERNEL_H_
#define INFINI_OPS_ASCEND_MOE_APPEND_SHARED_ROUTE_KERNEL_H_

#include <cstdint>
#include <vector>

#include "acl/acl.h"
#include "base/moe_append_shared_route.h"
#include "native/ascend/common.h"
#include "native/ascend/qwen4_host_utils_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<MoeAppendSharedRoute, Device::Type::kAscend>
    : public MoeAppendSharedRoute {
 public:
  Operator(const Tensor topk_weights, const Tensor topk_ids,
           const Tensor shared_weight, int64_t shared_expert,
           Tensor out_weights, Tensor out_ids)
      : MoeAppendSharedRoute(topk_weights, topk_ids, shared_weight,
                             shared_expert, out_weights, out_ids) {}

  bool capture_safe() const override { return false; }

  void operator()(const Tensor topk_weights, const Tensor topk_ids,
                  const Tensor shared_weight, int64_t shared_expert,
                  Tensor out_weights, Tensor out_ids) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    const size_t tokens = topk_weights.size(0);
    const size_t topk = topk_weights.size(1);
    const size_t out_k = topk + 1;

    auto w_bytes = ascend::qwen4::CopyD2HBytes(
        topk_weights.data(), tokens * topk * sizeof(float), stream);
    const auto* w_in = reinterpret_cast<const float*>(w_bytes.data());

    const DataType sw_dt = shared_weight.dtype();
    const size_t sw_elem = ascend::qwen4::ElemBytes(sw_dt);
    auto sw_bytes =
        ascend::qwen4::CopyD2HBytes(shared_weight.data(), tokens * sw_elem, stream);
    auto ids_in = ascend::qwen4::ReadIndices(topk_ids, stream);

    std::vector<float> w_out(tokens * out_k);
    for (size_t t = 0; t < tokens; ++t) {
      for (size_t k = 0; k < topk; ++k) {
        w_out[t * out_k + k] = w_in[t * topk + k];
      }
      w_out[t * out_k + topk] =
          ascend::qwen4::LoadScalar(sw_bytes.data(), t, sw_dt);
    }
    ascend::qwen4::CopyH2DBytes(out_weights.data(), w_out.data(),
                                w_out.size() * sizeof(float), stream);

    if (out_ids.dtype() == DataType::kInt32) {
      std::vector<int32_t> id_out(tokens * out_k);
      for (size_t t = 0; t < tokens; ++t) {
        for (size_t k = 0; k < topk; ++k) {
          id_out[t * out_k + k] = static_cast<int32_t>(ids_in[t * topk + k]);
        }
        id_out[t * out_k + topk] = static_cast<int32_t>(shared_expert);
      }
      ascend::qwen4::CopyH2DBytes(out_ids.data(), id_out.data(),
                                  id_out.size() * sizeof(int32_t), stream);
    } else {
      std::vector<int64_t> id_out(tokens * out_k);
      for (size_t t = 0; t < tokens; ++t) {
        for (size_t k = 0; k < topk; ++k) {
          id_out[t * out_k + k] = ids_in[t * topk + k];
        }
        id_out[t * out_k + topk] = shared_expert;
      }
      ascend::qwen4::CopyH2DBytes(out_ids.data(), id_out.data(),
                                  id_out.size() * sizeof(int64_t), stream);
    }
  }
};

}  // namespace infini::ops

#endif
