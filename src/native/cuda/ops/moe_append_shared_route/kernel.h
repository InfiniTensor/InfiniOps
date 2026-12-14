#ifndef INFINI_OPS_CUDA_MOE_APPEND_SHARED_ROUTE_KERNEL_H_
#define INFINI_OPS_CUDA_MOE_APPEND_SHARED_ROUTE_KERNEL_H_

#include <cstdint>

#include "base/moe_append_shared_route.h"
#include "common/generic_utils.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/moe_append_shared_route/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaMoeAppendSharedRoute : public MoeAppendSharedRoute {
 public:
  using MoeAppendSharedRoute::MoeAppendSharedRoute;

  void operator()(const Tensor topk_weights, const Tensor topk_ids,
                  const Tensor shared_weight, Tensor out_weights,
                  Tensor out_ids, int64_t shared_expert) const override {
    const int64_t tokens = static_cast<int64_t>(topk_weights.size(0));
    if (tokens == 0) return;
    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    DispatchFunc<AllFloatTypes>(
        {static_cast<int64_t>(shared_weight.dtype())},
        [&](auto list_tag) {
          using Weight =
              TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          MoeAppendSharedRouteKernel<Weight>
              <<<static_cast<unsigned>(tokens), 32, 0, cuda_stream>>>(
                  reinterpret_cast<const float*>(topk_weights.data()),
                  topk_ids.data(), topk_ids.dtype() == DataType::kInt64,
                  reinterpret_cast<const Weight*>(shared_weight.data()),
                  reinterpret_cast<float*>(out_weights.data()), out_ids.data(),
                  static_cast<int64_t>(topk_weights.size(1)), shared_expert);
        },
        "CudaMoeAppendSharedRoute::operator()");
  }
};

}  // namespace infini::ops
#endif
