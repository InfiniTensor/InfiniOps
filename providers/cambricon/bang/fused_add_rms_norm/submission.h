#pragma once

#include "launch.h"
#include <infini/ops/runtime.h>

#include "dispatcher.h"
#include "native/cambricon/data_type_.h"

#include <optional>

namespace infini::ops::cambricon {

struct FusedAddRmsNormLayout {
  std::size_t rows;
  std::size_t width;
  std::ptrdiff_t input_row_stride;
  std::ptrdiff_t residual_row_stride;
};

class FusedAddRmsNormSubmission {
public:
  explicit FusedAddRmsNormSubmission(Device device) {
    (void)cnrtDeviceGetAttribute(&cluster_count_, cnrtAttrClusterCount, device.index());
    (void)cnrtDeviceGetAttribute(&core_per_cluster_, cnrtAttrMcorePerCluster, device.index());
  }

  void run(void *stream, const FusedAddRmsNormLayout &layout, const Tensor &input,
           const Tensor &residual, const std::optional<Tensor> &weight, float epsilon) const {
    const auto queue = static_cast<cnrtQueue_t>(stream);
    using Types = List<DataType::kFloat16, DataType::kBFloat16, DataType::kFloat32>;
    DispatchFunc<Device::Type::kCambricon, Types>(
        {input.dtype()},
        [&](auto input_tag) {
          using T = typename decltype(input_tag)::type;
          FusedAddRmsNormUnion<T>(
              core_per_cluster_, cluster_count_, queue, const_cast<void *>(input.data()),
              const_cast<void *>(residual.data()),
              weight ? weight->data() : nullptr, layout.rows, layout.width,
              layout.input_row_stride, layout.residual_row_stride, epsilon);
        },
        "CambriconFusedAddRmsNorm::operator()");
  }

private:
  int core_per_cluster_ = 0;
  int cluster_count_ = 0;
};

} // namespace infini::ops::cambricon
