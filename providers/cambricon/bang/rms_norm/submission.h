#pragma once

#include "launch.h"
#include <infini/ops/runtime.h>

#include "dispatcher.h"
#include "native/cambricon/data_type_.h"

#include <stdexcept>

namespace infini::ops::cambricon {

struct RmsNormLayout {
  const Tensor::Shape &shape;
  const Tensor::Strides &out_strides;
  const Tensor::Strides &input_strides;
};

template <bool Strict> class RmsNormSubmission {
public:
  RmsNormSubmission(Device device, std::size_t rank) : rank_(rank) {
    const auto clusters = cnrtDeviceGetAttribute(&cluster_count_, cnrtAttrClusterCount, device.index());
    const auto cores = cnrtDeviceGetAttribute(&core_per_cluster_, cnrtAttrMcorePerCluster, device.index());
    if constexpr (Strict) {
      if (clusters != cnrtSuccess || cores != cnrtSuccess)
        throw std::runtime_error("Cambricon RMSNorm could not query launch configuration");
    } else {
      (void)clusters;
      (void)cores;
      (void)cnrtMalloc(&legacy_workspace_, workspace_size_in_bytes());
    }
  }

  ~RmsNormSubmission() {
    if constexpr (!Strict)
      (void)cnrtFree(legacy_workspace_);
  }
  RmsNormSubmission(const RmsNormSubmission &) = delete;
  RmsNormSubmission &operator=(const RmsNormSubmission &) = delete;

  std::size_t workspace_size_in_bytes() const {
    return rank_ * (sizeof(std::size_t) + 2 * sizeof(std::ptrdiff_t));
  }

  void run(void *stream, void *workspace, const RmsNormLayout &layout,
           const Tensor &input, const Tensor &weight, const Tensor &out, float eps) const {
    if constexpr (!Strict)
      if (!workspace)
        workspace = legacy_workspace_;
    const auto queue = static_cast<cnrtQueue_t>(stream);
    using Types = List<DataType::kFloat16, DataType::kBFloat16, DataType::kFloat32>;
    DispatchFunc<Device::Type::kCambricon, Types, Types>(
        {input.dtype(), weight.dtype()},
        [&](auto input_tag, auto weight_tag) {
          using Input = typename decltype(input_tag)::type;
          using Weight = typename decltype(weight_tag)::type;
          RmsNormUnion<Input, Weight>(workspace, core_per_cluster_, cluster_count_,
                                     queue, const_cast<void *>(out.data()), input.data(),
                                     weight.data(), layout.shape.data(), layout.out_strides.data(),
                                     layout.input_strides.data(), eps, static_cast<int>(rank_));
        },
        "CambriconRmsNorm::operator() - output dispatch");
  }

private:
  std::size_t rank_;
  void *legacy_workspace_ = nullptr;
  int core_per_cluster_ = 0;
  int cluster_count_ = 0;
};

} // namespace infini::ops::cambricon
