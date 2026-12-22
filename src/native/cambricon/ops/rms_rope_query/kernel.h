#pragma once
#include "base/rms_rope_query.h"
#include "native/cambricon/common.h"

namespace infini::ops {
void CambriconRmsRopeQueryLaunch(cnrtQueue_t queue, int cores, int clusters,
                                 const Tensor input, const Tensor weight,
                                 const Tensor positions, const Tensor table,
                                 float eps, Tensor out);

template <>
class Operator<RmsRopeQuery, Device::Type::kCambricon> : public RmsRopeQuery {
 public:
  bool capture_safe() const override { return true; }
  static bool supports(const Tensor input, const Tensor weight,
                       const Tensor positions, const Tensor table, float eps,
                       Tensor out) {
    if (input.device().type() != Device::Type::kCambricon ||
        input.device().index() < 0 || !(eps > 0))
      return false;
    for (const auto& t : {input, weight, positions, table, out})
      if (t.device() != input.device() || !t.IsContiguous() || !t.data())
        return false;
    return input.ndim() == 2 && input.size(1) == 512 && input.size(0) > 0 &&
           input.dtype() == DataType::kBFloat16 && weight.ndim() == 1 &&
           weight.numel() == 512 && weight.dtype() == input.dtype() &&
           positions.ndim() == 1 && positions.size(0) * 8 == input.size(0) &&
           positions.dtype() == DataType::kInt64 && table.ndim() == 2 &&
           table.dtype() == input.dtype() && table.size(0) > 0 &&
           table.size(1) == 64 && out.shape() == input.shape() &&
           out.dtype() == input.dtype();
  }
  Operator(const Tensor input, const Tensor weight, const Tensor positions,
           const Tensor table, float eps, Tensor out)
      : RmsRopeQuery(input, weight, positions, table, eps, out),
        device_(input.device()) {
    cnrt_utils::GetLaunchConfig(device_, &cores_, &clusters_);
  }
  void operator()(const Tensor input, const Tensor weight,
                  const Tensor positions, const Tensor table, float eps,
                  Tensor out) const override {
    if (input.device() != device_ ||
        !supports(input, weight, positions, table, eps, out))
      throw std::invalid_argument("Invalid rms_rope_query arguments");
    CambriconRmsRopeQueryLaunch(static_cast<cnrtQueue_t>(stream_), cores_,
                                clusters_, input, weight, positions, table, eps,
                                out);
    CNRT_CHECK(cnrtGetLastError());
  }

 private:
  Device device_;
  int cores_{};
  int clusters_{};
};
}  // namespace infini::ops
