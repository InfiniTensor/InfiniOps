#pragma once
#include "base/pack_experts_infinilm.h"
#include "native/cuda/hygon/ops/w8a8_experts_infinilm/packed.cuh"

namespace infini::ops {
template <>
class Operator<PackExpertsInfinilm, Device::Type::kHygon>
    : public PackExpertsInfinilm {
 public:
  static bool supports(Tensor gate_up, Tensor down) {
    return gate_up.device().type() == Device::Type::kHygon &&
           gate_up.device() == down.device() &&
           gate_up.dtype() == DataType::kInt8 &&
           down.dtype() == DataType::kInt8 && gate_up.IsContiguous() &&
           down.IsContiguous() && gate_up.ndim() == 3 && down.ndim() == 3 &&
           gate_up.size(0) == 256 && gate_up.size(1) == 512 &&
           gate_up.size(2) == 4096 && down.size(0) == 256 &&
           down.size(1) == 4096 && down.size(2) == 256;
  }
  Operator(Tensor gate_up, Tensor down) : PackExpertsInfinilm(gate_up, down) {
    if (!supports(gate_up, down))
      throw std::invalid_argument("Invalid expert panels");
  }
  size_t workspace_size_in_bytes() const override { return 8 * 1024 * 1024; }
  void operator()(Tensor gate_up, Tensor down) const override {
    if (gate_ || !supports(gate_up, down) || !workspace_ ||
        workspace_size_in_bytes_ < workspace_size_in_bytes())
      throw std::invalid_argument("Invalid expert packing call or scratch");
    if (expert_pack::panel_registry(1, gate_up.data(), down.data(), workspace_,
                                    stream_))
      throw std::runtime_error("Expert panel packing failed");
    gate_ = gate_up.data();
    down_ = down.data();
  }
  ~Operator() override {
    if (gate_) expert_pack::panel_registry(2, gate_, down_, nullptr, nullptr);
  }

 private:
  mutable const void* gate_ = nullptr;
  mutable const void* down_ = nullptr;
};
}  // namespace infini::ops
