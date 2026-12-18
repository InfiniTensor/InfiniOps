#pragma once
#include "base/dspark_rope_table.h"
#include "common/dspark_workspace.h"
#include "linked/torch/mars/dspark/adapt.hpp"

namespace infini::ops {
template <>
class Operator<DsparkRopeTable, Device::Type::kMars> final
    : public DsparkRopeTable {
 public:
  using DsparkRopeTable::DsparkRopeTable;
  void operator()(const Tensor ref, const int64_t compressed,
                  Tensor table) const override {
    using namespace mars::dspark::bridge;
    mars::dspark::bridge::rope_table(stream_, pack(ref), compressed,
                                     pack(table));
  }
};
}  // namespace infini::ops
