#pragma once

#include "aclnnop/aclnn_index_select.h"
#include "base/index_select.h"
#include "native/ascend/elementwise_aclnn_.h"

namespace infini::ops {

template <>
class Operator<IndexSelect, Device::Type::kAscend> : public IndexSelect {
 public:
  using IndexSelect::IndexSelect;
  bool capture_safe() const override { return false; }

  void operator()(const Tensor input,
                  const Tensor index,
                  const int64_t dim,
                  Tensor out) const override {
    using namespace ascend::elementwise;
    auto stream = static_cast<aclrtStream>(stream_);
    Run(stream, "aclnnIndexSelect", aclnnIndexSelectGetWorkspaceSize,
        aclnnIndexSelect, View(input), dim, View(index), View(out));
  }
};

}  // namespace infini::ops
