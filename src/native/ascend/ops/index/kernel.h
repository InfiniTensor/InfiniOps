#pragma once

#include "aclnnop/aclnn_index.h"
#include "base/index.h"
#include "native/ascend/elementwise_aclnn_.h"
#include "native/ascend/qwen4_aclnn_utils_.h"

namespace infini::ops {

template <>
class Operator<Index, Device::Type::kAscend>
    : public Index {
 public:
  using Index::Index;
  bool capture_safe() const override { return false; }

  void operator()(const Tensor input,
                  const std::vector<std::optional<Tensor>> indices,
                  Tensor out) const override {
    using namespace ascend::elementwise;
    std::vector<ascend::qwen4::AclTensorGuard> views;
    std::vector<const aclTensor*> raw;
    for (const auto& index : indices) {
      views.emplace_back(index ? ascend::BuildAclTensor(*index) : nullptr);
      raw.push_back(views.back().ptr);
    }
    ascend::qwen4::AclTensorListGuard list(aclCreateTensorList(raw.data(), raw.size()));
    if (!list.ptr) throw std::runtime_error("cannot create index list");
    for (auto& v : views) v.release();
    Run(static_cast<aclrtStream>(stream_), "aclnnIndex",
        aclnnIndexGetWorkspaceSize, aclnnIndex,
        View(input),
        list.ptr,
        View(out));
  }
};

}  // namespace infini::ops
