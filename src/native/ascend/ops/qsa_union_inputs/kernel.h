#pragma once

#include <algorithm>
#include <cstdlib>
#include <dlfcn.h>

#include "base/qsa_union_inputs.h"
#ifdef INFINI_HAS_CUSTOM_KERNELS
#include "aclrtlaunch_qsa_union_inputs.h"
#endif
#include "native/ascend/elementwise_aclnn_.h"

namespace infini::ops {

template <>
class Operator<QsaUnionInputs, Device::Type::kAscend> : public QsaUnionInputs {
 public:
  using QsaUnionInputs::QsaUnionInputs;

  bool capture_safe() const override { return false; }

  void operator()(const Tensor compact_indices, const Tensor visible_lengths,
                  const Tensor group_row_map, Tensor union_idx,
                  Tensor union_count, Tensor exact_mask) const override {
    if (!group_row_map.size(0)) return;
#ifdef INFINI_HAS_CUSTOM_KERNELS
    const size_t k = compact_indices.size(1) - 3;
    const char* external = std::getenv("INFINIOPS_QSA_OP_API");
    if (k <= 512 && (!external || !*external)) {
      const auto groups = group_row_map.size(0);
      auto ret = aclrtlaunch_qsa_union_inputs(
          std::min<size_t>(groups, 48), static_cast<aclrtStream>(stream_),
          const_cast<void*>(compact_indices.data()),
          const_cast<void*>(visible_lengths.data()),
          const_cast<void*>(group_row_map.data()), union_idx.data(),
          union_count.data(), exact_mask.data(), compact_indices.size(0),
          groups, static_cast<uint32_t>(k));
      if (ret != ACL_SUCCESS) throw std::runtime_error("QSA union launch failed");
      return;
    }
#endif
    using namespace ascend::elementwise;
    using Prepare = aclnnStatus (*)(const aclTensor*, const aclTensor*,
                                    const aclTensor*, const aclTensor*,
                                    const aclTensor*, const aclTensor*,
                                    uint64_t*, aclOpExecutor**);
    using Launch = aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);
    static void* lib = [] {
      const char* path = std::getenv("INFINIOPS_QSA_OP_API");
      if (!path || !*path)
        throw std::runtime_error("Set INFINIOPS_QSA_OP_API to the QSA op-api library");
      auto* handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
      if (!handle) throw std::runtime_error(dlerror());
      return handle;
    }();
    static auto prepare = reinterpret_cast<Prepare>(
        dlsym(lib, "aclnnQsaUnionInputsGetWorkspaceSize"));
    static auto launch = reinterpret_cast<Launch>(dlsym(lib, "aclnnQsaUnionInputs"));
    if (!prepare || !launch)
      throw std::runtime_error("QSA op-api does not export aclnnQsaUnionInputs");
    Run(static_cast<aclrtStream>(stream_), "aclnnQsaUnionInputs", prepare,
        launch, View(compact_indices), View(visible_lengths), View(group_row_map),
        View(union_idx), View(union_count), View(exact_mask));
  }
};

}  // namespace infini::ops
