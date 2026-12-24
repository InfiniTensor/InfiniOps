#pragma once

#include <algorithm>
#include "base/prepare_qsa_visible_lengths.h"
#include "native/ascend/common.h"
#ifdef INFINI_HAS_CUSTOM_KERNELS
#include "aclrtlaunch_prepare_qsa_visible_lengths.h"
#endif

namespace infini::ops {

template <>
class Operator<PrepareQsaVisibleLengths, Device::Type::kAscend> : public PrepareQsaVisibleLengths {
 public:
  using PrepareQsaVisibleLengths::PrepareQsaVisibleLengths;

  bool capture_safe() const override { return true; }

  void operator()(const Tensor logical_positions, const Tensor seq_lens,
                  const Tensor token_to_req, Tensor visible_lengths,
                  const int64_t rows) const override {
#ifdef INFINI_HAS_CUSTOM_KERNELS
    auto ptr = [](const Tensor& t) { return const_cast<void*>(t.data()); };
    auto stream = static_cast<aclrtStream>(stream_);
    if (!rows) return;
    auto status = aclrtlaunch_prepare_qsa_visible_lengths(
        std::min<int64_t>(48, (rows + 127) / 128), stream,
        ptr(logical_positions), ptr(seq_lens), ptr(token_to_req), ptr(visible_lengths),
        rows, seq_lens.size(0), logical_positions.strides()[0], seq_lens.strides()[0],
        token_to_req.strides()[0], logical_positions.element_size(),
        seq_lens.element_size(), token_to_req.element_size(), visible_lengths.element_size());
    if (status != ACL_SUCCESS) throw std::runtime_error("prepare_qsa_visible_lengths launch failed");
#else
    throw std::runtime_error("prepare_qsa_visible_lengths requires AscendC kernels");
#endif
  }
};

}  // namespace infini::ops
