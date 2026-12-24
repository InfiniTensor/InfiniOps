#pragma once

#include <algorithm>
#include "base/prepare_qsa_lengths.h"
#include "native/ascend/common.h"
#ifdef INFINI_HAS_CUSTOM_KERNELS
#include "aclrtlaunch_prepare_qsa_lengths.h"
#endif

namespace infini::ops {

template <>
class Operator<PrepareQsaLengths, Device::Type::kAscend> : public PrepareQsaLengths {
 public:
  using PrepareQsaLengths::PrepareQsaLengths;

  bool capture_safe() const override { return true; }

  void operator()(const Tensor lengths, const Tensor query_start_loc,
                  Tensor compressed_lengths, Tensor residual_lengths,
                  Tensor cu_seqlens_q, const int64_t requests,
                  const int64_t rows, const int64_t compress_ratio) const override {
#ifdef INFINI_HAS_CUSTOM_KERNELS
    auto ptr = [](const Tensor& t) { return const_cast<void*>(t.data()); };
    auto stream = static_cast<aclrtStream>(stream_);
    auto status = aclrtlaunch_prepare_qsa_lengths(
        1, stream, ptr(lengths), ptr(query_start_loc), ptr(compressed_lengths),
        ptr(residual_lengths), ptr(cu_seqlens_q), requests, rows, compress_ratio,
        lengths.element_size(), query_start_loc.element_size(),
        compressed_lengths.element_size(), residual_lengths.element_size(),
        cu_seqlens_q.element_size());
    if (status != ACL_SUCCESS) throw std::runtime_error("prepare_qsa_lengths launch failed");
#else
    throw std::runtime_error("prepare_qsa_lengths requires AscendC kernels");
#endif
  }
};

}  // namespace infini::ops
