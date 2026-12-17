// SPDX-License-Identifier: Apache-2.0
// Adapted from MooreThreads/vllm-musa 39e853425970da1f59c0d44fb0d86c7a3ffd0358,
// vllm_musa/deepseek_v4_jit/tilelang_kernels.py::mhc_post_kernel.
#ifndef INFINI_OPS_MOORE_MHC_POST_KERNEL_H_
#define INFINI_OPS_MOORE_MHC_POST_KERNEL_H_

#include <musa_bf16.h>
#include <musa_runtime.h>

#include <cstdint>

#include "base/mhc_post.h"
#include "kernel.cuh"

namespace infini::ops {

template <>
class Operator<MhcPost, Device::Type::kMoore> : public MhcPost {
 public:
  bool capture_safe() const override { return true; }

  using MhcPost::MhcPost;

  void operator()(const Tensor input, const Tensor residual, const Tensor post,
                  const Tensor comb, Tensor out) const override {
    mhc_detail::CheckDisjoint(out, {input, residual, post, comb});
    if (!input.size(0)) return;
    const auto hidden = input.size(1);
    const bool packed = input.size(0) >= 1024 && hidden % 2 == 0 &&
                        ((reinterpret_cast<uintptr_t>(input.data()) |
                          reinterpret_cast<uintptr_t>(residual.data()) |
                          reinterpret_cast<uintptr_t>(out.data())) &
                         3) == 0;
    const auto kernel = packed ? moore_mhc_post_detail::PostPacked
                               : moore_mhc_post_detail::Post;
    const auto width = packed ? 512 : 256;
    kernel<<<dim3(input.size(0), (hidden + width - 1) / width), 256, 0,
             static_cast<musaStream_t>(stream_)>>>(
        static_cast<const __mt_bfloat16*>(input.data()),
        static_cast<const __mt_bfloat16*>(residual.data()),
        static_cast<const float*>(post.data()),
        static_cast<const float*>(comb.data()),
        static_cast<__mt_bfloat16*>(out.data()), hidden);
    const auto status = musaGetLastError();
    assert(status == musaSuccess && "Moore `MhcPost` launch failed.");
  }
};
}  // namespace infini::ops
#endif
