// SPDX-License-Identifier: Apache-2.0
// Adapted from MooreThreads/vllm-musa 39e853425970da1f59c0d44fb0d86c7a3ffd0358,
// vllm_musa/deepseek_v4_jit/tilelang_kernels.py::mhc_post_kernel.
#ifndef INFINI_OPS_MOORE_MHC_POST_KERNEL_H_
#define INFINI_OPS_MOORE_MHC_POST_KERNEL_H_

#include <musa_bf16.h>
#include <musa_runtime.h>

#include <cstdint>

#include "base/mhc_post.h"
#include "common/mhc.h"
#include "kernel.cuh"

namespace infini::ops {

template <>
class Operator<MhcPost, Device::Type::kMoore> : public MhcPost {
 public:
  bool capture_safe() const override { return true; }

  using MhcPost::MhcPost;

  static bool supports(const Tensor x, const Tensor residual,
                       const Tensor post_layer_mix, const Tensor comb_res_mix,
                       Tensor out) {
    if (x.ndim() != 2 || !x.size(1) ||
        x.device().type() != Device::Type::kMoore)
      return false;
    for (const auto& t : {x, residual, post_layer_mix, comb_res_mix, out})
      if (t.device() != x.device() || !t.IsContiguous()) return false;
    const auto rows = x.size(0);
    return x.dtype() == DataType::kBFloat16 && residual.dtype() == x.dtype() &&
           out.dtype() == x.dtype() &&
           post_layer_mix.dtype() == DataType::kFloat32 &&
           comb_res_mix.dtype() == post_layer_mix.dtype() &&
           residual.shape() == Tensor::Shape{rows, 4, x.size(1)} &&
           out.shape() == residual.shape() &&
           (post_layer_mix.shape() == Tensor::Shape{rows, 4} ||
            post_layer_mix.shape() == Tensor::Shape{rows, 4, 1}) &&
           comb_res_mix.shape() == Tensor::Shape{rows, 4, 4};
  }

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
