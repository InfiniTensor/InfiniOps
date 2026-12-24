#ifndef INFINI_OPS_ASCEND_UPSAMPLE_BILINEAR2D_KERNEL_H_
#define INFINI_OPS_ASCEND_UPSAMPLE_BILINEAR2D_KERNEL_H_

#include <cstdint>
#include <optional>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_upsample_bilinear_2d.h"
#include "base/upsample_bilinear2d.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/qwen4_aclnn_utils_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<UpsampleBilinear2d, Device::Type::kAscend>
    : public UpsampleBilinear2d {
 public:
  Operator(const Tensor input, const std::vector<int64_t> output_size,
           const bool align_corners, const std::optional<double> scales_h,
           const std::optional<double> scales_w, Tensor out)
      : UpsampleBilinear2d(input, output_size, align_corners, scales_h,
                           scales_w, out) {}

  ~Operator() = default;

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const std::vector<int64_t> output_size,
                  const bool align_corners,
                  const std::optional<double> scales_h,
                  const std::optional<double> scales_w,
                  Tensor out) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    const int64_t N = static_cast<int64_t>(input.size(0));
    const int64_t C = static_cast<int64_t>(input.size(1));
    const int64_t H_in = static_cast<int64_t>(input.size(2));
    const int64_t W_in = static_cast<int64_t>(input.size(3));
    const int64_t H_out = static_cast<int64_t>(out.size(2));
    const int64_t W_out = static_cast<int64_t>(out.size(3));
    if (N == 0 || C == 0 || H_out == 0 || W_out == 0) return;

    const bool direct_in_f32 =
        (input.dtype() == DataType::kFloat32 && input.IsContiguous());
    const bool direct_out_f32 =
        (out.dtype() == DataType::kFloat32 && out.IsContiguous());

    const size_t in_f32_bytes =
        direct_in_f32 ? 0
                      : ascend::qwen4::Align256(static_cast<size_t>(N * C * H_in * W_in) *
                                                sizeof(float));
    const size_t out_f32_bytes =
        direct_out_f32 ? 0
                       : ascend::qwen4::Align256(static_cast<size_t>(N * C * H_out * W_out) *
                                                 sizeof(float));

    uint8_t* tmp_base = nullptr;
    if (in_f32_bytes + out_f32_bytes > 0) {
      auto& tmp = ascend::GetWorkspacePool().Ensure(
          stream, in_f32_bytes + out_f32_bytes, "qwen4_tmp");
      tmp_base = static_cast<uint8_t*>(tmp.buf);
    }

    void* in_f32_ptr = direct_in_f32 ? const_cast<void*>(input.data()) : tmp_base;
    void* out_f32_ptr =
        direct_out_f32 ? out.data() : (tmp_base + in_f32_bytes);

    if (!direct_in_f32) {
      auto t_src = ascend::qwen4::MakeStridedTensor(
          {N, C, H_in, W_in},
          {static_cast<int64_t>(input.strides()[0]),
           static_cast<int64_t>(input.strides()[1]),
           static_cast<int64_t>(input.strides()[2]),
           static_cast<int64_t>(input.strides()[3])},
          ascend::ToAclDtype(input.dtype()), const_cast<void*>(input.data()));
      auto t_in_c =
          ascend::qwen4::MakeContigTensor({N, C, H_in, W_in}, ACL_FLOAT, in_f32_ptr);
      if (input.dtype() == DataType::kFloat32) {
        ascend::qwen4::RunCopy(t_in_c, t_src, stream);
      } else {
        ascend::qwen4::RunCast(t_src, ACL_FLOAT, t_in_c, stream);
      }
    }

    auto make_nchw_f32 = [](int64_t n, int64_t c, int64_t h, int64_t w,
                            void* ptr) {
      int64_t sh[4] = {n, c, h, w};
      int64_t st[4] = {c * h * w, h * w, w, 1};
      return ascend::qwen4::AclTensorGuard(
          aclCreateTensor(sh, 4, ACL_FLOAT, st, 0, ACL_FORMAT_NCHW, sh, 4, ptr));
    };

    auto t_in_nchw = make_nchw_f32(N, C, H_in, W_in, in_f32_ptr);
    auto t_out_nchw = make_nchw_f32(N, C, H_out, W_out, out_f32_ptr);
    ascend::qwen4::AclIntArrayGuard out_sz(
        aclCreateIntArray(output_size.data(), output_size.size()));

    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    ascend::CheckAcl(
        aclnnUpsampleBilinear2dGetWorkspaceSize(
            t_in_nchw, out_sz, align_corners, scales_h.value_or(0.0),
            scales_w.value_or(0.0), t_out_nchw, &ws_size, &executor),
        "aclnnUpsampleBilinear2dGetWorkspaceSize");
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws_size, "workspace");
    ascend::CheckAcl(
        aclnnUpsampleBilinear2d(arena.buf, ws_size, executor, stream),
        "aclnnUpsampleBilinear2d");

    if (!direct_out_f32) {
      auto t_out_c = ascend::qwen4::MakeContigTensor(
          {N, C, H_out, W_out}, ACL_FLOAT, out_f32_ptr);
      auto t_dst = ascend::qwen4::MakeStridedTensor(
          {N, C, H_out, W_out},
          {static_cast<int64_t>(out.strides()[0]),
           static_cast<int64_t>(out.strides()[1]),
           static_cast<int64_t>(out.strides()[2]),
           static_cast<int64_t>(out.strides()[3])},
          ascend::ToAclDtype(out.dtype()), out.data());
      if (out.dtype() == DataType::kFloat32) {
        ascend::qwen4::RunCopy(t_dst, t_out_c, stream);
      } else {
        ascend::qwen4::RunCast(t_out_c, ascend::ToAclDtype(out.dtype()), t_dst,
                               stream);
      }
    }
  }
};

}  // namespace infini::ops

#endif
