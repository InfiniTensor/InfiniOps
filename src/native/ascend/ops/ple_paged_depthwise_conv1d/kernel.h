#ifndef INFINI_OPS_ASCEND_PLE_PAGED_DEPTHWISE_CONV1D_KERNEL_H_
#define INFINI_OPS_ASCEND_PLE_PAGED_DEPTHWISE_CONV1D_KERNEL_H_

#include <algorithm>
#ifdef INFINI_HAS_CUSTOM_KERNELS
#include "aclrtlaunch_ple_copy_rows.h"
#endif
#include <cstddef>
#include <cstdint>

#include "acl/acl.h"
#include "base/ple_paged_depthwise_conv1d.h"
#include "native/ascend/common.h"
#include "native/ascend/qwen4_aclnn_utils_.h"
#include "native/ascend/qwen4_host_utils_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<PlePagedDepthwiseConv1d, Device::Type::kAscend>
    : public PlePagedDepthwiseConv1d {
 public:
  Operator(const Tensor input, const Tensor weight, Tensor state,
           const Tensor init_indices, const Tensor final_indices,
           int64_t dilation, Tensor out)
      : PlePagedDepthwiseConv1d(input, weight, state, init_indices,
                                final_indices, dilation, out) {}

  bool capture_safe() const override {
#ifdef INFINI_HAS_CUSTOM_KERNELS
    return true;
#else
    return false;
#endif
  }

  void operator()(const Tensor input, const Tensor weight, Tensor state,
                  const Tensor init_indices, const Tensor final_indices,
                  int64_t dilation, Tensor out) const override {
    const auto overlaps = [](const Tensor& a, const Tensor& b) {
      const auto x = reinterpret_cast<uintptr_t>(a.data()),
                 y = reinterpret_cast<uintptr_t>(b.data());
      return a.numel() && b.numel() &&
             (x <= y ? y - x < a.numel() * a.element_size()
                     : x - y < b.numel() * b.element_size());
    };
    for (const auto& src : {input, weight, init_indices, final_indices}) {
      if (overlaps(src, out) || overlaps(src, state))
        throw std::invalid_argument(
            "PLE convolution source overlaps output or state");
    }
    if (overlaps(out, state))
      throw std::invalid_argument("PLE output overlaps state");
    auto stream = static_cast<aclrtStream>(stream_);
    const int64_t B = static_cast<int64_t>(input.size(0));
    const int64_t S = static_cast<int64_t>(input.size(1));
    const int64_t C = static_cast<int64_t>(input.size(2));
    const int64_t ksz = static_cast<int64_t>(weight.size(2));
    const int64_t pool = static_cast<int64_t>(state.size(0));
    const int64_t state_len = (ksz - 1) * dilation;
    if (B <= 0 || S <= 0 || C <= 0 || ksz <= 0) return;

    const aclDataType st_adt = ascend::ToAclDtype(state.dtype());
    const size_t st_elem = ascend::qwen4::ElemBytes(state.dtype());

    const int64_t pad_len = state_len + S;
    const size_t st_raw_b = ascend::qwen4::Align256(static_cast<size_t>(B * C * state_len) * st_elem);
    const size_t x_pad_b = ascend::qwen4::Align256(static_cast<size_t>(B * pad_len * C) * sizeof(float));
    const size_t acc_b = ascend::qwen4::Align256(static_cast<size_t>(B * S * C) * sizeof(float));
    const size_t w_b = ascend::qwen4::Align256(static_cast<size_t>(ksz * C) * sizeof(float));

    auto& tmp = ascend::GetWorkspacePool().Ensure(
        stream, st_raw_b + x_pad_b + 2 * acc_b + w_b, "qwen4_tmp");
    auto* ptr = static_cast<uint8_t*>(tmp.buf);
    auto alloc = [&](size_t bytes) -> void* {
      void* p = ptr;
      ptr += bytes;
      return p;
    };

    void* st_raw_p = alloc(st_raw_b);
    void* x_pad_p = alloc(x_pad_b);
    void* acc_p = alloc(acc_b);
    void* prod_p = alloc(acc_b);
    void* w_f32_p = alloc(w_b);

#ifndef INFINI_HAS_CUSTOM_KERNELS
    auto reads = ascend::qwen4::ReadIndices(init_indices, stream);
    auto writes = ascend::qwen4::ReadIndices(final_indices, stream);
#endif
    auto copy_rows = [&](void* src, void* dst, int64_t bytes, int mode) {
#ifdef INFINI_HAS_CUSTOM_KERNELS
      auto status = aclrtlaunch_ple_copy_rows(
          std::min<int64_t>(48, B * ((bytes + 2047) / 2048)), stream,
          src, dst, const_cast<void*>(init_indices.data()),
          const_cast<void*>(final_indices.data()), B, pool, bytes,
          init_indices.dtype() == DataType::kInt64, mode);
      if (status != ACL_SUCCESS) throw std::runtime_error("PLE copy failed");
#else
      for (int64_t b = 0; b < B; ++b) {
        auto r = reads[b], w = writes[b];
        if (r < 0 || r >= pool || w < 0 || w >= pool) continue;
        auto status = aclrtMemcpyAsync(
            static_cast<uint8_t*>(dst) + (mode == 1 ? w : b) * bytes, bytes,
            static_cast<uint8_t*>(src) + (mode == 0 ? r : b) * bytes, bytes,
            ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
        if (status != ACL_SUCCESS) throw std::runtime_error("PLE copy failed");
      }
#endif
    };

    if (state_len > 0) {
      copy_rows(state.data(), st_raw_p, C * state_len * st_elem, 0);

      // View st_raw as [B, state_len, C] with strides {C * state_len, 1, state_len}
      auto t_st_t = ascend::qwen4::MakeStridedTensor(
          {B, state_len, C}, {C * state_len, 1, state_len}, st_adt, st_raw_p);
      auto t_x_prefix = ascend::qwen4::MakeStridedTensor(
          {B, state_len, C}, {pad_len * C, C, 1}, ACL_FLOAT, x_pad_p, 0);
      if (state.dtype() == DataType::kFloat32) {
        ascend::qwen4::RunCopy(t_x_prefix, t_st_t, stream);
      } else {
        ascend::qwen4::RunCast(t_st_t, ACL_FLOAT, t_x_prefix, stream);
      }
    }

    // 2. Copy/cast input [B, S, C] -> x_pad[:, state_len : state_len + S, :]
    {
      auto t_in = ascend::qwen4::MakeStridedTensor(
          {B, S, C},
          {static_cast<int64_t>(input.strides()[0]),
           static_cast<int64_t>(input.strides()[1]),
           static_cast<int64_t>(input.strides()[2])},
          ascend::ToAclDtype(input.dtype()), const_cast<void*>(input.data()));
      auto t_x_body = ascend::qwen4::MakeStridedTensor(
          {B, S, C}, {pad_len * C, C, 1}, ACL_FLOAT, x_pad_p, state_len * C);
      if (input.dtype() == DataType::kFloat32) {
        ascend::qwen4::RunCopy(t_x_body, t_in, stream);
      } else {
        ascend::qwen4::RunCast(t_in, ACL_FLOAT, t_x_body, stream);
      }
    }

    // 3. Cast weight [C, 1, ksz] viewed as [ksz, C] -> w_f32 [ksz, C]
    {
      auto t_w_in = ascend::qwen4::MakeStridedTensor(
          {ksz, C},
          {static_cast<int64_t>(weight.strides()[2]),
           static_cast<int64_t>(weight.strides()[0])},
          ascend::ToAclDtype(weight.dtype()), const_cast<void*>(weight.data()));
      auto t_w_f32 = ascend::qwen4::MakeContigTensor({ksz, C}, ACL_FLOAT, w_f32_p);
      if (weight.dtype() == DataType::kFloat32) {
        ascend::qwen4::RunCopy(t_w_f32, t_w_in, stream);
      } else {
        ascend::qwen4::RunCast(t_w_in, ACL_FLOAT, t_w_f32, stream);
      }
    }

    // 4. Dilated depthwise conv1d across ksz taps in FP32
    auto t_acc = ascend::qwen4::MakeContigTensor({B, S, C}, ACL_FLOAT, acc_p);
    auto t_prod = ascend::qwen4::MakeContigTensor({B, S, C}, ACL_FLOAT, prod_p);
    for (int64_t j = 0; j < ksz; ++j) {
      auto t_x_tap = ascend::qwen4::MakeStridedTensor(
          {B, S, C}, {pad_len * C, C, 1}, ACL_FLOAT, x_pad_p, (j * dilation) * C);
      auto t_w_tap = ascend::qwen4::MakeStridedTensor(
          {1, 1, C}, {C, C, 1}, ACL_FLOAT, w_f32_p, j * C);
      if (j == 0) {
        ascend::qwen4::RunMul(t_x_tap, t_w_tap, t_acc, stream);
      } else {
        ascend::qwen4::RunMul(t_x_tap, t_w_tap, t_prod, stream);
        ascend::qwen4::RunAdd(t_acc, t_prod, 1.0f, t_acc, stream);
      }
    }

    // 5. Cast acc -> out [B, S, C]
    {
      void* result = acc_p;
      if (out.dtype() != DataType::kFloat32) {
        result = prod_p;
        auto t_out = ascend::qwen4::MakeContigTensor(
            {B, S, C}, st_adt, result);
        ascend::qwen4::RunCast(t_acc, st_adt, t_out, stream);
      }
      copy_rows(result, out.data(), S * C * st_elem, 2);
    }

    // 6. Write back final state: x_pad[:, S : S + state_len, :] -> [B, C, state_len] -> pool[final_indices]
    if (state_len > 0) {
      auto t_x_tail_t = ascend::qwen4::MakeStridedTensor(
          {B, C, state_len}, {pad_len * C, 1, C}, ACL_FLOAT, x_pad_p, S * C);
      auto t_st_new = ascend::qwen4::MakeContigTensor({B, C, state_len}, st_adt, st_raw_p);
      if (state.dtype() == DataType::kFloat32) {
        ascend::qwen4::RunCopy(t_st_new, t_x_tail_t, stream);
      } else {
        ascend::qwen4::RunCast(t_x_tail_t, st_adt, t_st_new, stream);
      }
      copy_rows(st_raw_p, state.data(), C * state_len * st_elem, 1);
    }
  }
};

}  // namespace infini::ops

#endif
