#ifndef INFINI_OPS_ASCEND_MROPE_KERNEL_H_
#define INFINI_OPS_ASCEND_MROPE_KERNEL_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "acl/acl.h"
#include "aclrtlaunch_qwen4_mrope_bf16.h"
#include "base/mrope.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/qwen4_aclnn_utils_.h"
#include "native/ascend/qwen4_host_utils_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<Mrope, Device::Type::kAscend> : public Mrope {
 public:
  Operator(const Tensor q, const Tensor k, const Tensor cos, const Tensor sin,
           const Tensor p, int head, int rot, int st, int sh, int sw,
           bool interleaved, Tensor qo, Tensor ko)
      : Mrope(q, k, cos, sin, p, head, rot, st, sh, sw, interleaved, qo, ko),
        half_(static_cast<size_t>(rot) / 2) {
    if (half_ > 0) {
      std::vector<int64_t> axis_h(half_);
      for (size_t i = 0; i < half_; ++i) {
        axis_h[i] = interleaved
                        ? (i % 3 == 1 && i < static_cast<size_t>(sh) * 3 ? 1
                           : i % 3 == 2 && i < static_cast<size_t>(sw) * 3 ? 2
                                                                            : 0)
                        : (i < static_cast<size_t>(st) ? 0
                           : i < static_cast<size_t>(st + sh) ? 1
                                                              : 2);
      }
      const size_t bytes = half_ * sizeof(int64_t);
      ascend::CheckAcl(
          aclrtMalloc(&axis_dev_, bytes, ACL_MEM_MALLOC_NORMAL_ONLY),
          "Mrope axis_dev malloc");
      ascend::CheckAcl(
          aclrtMemcpy(axis_dev_, bytes, axis_h.data(), bytes,
                      ACL_MEMCPY_HOST_TO_DEVICE),
          "Mrope axis_dev H2D");
    }
  }

  ~Operator() {
    if (axis_dev_ && ascend::IsAclRuntimeAlive()) {
      aclrtFree(axis_dev_);
      axis_dev_ = nullptr;
    }
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor q, const Tensor k, const Tensor cos,
                  const Tensor sin, const Tensor p, int head, int rot, int st,
                  int sh, int sw, bool interleaved, Tensor qo,
                  Tensor ko) const override {
    (void)st;
    (void)sh;
    (void)sw;
    (void)interleaved;
    auto stream = static_cast<aclrtStream>(stream_);
    const size_t tokens = q.size(0);
    if (tokens == 0) return;

    const DataType dt = q.dtype();
    const DataType cs_dt = cos.dtype();
    const DataType sn_dt = sin.dtype();
    const size_t elem = ascend::qwen4::ElemBytes(dt);
    const size_t cs_elem = ascend::qwen4::ElemBytes(cs_dt);
    const size_t sn_elem = ascend::qwen4::ElemBytes(sn_dt);
    const size_t qheads = q.size(1) / static_cast<size_t>(head);
    const size_t kheads = k.size(1) / static_cast<size_t>(head);
    const size_t half = static_cast<size_t>(rot) / 2;
    const int64_t qs = static_cast<int64_t>(q.stride(0));
    const int64_t ks = static_cast<int64_t>(k.stride(0));
    const int64_t qos = static_cast<int64_t>(qo.stride(0));
    const int64_t kos = static_cast<int64_t>(ko.stride(0));
    const int64_t cs = static_cast<int64_t>(cos.stride(0));
    const int64_t ss = static_cast<int64_t>(sin.stride(0));

    if (dt == DataType::kBFloat16 && k.dtype() == DataType::kBFloat16 &&
        qo.dtype() == DataType::kBFloat16 &&
        ko.dtype() == DataType::kBFloat16 &&
        (cs_dt == DataType::kBFloat16 || cs_dt == DataType::kFloat32) &&
        (sn_dt == DataType::kBFloat16 || sn_dt == DataType::kFloat32) &&
        (p.dtype() == DataType::kInt32 || p.dtype() == DataType::kInt64) &&
        (p.ndim() == 1 || (p.ndim() == 2 && axis_dev_ != nullptr)) &&
        head > 0 && head <= 512 && (head % 16 == 0) && rot > 0 && rot <= head &&
        (rot % 2 == 0) && half <= 128 && q.stride(1) == 1 && k.stride(1) == 1 &&
        qo.stride(1) == 1 && ko.stride(1) == 1 && cos.stride(1) == 1 &&
        sin.stride(1) == 1 && (qos % 16 == 0) && (kos % 16 == 0)) {
      const int64_t total_items =
          static_cast<int64_t>(tokens * (qheads + kheads));
      if (total_items == 0) return;
      const uint32_t block_dim =
          static_cast<uint32_t>(std::min<int64_t>(48, total_items));
      const auto ret = aclrtlaunch_qwen4_mrope_bf16(
          block_dim, stream, const_cast<void*>(q.data()),
          const_cast<void*>(k.data()), const_cast<void*>(cos.data()),
          const_cast<void*>(sin.data()), const_cast<void*>(p.data()), axis_dev_,
          qo.data(), ko.data(), static_cast<int64_t>(tokens),
          static_cast<int64_t>(qheads), static_cast<int64_t>(kheads),
          static_cast<int64_t>(head), static_cast<int64_t>(half), qs, ks, qos,
          kos, cs, ss, static_cast<int64_t>(cos.size(0)),
          static_cast<int64_t>(p.ndim()), static_cast<int64_t>(p.stride(0)),
          p.ndim() == 2 ? static_cast<int64_t>(p.stride(1)) : 1,
          (p.dtype() == DataType::kInt32) ? 1 : 0,
          (cs_dt == DataType::kFloat32) ? 1 : 0,
          (sn_dt == DataType::kFloat32) ? 1 : 0);
      ascend::CheckAcl(ret, "qwen4_mrope_bf16 execution");
      return;
    }

    const aclDataType q_adt = ascend::ToAclDtype(dt);
    const aclDataType c_adt = ascend::ToAclDtype(cs_dt);
    const aclDataType s_adt = ascend::ToAclDtype(sn_dt);
    const aclDataType p_adt = ascend::ToAclDtype(p.dtype());

    const size_t max_heads = std::max(qheads, kheads);
    const size_t cs_row_bytes = ascend::qwen4::Align256(tokens * half * cs_elem);
    const size_t sn_row_bytes = ascend::qwen4::Align256(tokens * half * sn_elem);
    const size_t cs3_bytes = p.ndim() == 2 ? ascend::qwen4::Align256(3 * tokens * half * cs_elem) : 0;
    const size_t sn3_bytes = p.ndim() == 2 ? ascend::qwen4::Align256(3 * tokens * half * sn_elem) : 0;
    const size_t p_flat_bytes = p.ndim() == 2 ? ascend::qwen4::Align256(3 * tokens * ascend::qwen4::ElemBytes(p.dtype())) : 0;
    const size_t ax_bytes = (p.ndim() == 2 && tokens > 1) ? ascend::qwen4::Align256(tokens * half * sizeof(int64_t)) : 0;
    const size_t c_q_bytes = ascend::qwen4::Align256(tokens * half * elem);
    const size_t rot_buf_bytes = ascend::qwen4::Align256(tokens * max_heads * half * elem);
    const size_t total_tmp =
        cs_row_bytes + sn_row_bytes + cs3_bytes + sn3_bytes + p_flat_bytes +
        ax_bytes + 2 * c_q_bytes + 4 * rot_buf_bytes;

    auto& tmp = ascend::GetWorkspacePool().Ensure(stream, total_tmp, "qwen4_tmp");
    auto* ptr = static_cast<uint8_t*>(tmp.buf);
    auto alloc = [&](size_t bytes) -> void* {
      void* p_out = ptr;
      ptr += bytes;
      return p_out;
    };

    void* cos_sel_ptr = alloc(cs_row_bytes);
    void* sin_sel_ptr = alloc(sn_row_bytes);
    void* cos3_ptr = alloc(cs3_bytes);
    void* sin3_ptr = alloc(sn3_bytes);
    void* p_flat_ptr = alloc(p_flat_bytes);
    void* ax_ptr = alloc(ax_bytes);
    void* cos_q_ptr = alloc(c_q_bytes);
    void* sin_q_ptr = alloc(c_q_bytes);
    void* buf0_ptr = alloc(rot_buf_bytes);
    void* buf1_ptr = alloc(rot_buf_bytes);
    void* xo_ptr = alloc(rot_buf_bytes);
    void* yo_ptr = alloc(rot_buf_bytes);

    auto t_cos_tbl = ascend::qwen4::MakeStridedTensor(
        {static_cast<int64_t>(cos.size(0)), static_cast<int64_t>(half)},
        {cs, 1}, c_adt, const_cast<void*>(cos.data()));
    auto t_sin_tbl = ascend::qwen4::MakeStridedTensor(
        {static_cast<int64_t>(sin.size(0)), static_cast<int64_t>(half)},
        {ss, 1}, s_adt, const_cast<void*>(sin.data()));

    if (p.ndim() == 1) {
      auto t_p = ascend::qwen4::MakeStridedTensor(
          {static_cast<int64_t>(tokens)}, {static_cast<int64_t>(p.stride(0))},
          p_adt, const_cast<void*>(p.data()));
      auto t_cos_sel = ascend::qwen4::MakeContigTensor(
          {static_cast<int64_t>(tokens), static_cast<int64_t>(half)}, c_adt, cos_sel_ptr);
      auto t_sin_sel = ascend::qwen4::MakeContigTensor(
          {static_cast<int64_t>(tokens), static_cast<int64_t>(half)}, s_adt, sin_sel_ptr);
      ascend::qwen4::RunIndexSelect(t_cos_tbl, 0, t_p, t_cos_sel, stream);
      ascend::qwen4::RunIndexSelect(t_sin_tbl, 0, t_p, t_sin_sel, stream);
    } else {
      // 2D p [3, tokens]: pure NPU IndexSelect + Gather along axis 0 (capture-safe!)
      void* p_use = const_cast<void*>(p.data());
      if (!p.IsContiguous()) {
        auto t_p2d = ascend::qwen4::MakeStridedTensor(
            {3, static_cast<int64_t>(tokens)},
            {static_cast<int64_t>(p.stride(0)), static_cast<int64_t>(p.stride(1))},
            p_adt, const_cast<void*>(p.data()));
        auto t_p2d_c = ascend::qwen4::MakeContigTensor(
            {3, static_cast<int64_t>(tokens)}, p_adt, p_flat_ptr);
        ascend::qwen4::RunCopy(t_p2d_c, t_p2d, stream);
        p_use = p_flat_ptr;
      }
      auto t_p_flat = ascend::qwen4::MakeContigTensor(
          {static_cast<int64_t>(3 * tokens)}, p_adt, p_use);
      auto t_cos3_2d = ascend::qwen4::MakeContigTensor(
          {static_cast<int64_t>(3 * tokens), static_cast<int64_t>(half)}, c_adt, cos3_ptr);
      auto t_sin3_2d = ascend::qwen4::MakeContigTensor(
          {static_cast<int64_t>(3 * tokens), static_cast<int64_t>(half)}, s_adt, sin3_ptr);
      ascend::qwen4::RunIndexSelect(t_cos_tbl, 0, t_p_flat, t_cos3_2d, stream);
      ascend::qwen4::RunIndexSelect(t_sin_tbl, 0, t_p_flat, t_sin3_2d, stream);

      void* idx_use = axis_dev_;
      if (tokens > 1) {
        auto t_ax_bcast = ascend::qwen4::MakeStridedTensor(
            {1, static_cast<int64_t>(tokens), static_cast<int64_t>(half)},
            {0, 0, 1}, ACL_INT64, axis_dev_);
        auto t_ax_c = ascend::qwen4::MakeContigTensor(
            {1, static_cast<int64_t>(tokens), static_cast<int64_t>(half)},
            ACL_INT64, ax_ptr);
        ascend::qwen4::RunCopy(t_ax_c, t_ax_bcast, stream);
        idx_use = ax_ptr;
      }
      auto t_idx3 = ascend::qwen4::MakeContigTensor(
          {1, static_cast<int64_t>(tokens), static_cast<int64_t>(half)},
          ACL_INT64, idx_use);
      auto t_cos3_3d = ascend::qwen4::MakeContigTensor(
          {3, static_cast<int64_t>(tokens), static_cast<int64_t>(half)}, c_adt, cos3_ptr);
      auto t_sin3_3d = ascend::qwen4::MakeContigTensor(
          {3, static_cast<int64_t>(tokens), static_cast<int64_t>(half)}, s_adt, sin3_ptr);
      auto t_cos_g = ascend::qwen4::MakeContigTensor(
          {1, static_cast<int64_t>(tokens), static_cast<int64_t>(half)}, c_adt, cos_sel_ptr);
      auto t_sin_g = ascend::qwen4::MakeContigTensor(
          {1, static_cast<int64_t>(tokens), static_cast<int64_t>(half)}, s_adt, sin_sel_ptr);
      ascend::qwen4::RunGather(t_cos3_3d, 0, t_idx3, t_cos_g, stream);
      ascend::qwen4::RunGather(t_sin3_3d, 0, t_idx3, t_sin_g, stream);
    }

    void* final_cos_ptr = cos_sel_ptr;
    void* final_sin_ptr = sin_sel_ptr;
    if (cs_dt != dt) {
      auto t_cos_sel = ascend::qwen4::MakeContigTensor(
          {static_cast<int64_t>(tokens), static_cast<int64_t>(half)}, c_adt, cos_sel_ptr);
      auto t_cos_q = ascend::qwen4::MakeContigTensor(
          {static_cast<int64_t>(tokens), static_cast<int64_t>(half)}, q_adt, cos_q_ptr);
      ascend::qwen4::RunCast(t_cos_sel, q_adt, t_cos_q, stream);
      final_cos_ptr = cos_q_ptr;
    }
    if (sn_dt != dt) {
      auto t_sin_sel = ascend::qwen4::MakeContigTensor(
          {static_cast<int64_t>(tokens), static_cast<int64_t>(half)}, s_adt, sin_sel_ptr);
      auto t_sin_q = ascend::qwen4::MakeContigTensor(
          {static_cast<int64_t>(tokens), static_cast<int64_t>(half)}, q_adt, sin_q_ptr);
      ascend::qwen4::RunCast(t_sin_sel, q_adt, t_sin_q, stream);
      final_sin_ptr = sin_q_ptr;
    }

    auto t_cos_b = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(tokens), 1, static_cast<int64_t>(half)}, q_adt, final_cos_ptr);
    auto t_sin_b = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(tokens), 1, static_cast<int64_t>(half)}, q_adt, final_sin_ptr);

    auto rotate_npu = [&](const void* in_ptr, void* out_ptr, size_t heads,
                          int64_t in_s, int64_t out_s) {
      std::vector<int64_t> sh3 = {static_cast<int64_t>(tokens),
                                  static_cast<int64_t>(heads),
                                  static_cast<int64_t>(half)};
      auto t_x = ascend::qwen4::MakeStridedTensor(
          sh3, {in_s, static_cast<int64_t>(head), 1}, q_adt,
          const_cast<void*>(in_ptr), 0);
      auto t_y = ascend::qwen4::MakeStridedTensor(
          sh3, {in_s, static_cast<int64_t>(head), 1}, q_adt,
          const_cast<void*>(in_ptr), static_cast<int64_t>(half));

      auto t_b0 = ascend::qwen4::MakeContigTensor(sh3, q_adt, buf0_ptr);
      auto t_b1 = ascend::qwen4::MakeContigTensor(sh3, q_adt, buf1_ptr);
      auto t_xo = ascend::qwen4::MakeContigTensor(sh3, q_adt, xo_ptr);
      auto t_yo = ascend::qwen4::MakeContigTensor(sh3, q_adt, yo_ptr);

      ascend::qwen4::RunMul(t_x, t_cos_b, t_b0, stream);
      ascend::qwen4::RunMul(t_y, t_sin_b, t_b1, stream);
      ascend::qwen4::RunSub(t_b0, t_b1, 1.0f, t_xo, stream);

      ascend::qwen4::RunMul(t_y, t_cos_b, t_b0, stream);
      ascend::qwen4::RunMul(t_x, t_sin_b, t_b1, stream);
      ascend::qwen4::RunAdd(t_b0, t_b1, 1.0f, t_yo, stream);

      auto t_out_x = ascend::qwen4::MakeStridedTensor(
          sh3, {out_s, static_cast<int64_t>(head), 1}, q_adt, out_ptr, 0);
      auto t_out_y = ascend::qwen4::MakeStridedTensor(
          sh3, {out_s, static_cast<int64_t>(head), 1}, q_adt, out_ptr,
          static_cast<int64_t>(half));
      ascend::qwen4::RunCopy(t_out_x, t_xo, stream);
      ascend::qwen4::RunCopy(t_out_y, t_yo, stream);

      if (out_ptr != in_ptr && static_cast<size_t>(rot) < static_cast<size_t>(head)) {
        std::vector<int64_t> tail_sh = {
            static_cast<int64_t>(tokens), static_cast<int64_t>(heads),
            static_cast<int64_t>(head - rot)};
        auto t_in_tail = ascend::qwen4::MakeStridedTensor(
            tail_sh, {in_s, static_cast<int64_t>(head), 1}, q_adt,
            const_cast<void*>(in_ptr), static_cast<int64_t>(rot));
        auto t_out_tail = ascend::qwen4::MakeStridedTensor(
            tail_sh, {out_s, static_cast<int64_t>(head), 1}, q_adt, out_ptr,
            static_cast<int64_t>(rot));
        ascend::qwen4::RunCopy(t_out_tail, t_in_tail, stream);
      }
    };

    rotate_npu(q.data(), qo.data(), qheads, qs, qos);
    rotate_npu(k.data(), ko.data(), kheads, ks, kos);
  }

 private:
  size_t half_{0};
  void* axis_dev_{nullptr};
};

}  // namespace infini::ops

#endif
