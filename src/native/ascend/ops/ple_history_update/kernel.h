#ifndef INFINI_OPS_ASCEND_PLE_HISTORY_UPDATE_KERNEL_H_
#define INFINI_OPS_ASCEND_PLE_HISTORY_UPDATE_KERNEL_H_

#include <cstddef>
#include <cstdint>

#include "acl/acl.h"
#include "base/ple_history_update.h"
#include "native/ascend/common.h"
#include "native/ascend/qwen4_aclnn_utils_.h"
#include "native/ascend/qwen4_host_utils_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<PleHistoryUpdate, Device::Type::kAscend>
    : public PleHistoryUpdate {
 public:
  Operator(Tensor history, const Tensor ids, const Tensor init_indices,
           const Tensor final_indices, int64_t sequence)
      : PleHistoryUpdate(history, ids, init_indices, final_indices, sequence) {}

  bool capture_safe() const override { return true; }

  void operator()(Tensor history, const Tensor ids, const Tensor init_indices,
                  const Tensor final_indices,
                  int64_t sequence) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    const int64_t pool = static_cast<int64_t>(history.size(0));
    const int64_t width = static_cast<int64_t>(history.size(1));
    const int64_t batch = static_cast<int64_t>(init_indices.numel());
    if (batch <= 0 || width <= 0 || sequence <= 0) return;

    const aclDataType h_adt = ascend::ToAclDtype(history.dtype());
    const size_t h_elem = ascend::qwen4::ElemBytes(history.dtype());
    const size_t row_b = ascend::qwen4::Align256(static_cast<size_t>(batch * width) * h_elem);

    auto& ws = ascend::GetWorkspacePool().Ensure(stream, 2 * row_b, "qwen4_tmp");
    void* old_p = ws.buf;
    void* new_p = static_cast<uint8_t*>(ws.buf) + row_b;

    auto t_pool = ascend::qwen4::MakeStridedTensor(
        {pool, width},
        {static_cast<int64_t>(history.strides()[0]),
         static_cast<int64_t>(history.strides()[1])},
        h_adt, history.data());
    auto t_new = ascend::qwen4::MakeContigTensor({batch, width}, h_adt, new_p);

    if (sequence >= width) {
      auto t_ids_tail = ascend::qwen4::MakeStridedTensor(
          {batch, width}, {sequence, 1}, ascend::ToAclDtype(ids.dtype()),
          const_cast<void*>(ids.data()), sequence - width);
      if (ids.dtype() == history.dtype()) {
        ascend::qwen4::RunCopy(t_new, t_ids_tail, stream);
      } else {
        ascend::qwen4::RunCast(t_ids_tail, h_adt, t_new, stream);
      }
    } else {
      auto t_init_idx = ascend::qwen4::MakeStridedTensor(
          {batch}, {static_cast<int64_t>(init_indices.strides()[0])},
          ascend::ToAclDtype(init_indices.dtype()),
          const_cast<void*>(init_indices.data()));
      auto t_old = ascend::qwen4::MakeContigTensor({batch, width}, h_adt, old_p);
      ascend::qwen4::RunIndexSelect(t_pool, 0, t_init_idx, t_old, stream);

      const int64_t keep = width - sequence;
      auto t_old_tail = ascend::qwen4::MakeStridedTensor(
          {batch, keep}, {width, 1}, h_adt, old_p, sequence);
      auto t_new_head = ascend::qwen4::MakeStridedTensor(
          {batch, keep}, {width, 1}, h_adt, new_p, 0);
      ascend::qwen4::RunCopy(t_new_head, t_old_tail, stream);

      auto t_ids_all = ascend::qwen4::MakeStridedTensor(
          {batch, sequence}, {sequence, 1}, ascend::ToAclDtype(ids.dtype()),
          const_cast<void*>(ids.data()), 0);
      auto t_new_tail = ascend::qwen4::MakeStridedTensor(
          {batch, sequence}, {width, 1}, h_adt, new_p, keep);
      if (ids.dtype() == history.dtype()) {
        ascend::qwen4::RunCopy(t_new_tail, t_ids_all, stream);
      } else {
        ascend::qwen4::RunCast(t_ids_all, h_adt, t_new_tail, stream);
      }
    }

    auto t_final_idx = ascend::qwen4::MakeStridedTensor(
        {batch}, {static_cast<int64_t>(final_indices.strides()[0])},
        ascend::ToAclDtype(final_indices.dtype()),
        const_cast<void*>(final_indices.data()));
    ascend::qwen4::RunInplaceIndexCopy(t_pool, 0, t_final_idx, t_new, stream);
  }
};

}  // namespace infini::ops

#endif
