#pragma once
#include <stdexcept>

#include "base/select_mtp_rows.h"
#include "native/cambricon/common.h"
namespace infini::ops {
void CambriconSelectMtpRowsLaunch(cnrtQueue_t queue, Tensor tokens,
                                  Tensor target, Tensor proposal, Tensor hidden,
                                  Tensor positions, Tensor slots, Tensor tables,
                                  Tensor ids, Tensor selected, Tensor pos,
                                  Tensor slot, Tensor blocks, Tensor lengths);
template <>
class Operator<SelectMtpRows, Device::Type::kCambricon> : public SelectMtpRows {
 public:
  static bool supports(Tensor tokens, Tensor target, Tensor proposal,
                       Tensor hidden, Tensor positions, Tensor slots,
                       Tensor tables, Tensor ids, Tensor selected, Tensor pos,
                       Tensor slot, Tensor blocks, Tensor lengths) {
    const auto device = tokens.device();
    if (device.type() != Device::Type::kCambricon || device.index() < 0 ||
        tables.ndim() != 2 || hidden.ndim() != 2)
      return false;
    for (const auto& t : {tokens, target, proposal, hidden, positions, slots,
                          tables, ids, selected, pos, slot, blocks, lengths})
      if (t.device() != device || !t.IsContiguous() || !t.data() || !t.numel())
        return false;
    const auto n = tokens.numel(), m = n / 3;
    for (const auto& t : {tokens, target, proposal, positions, slots})
      if (t.dtype() != DataType::kInt64 || t.numel() != n) return false;
    for (const auto& t : {ids, pos, slot})
      if (t.dtype() != DataType::kInt64 || t.numel() != m) return false;
    return n % 3 == 0 && n <= 192 && tables.size(0) == n &&
           tables.size(1) <= 256 && hidden.size(0) == n &&
           hidden.size(1) == 16384 && hidden.dtype() == DataType::kBFloat16 &&
           selected.dtype() == hidden.dtype() &&
           selected.numel() == m * 16384 &&
           tables.dtype() == DataType::kInt32 &&
           blocks.dtype() == tables.dtype() &&
           blocks.numel() == m * tables.size(1) &&
           lengths.dtype() == DataType::kInt32 && lengths.numel() == m;
  }
  Operator(Tensor tokens, Tensor target, Tensor proposal, Tensor hidden,
           Tensor positions, Tensor slots, Tensor tables, Tensor ids,
           Tensor selected, Tensor pos, Tensor slot, Tensor blocks,
           Tensor lengths)
      : SelectMtpRows(tokens, target, proposal, hidden, positions, slots,
                      tables, ids, selected, pos, slot, blocks, lengths),
        device_(tokens.device()) {}
  bool capture_safe() const override { return true; }
  void operator()(Tensor tokens, Tensor target, Tensor proposal, Tensor hidden,
                  Tensor positions, Tensor slots, Tensor tables, Tensor ids,
                  Tensor selected, Tensor pos, Tensor slot, Tensor blocks,
                  Tensor lengths) const override {
    if (tokens.device() != device_ ||
        !supports(tokens, target, proposal, hidden, positions, slots, tables,
                  ids, selected, pos, slot, blocks, lengths))
      throw std::invalid_argument("Unsupported MTP selection inputs");
    CambriconSelectMtpRowsLaunch(
        static_cast<cnrtQueue_t>(stream_), tokens, target, proposal, hidden,
        positions, slots, tables, ids, selected, pos, slot, blocks, lengths);
    CNRT_CHECK(cnrtGetLastError());
  }

 private:
  Device device_;
};
}  // namespace infini::ops
