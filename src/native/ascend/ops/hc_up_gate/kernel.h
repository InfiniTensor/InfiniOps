#ifndef INFINI_OPS_ASCEND_HC_UP_GATE_KERNEL_H_
#define INFINI_OPS_ASCEND_HC_UP_GATE_KERNEL_H_

#include <cmath>
#include <cstddef>
#include <vector>

#include "acl/acl.h"
#include "base/hc_up_gate.h"
#include "native/ascend/common.h"
#include "native/ascend/qwen4_aclnn_utils_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<HcUpGate, Device::Type::kAscend> : public HcUpGate {
 public:
  Operator(const Tensor down, const Tensor weight, const Tensor normed,
           const Tensor inject_logits, size_t hidden_size, size_t hc_count,
           Tensor mixed_out, Tensor inject_out)
      : HcUpGate(down, weight, normed, inject_logits, hidden_size, hc_count,
                 mixed_out, inject_out) {}

  bool capture_safe() const override { return false; }

  void operator()(const Tensor down, const Tensor weight, const Tensor normed,
                  const Tensor inject_logits, size_t hidden_size,
                  size_t hc_count, Tensor mixed_out,
                  Tensor inject_out) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    const DataType dt = down.dtype();
    const size_t elem = down.element_size();
    const size_t lowrank = down.size(-1);
    const size_t rows = down.numel() / lowrank;
    const size_t down_stride = static_cast<size_t>(down.stride(-2));
    const size_t inj_stride = static_cast<size_t>(inject_logits.stride(-2));
    const size_t hc_h = hc_count * hidden_size;

    if (!rows) return;
    using namespace ascend::qwen4;
    const auto type = ascend::ToAclDtype(dt);
    const int64_t n = rows, rank = lowrank, width = hc_h;
    const int64_t groups = hc_count, h = hidden_size;
    const size_t a = Align256(rows * lowrank * elem);
    const size_t b = Align256(rows * hc_h * elem);
    const size_t c = Align256(rows * hc_count * elem);
    auto* mem = static_cast<uint8_t*>(ascend::GetWorkspacePool().Ensure(
        stream, a + 2 * b + c, "hc_up_gate").buf);
    auto d = MakeStridedTensor({n, rank}, {static_cast<int64_t>(down_stride), 1},
                               type, const_cast<void*>(down.data()));
    auto act = MakeContigTensor({n, rank}, type, mem);
    auto wt = MakeStridedTensor({rank, width}, {1, rank}, type,
                                const_cast<void*>(weight.data()));
    auto up = MakeContigTensor({n, width}, type, mem + a);
    auto gate = MakeContigTensor({n, width}, type, mem + a + b);
    auto norm = MakeContigTensor({n, width}, type, const_cast<void*>(normed.data()));
    RunSilu(d, act, stream);
    RunMatmul(act, wt, up, stream);
    RunSigmoid(up, gate, stream);
    RunMul(gate, norm, up, stream);
    auto product = MakeContigTensor({n, groups, h}, type, mem + a);
    auto mixed = MakeContigTensor({n, h}, type, mixed_out.data());
    RunMean(product, {1}, false, type, mixed, stream);
    auto logits = MakeStridedTensor({n, groups}, {static_cast<int64_t>(inj_stride), 1},
                                    type, const_cast<void*>(inject_logits.data()));
    auto sig = MakeContigTensor({n, groups}, type, mem + a + 2 * b);
    auto inj = MakeContigTensor({n, groups}, type, inject_out.data());
    RunSigmoid(logits, sig, stream);
    RunMuls(sig, 2.0f, inj, stream);
  }
};

}  // namespace infini::ops

#endif
