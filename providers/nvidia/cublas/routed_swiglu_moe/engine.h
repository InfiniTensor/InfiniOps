#pragma once

#include "../../cuda/common/moe_device_guard.h"
#include "../common/handle_owner.h"
#include "submission.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <utility>

namespace infini::ops::nvidia_routed_swiglu_moe {

// References are scoped to a call; the prepared execution never retains them.
struct Operands {
  const Tensor &output, &hidden, &ids, &weights;
  const std::vector<Tensor> &gate, &up, &down;
};

inline Support qualify(const Context &ctx, const Geometry &g, const Operands &a) {
  constexpr auto limit = std::size_t(std::numeric_limits<std::int32_t>::max());
  if (ctx.device.type() != Device::Type::kNvidia || !g.topk || g.topk > limit ||
      g.num_experts > limit || g.hidden_size > limit || g.intermediate_size > limit ||
      g.ntokens > limit / g.topk)
    return Support::No("cuBLAS MoE requires NVIDIA and bounded int32 launch dimensions");
  const auto routes = g.ntokens * g.topk;
  if ((routes && (g.hidden_size > limit / routes || g.intermediate_size > limit / routes)) ||
      !supports_layout(a.hidden, a.gate, a.up, a.down, g.intermediate_size))
    return Support::No("cuBLAS MoE expert inputs exceed layout or launch limits");
  const auto workspace = reinterpret_cast<std::uintptr_t>(ctx.workspace);
  if (g.ntokens && workspace % 256)
    return Support::No("cuBLAS MoE workspace must be 256-byte aligned");
  const auto required = g.ntokens && workspace ? workspace_size(g) : 0;
  const auto supported = [&](const Tensor &t) {
    const auto item = t.element_size(), count = t.numel();
    const auto addr = reinterpret_cast<std::uintptr_t>(t.data());
    if (t.device() != ctx.device || !t.IsContiguous() ||
        (count && (!addr || addr % item || count > std::numeric_limits<std::size_t>::max() / item)))
      return false;
    return !required || !count || (workspace <= addr ? addr - workspace >= required
                                                      : workspace - addr >= count * item);
  };
  for (const auto *t : {&a.output, &a.hidden, &a.ids, &a.weights}) {
    if (!supported(*t))
      return Support::No("cuBLAS MoE requires aligned contiguous operands and disjoint workspace");
  }
  for (const auto *list : {&a.gate, &a.up, &a.down}) {
    for (const auto &t : *list) {
      if (!supported(t))
        return Support::No("cuBLAS MoE requires aligned contiguous expert matrices and disjoint workspace");
    }
  }
  return Support::Yes();
}

class Execution {
public:
  static Execution prepare(int device, const Geometry &geometry) {
    const auto bytes = workspace_size(geometry);
    auto owner = NvidiaGemmHandle::Acquire(device);
    return Execution(geometry, bytes, std::move(owner));
  }

  std::size_t workspace_size_in_bytes() const { return bytes_; }

  template <class Bind>
  void run(int device, cudaStream_t stream, void *workspace, std::size_t available,
                  Bind &&bind) const {
    MoeDeviceGuard guard(device);
    if (!geometry_.ntokens)
      return;
    submit(stream, workspace, available, geometry_, std::forward<Bind>(bind)(), *blas_);
  }

private:
  Execution(const Geometry &geometry, std::size_t bytes, std::shared_ptr<NvidiaGemmHandle> owner)
      : geometry_(geometry), bytes_(bytes), blas_(std::move(owner)) {}

  const Geometry geometry_;
  const std::size_t bytes_;
  const std::shared_ptr<NvidiaGemmHandle> blas_;
};

} // namespace infini::ops::nvidia_routed_swiglu_moe
