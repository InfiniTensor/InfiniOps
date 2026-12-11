#pragma once

#include <infini/ops/runtime.h>

#include <cstdint>
#include <optional>

namespace infini::ops::ascend::bsh {

inline constexpr char provider_id[] = "pilot.ascend.cann82.flash_attn_varlen_bsh.0";

// Both entry points validate their public metadata before testing this layout.
INFINIOPS_INTERNAL bool supports(const Tensor &q, const Tensor &k, const Tensor &v,
                                const Tensor &cq, const Tensor &ck,
                                const std::optional<Tensor> &pages, int64_t max_q, int64_t max_k,
                                std::optional<double> scale, bool causal,
                                const std::vector<int64_t> &window, const Tensor &out);

INFINIOPS_INTERNAL void submit(void *stream, const Tensor &q, const Tensor &k, const Tensor &v,
                               const Tensor &cq, const Tensor &ck,
                               const std::optional<Tensor> &pages, int64_t max_q, int64_t max_k,
                               std::optional<double> scale, bool causal,
                               const std::vector<int64_t> &window, const Tensor &out);

} // namespace infini::ops::ascend::bsh
