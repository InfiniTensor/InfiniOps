#pragma once

#include "base/moe_fused_dense.h"

namespace infini::ops {

template <>
class Operator<MoeFusedDense, Device::Type::kHygon, 0> final : public MoeFusedDense {
public:
    using MoeFusedDense::MoeFusedDense;

    static bool supports(
        Tensor output, const Tensor hidden, const Tensor w13, const Tensor w2,
        const Tensor weights, const Tensor ids, const Tensor sorted,
        const Tensor experts, const Tensor total, size_t block_size,
        const std::optional<Tensor> bias1 = std::nullopt,
        const std::optional<Tensor> bias2 = std::nullopt) {
        return !bias1 && !bias2
            && MoeFusedDense::supports(output, hidden, w13, w2, weights, ids, sorted,
                                        experts, total, block_size, bias1, bias2)
            && (hidden.size(0) <= 256
#if __has_include("split09_images.h") && __has_include("experts09_images.h")
             ||
                (hidden.size(0) <= 4096 && hidden.size(1)==4096 &&
                 w2.size(2)==192 && w13.size(0)==128 && ids.size(1)==8 && block_size==16)
#endif
                ) && hidden.size(1) <= 16384 && w2.size(2) <= 4096
            && ids.size(1) <= 16
            && output.IsContiguous() && hidden.IsContiguous() && w13.IsContiguous()
            && w2.IsContiguous() && weights.IsContiguous() && sorted.IsContiguous()
            && experts.IsContiguous() && total.IsContiguous();
    }

    bool capture_safe() const override { return true; }
    size_t workspace_size_in_bytes() const override;

    void operator()(
        Tensor output, const Tensor hidden, const Tensor w13, const Tensor w2,
        const Tensor weights, const Tensor ids, const Tensor sorted,
        const Tensor experts, const Tensor total, size_t block_size,
        const std::optional<Tensor> bias1, const std::optional<Tensor> bias2) const override;
};

} // namespace infini::ops
