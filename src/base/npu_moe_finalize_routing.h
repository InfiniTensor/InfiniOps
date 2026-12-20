#ifndef INFINI_OPS_BASE_NPU_MOE_FINALIZE_ROUTING_H_
#define INFINI_OPS_BASE_NPU_MOE_FINALIZE_ROUTING_H_

#include "operator.h"

namespace infini::ops {

class NpuMoeFinalizeRouting : public Operator<NpuMoeFinalizeRouting> {
 public:
  static constexpr bool kAutomaticDefault = true;

  NpuMoeFinalizeRouting(const Tensor projected, const Tensor indices,
                        const Tensor scores, Tensor out) {}

  NpuMoeFinalizeRouting(const Tensor expanded_permuted_rows,
                        const std::optional<Tensor> skip1,
                        const std::optional<Tensor> skip2,
                        const std::optional<Tensor> bias,
                        const std::optional<Tensor> scales,
                        const Tensor expanded_src_to_dst_row,
                        const std::optional<Tensor> export_for_source_row,
                        const std::optional<int64_t> drop_pad_mode,
                        const std::optional<int64_t> k, Tensor out) {}
  virtual void operator()(const Tensor expanded_permuted_rows,
                          const std::optional<Tensor> skip1,
                          const std::optional<Tensor> skip2,
                          const std::optional<Tensor> bias,
                          const std::optional<Tensor> scales,
                          const Tensor expanded_src_to_dst_row,
                          const std::optional<Tensor> export_for_source_row,
                          const std::optional<int64_t> drop_pad_mode,
                          const std::optional<int64_t> k, Tensor out) const = 0;

  virtual void operator()(const Tensor projected, const Tensor indices,
                          const Tensor scores, Tensor out) const = 0;
};

}  // namespace infini::ops

#endif
