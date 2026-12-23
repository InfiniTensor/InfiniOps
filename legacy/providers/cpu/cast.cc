#include "../../common/direct_registration.h"

#include "../../../providers/cpu/native/cast/submission.h"

namespace infini::ops {
namespace {
class CpuCast final : public Cast {
 public:
  using Cast::Cast;
  void operator()(Tensor input, Tensor out) const override {
    cpu::submit_cast(input.data(), out.data(), input_dtype_, out_dtype_,
                     output_size_, ndim_,
                     {input_shape_.data(), input_strides_.data(), is_input_contiguous_},
                     {out_shape_.data(), out_strides_.data(), is_out_contiguous_});
  }
};
} // namespace
} // namespace infini::ops

INFINIOPS_LEGACY_DIRECT(cpu_cast_0, CpuCast)
