#include "../../../common/cuda_style/addmm/layout.cuh"

namespace infini::ops::nvidia {
void addmm_copy(const Context &ctx, const Tensor &src, const Tensor &dst, float scale) {
  cuda_style::addmm_copy(ctx, src, dst, scale);
}
} // namespace infini::ops::nvidia
