#include "../../real.h"

struct StorageBatchNormInference {
  BangArray input, mean, variance, out, scale, bias;
  int count, spatial;
  bang_fp64::Bits eps;
};
void launch_bang_batch_norm_inference_storage(StorageBatchNormInference, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(StorageBatchNormInference a) {
  using namespace bang_fp64;
  for (int i = taskId; i < a.count; i += taskDim) {
    const int c = i / a.spatial % a.input.shape[1];
    const auto delta = sum(read(a.input, i), negate(read(a.mean, c)));
    const auto stddev = root(sum(read(a.variance, c), scalar(a.eps)));
    auto norm = divide(delta, stddev);
    if (a.scale.data) norm = product(norm, read(a.scale, c));
    if (a.bias.data) norm = sum(norm, read(a.bias, c));
    write(a.out, i, norm);
  }
}
} // namespace
void launch_bang_batch_norm_inference_storage(StorageBatchNormInference a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/batch_norm_inference.h>
namespace {
struct Native final : Numeric<contracts::BatchNormInference> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (auto status = fp64_input(ctx, a); !status) return status;
    if (a.mean.dtype() != a.input.dtype())
      return Support::No("domain.dtype: mean must match input precision");
    if (a.variance.dtype() != a.input.dtype())
      return Support::No("domain.dtype: variance must match input precision");
    if (a.scale && a.scale->dtype() != a.input.dtype())
      return Support::No("domain.dtype: scale must match input precision");
    if (a.bias && a.bias->dtype() != a.input.dtype())
      return Support::No("domain.dtype: bias must match input precision");
    return Support::Yes();
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    launch_bang_batch_norm_inference_storage({
        array_of(a.input), array_of(a.mean), array_of(a.variance),
        array_of(a.out), array_of(a.scale), array_of(a.bias),
        int(a.out.numel()), int(a.out.numel() / a.out.size(0) / a.out.size(1)), bits_of(v.epsilon)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
