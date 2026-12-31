#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_layer_norm_training(
    GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR y, GM_ADDR means, GM_ADDR rstd,
    int64_t count, int64_t width, float eps) {
  using namespace infini_vector;
  Math math;
  for (int64_t i = 0; i < count; i += width) {
    float mean = 0, var = 0;
    for (int64_t j = 0; j < width; ++j) mean += read(x, i + j, 1);
    mean /= float(width);
    for (int64_t j = 0; j < width; ++j) {
      float d = read(x, i + j, 1) - mean;
      var += d * d;
    }
    float inv = 1.f / math.sqrt(var / float(width) + eps);
    put<float>(means, i / width, mean);
    put<float>(rstd, i / width, inv);
    for (int64_t j = 0; j < width; ++j) {
      float z = (read(x, i + j, 1) - mean) * inv;
      if (weight) z *= read(weight, j, 1);
      if (bias) z += read(bias, j, 1);
      write(y, i + j, 1, z);
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/layer_norm_training.h>
#include "aclrtlaunch_infini_storage_layer_norm_training.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::LayerNormTraining> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (auto status = active_domain(c); !status) return status;
    if (a.input.dtype() != DataType::kFloat16) return Support::No("domain.dtype: input requires FP16");
    return Support::Yes();
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_storage_layer_norm_training(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), a.weight ? ptr(*a.weight) : nullptr, a.bias ? ptr(*a.bias) : nullptr,
        ptr(a.out), ptr(a.mean), ptr(a.rstd), a.input.numel(), a.input.size(-1), v.eps));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
