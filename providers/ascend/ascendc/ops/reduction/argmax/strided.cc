#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_argmax(
    GM_ADDR x, GM_ADDR out, int64_t rows, int64_t width, int64_t outer,
    int64_t inner, int64_t stride, int fp64) {
  using namespace infini_vector;
  // Binary64 can be ordered losslessly using its sign and magnitude bits.
  // Collapse signed zero and assign a shared largest key to all NaNs.
  constexpr uint64_t sign = uint64_t(1) << 63;
  for (int64_t i = 0; i < rows; ++i) {
    uint64_t best = 0;
    int64_t winner = 0;
    for (int64_t j = 0; j < width; ++j) {
      int64_t pos = i * outer + j * inner;
      uint64_t key;
      if (fp64) {
        uint64_t bits = get<uint64_t>(x, pos);
        uint64_t magnitude = bits & ~sign;
        if (magnitude > 0x7ff0000000000000ULL) key = ~uint64_t(0);
        else key = (bits & sign) ? sign - magnitude : sign + magnitude;
      } else {
        key = get<uint32_t>(x, pos) ^ 0x80000000U;
      }
      if (key > best) {
        best = key;
        winner = j;
      }
    }
    put<int64_t>(out, i * stride, winner);
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/argmax.h>
#include "aclrtlaunch_infini_argmax.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::Argmax> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (auto status = active_domain(c); !status) return status;
    if (a.input.ndim() != 2) return Support::No("domain.shape: input requires rank == 2");
    if (!v.dim.has_value()) return Support::No("domain.attribute: requires an explicit reduction axis");
    if (a.input.dtype() != DataType::kFloat64 && a.input.dtype() != DataType::kInt32)
      return Support::No("domain.dtype: input requires FP64 or INT32");
    return Support::Yes();
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    const auto axis = *v.dim < 0 ? *v.dim + 2 : *v.dim;
    const auto row = 1 - axis;
    check(aclrtlaunch_infini_argmax(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), ptr(a.out), a.input.size(row), a.input.size(axis),
        a.input.strides()[row], a.input.strides()[axis], a.out.strides()[v.keepdim ? row : 0],
        a.input.dtype() == DataType::kFloat64));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
