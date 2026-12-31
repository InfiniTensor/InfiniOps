#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_mrope(
    GM_ADDR q, GM_ADDR k, GM_ADDR cos_tab, GM_ADDR sin_tab, GM_ADDR pos, GM_ADDR qo, GM_ADDR ko,
    int64_t tokens, int64_t qwidth, int64_t kwidth, int64_t positions, int64_t width, int64_t pairs,
    int64_t t, int64_t h, int64_t w, int axes, int interleaved, int it) {
  using namespace infini_vector;
  for (int which = 0; which < 2; ++which) {
    GM_ADDR x = which ? k : q; GM_ADDR y = which ? ko : qo;
    int64_t dim = which ? kwidth : qwidth;
    for (int64_t r = 0; r < tokens; ++r) {
      for (int64_t start = r * dim; start < (r + 1) * dim; start += width) {
        for (int64_t j = 0; j < pairs; ++j) {
          int axis = j < t ? 0 : j < t + h ? 1 : 2;
          if (interleaved)
            axis = j % 3 == 1 && j / 3 < h ? 1 : j % 3 == 2 && j / 3 < w ? 2 : 0;
          int64_t row = index(pos, axes ? axis * tokens + r : r, it);
          if (row < 0 || row >= positions) row = 0;
          uint64_t s = get<uint64_t>(sin_tab, row * pairs + j);
          uint64_t c = get<uint64_t>(cos_tab, row * pairs + j);
          uint64_t a = get<uint64_t>(x, start + j);
          uint64_t b = get<uint64_t>(x, start + pairs + j);
          put<uint64_t>(y, start + j, f64::sub(f64::mul(a, c), f64::mul(b, s)));
          put<uint64_t>(y, start + pairs + j, f64::add(f64::mul(a, s), f64::mul(b, c)));
        }
        for (int64_t j = pairs * 2; j < width; ++j)
          put<uint64_t>(y, start + j, get<uint64_t>(x, start + j));
      }
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/mrope.h>
#include "aclrtlaunch_infini_storage_mrope.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::Mrope> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (auto status = active_domain(c); !status) return status;
    if (!wide(a.q)) return Support::No("domain.dtype: q must use FP64");
    if (!a.q.IsContiguous()) return Support::No("domain.layout: q must be contiguous");
    if (!a.k.IsContiguous()) return Support::No("domain.layout: k must be contiguous");
    if (!a.cos.IsContiguous()) return Support::No("domain.layout: cos must be contiguous");
    if (!a.sin.IsContiguous()) return Support::No("domain.layout: sin must be contiguous");
    if (!a.p.IsContiguous()) return Support::No("domain.layout: p must be contiguous");
    if (!a.qo.IsContiguous()) return Support::No("domain.layout: qo must be contiguous");
    if (!a.ko.IsContiguous()) return Support::No("domain.layout: ko must be contiguous");
    return Support::Yes();
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_storage_mrope(1, static_cast<aclrtStream>(c.stream),
        ptr(a.q), ptr(a.k), ptr(a.cos), ptr(a.sin), ptr(a.p), ptr(a.qo), ptr(a.ko),
        a.q.size(0), a.q.size(1), a.k.size(1), a.cos.size(0), v.head_size, v.rotary_dim / 2,
        v.sections_t, v.sections_h, v.sections_w, a.p.ndim() == 2, v.interleaved, type(a.p)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
