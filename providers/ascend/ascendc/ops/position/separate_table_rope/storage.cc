#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_separate_table_rope(
    GM_ADDR x, GM_ADDR p, GM_ADDR sin_tab, GM_ADDR cos_tab, GM_ADDR y, int64_t rows,
    int64_t heads, int64_t sequence, int64_t width, int neox, int dtype, int table_type, int it) {
  using namespace infini_vector;
  for (int64_t r = 0; r < rows; ++r) {
    int64_t row = int64_t(load_word(p, r / heads % sequence, it));
    for (int64_t j = 0; j < width / 2; ++j) {
      int64_t x0 = r * width + (neox ? j : 2 * j);
      int64_t x1 = x0 + (neox ? width / 2 : 1);
      if (dtype < 0) {
        uint64_t s = get<uint64_t>(sin_tab, row * (width / 2) + j);
        uint64_t c = get<uint64_t>(cos_tab, row * (width / 2) + j);
        uint64_t a = get<uint64_t>(x, x0), b = get<uint64_t>(x, x1);
        put<uint64_t>(y, x0, f64::sub(f64::mul(a, c), f64::mul(b, s)));
        put<uint64_t>(y, x1, f64::add(f64::mul(a, s), f64::mul(b, c)));
      } else {
        float s = read(sin_tab, row * (width / 2) + j, table_type);
        float c = read(cos_tab, row * (width / 2) + j, table_type);
        float a = read(x, x0, dtype), b = read(x, x1, dtype);
        write(y, x0, dtype, a * c - b * s);
        write(y, x1, dtype, a * s + b * c);
      }
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/separate_table_rope.h>
#include "aclrtlaunch_infini_storage_separate_table_rope.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::SeparateTableRope> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (((wide(a.input) && wide(a.sin_table)) ||
                         (!wide(a.input) && !wide(a.sin_table) && a.positions.element_size() <= 2)) &&
                        a.positions.IsContiguous() && a.input.IsContiguous() && a.out.IsContiguous() &&
                        a.sin_table.IsContiguous() && a.cos_table.IsContiguous())
        ? Support::Yes() : Support::No("AscendC SeparateTableRope requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_storage_separate_table_rope(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), ptr(a.positions), ptr(a.sin_table), ptr(a.cos_table), ptr(a.out),
        a.input.numel() / a.input.size(-1), a.input.size(-2), a.positions.numel(),
        a.input.size(-1), v.is_neox, type(a.input), type(a.sin_table), a.positions.element_size()));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
