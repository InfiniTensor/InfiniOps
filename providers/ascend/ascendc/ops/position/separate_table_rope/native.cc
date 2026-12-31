#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_separate_table_rope(
    GM_ADDR x, GM_ADDR p, GM_ADDR sin_tab, GM_ADDR cos_tab, GM_ADDR y, int64_t rows,
    int64_t heads, int64_t sequence, int64_t width, int neox, int dtype, int table_type, int it) {
  using namespace infini_vector;
  for (int64_t r = 0; r < rows; ++r) {
    int64_t row = it == 7 ? int64_t(get<uint32_t>(p, r / heads % sequence)) : index(p, r / heads % sequence, it);
    for (int64_t j = 0; j < width / 2; ++j) {
      int64_t x0 = r * width + (neox ? j : 2 * j);
      int64_t x1 = x0 + (neox ? width / 2 : 1);
      float s = read(sin_tab, row * (width / 2) + j, table_type);
      float c = read(cos_tab, row * (width / 2) + j, table_type);
      float a = read(x, x0, dtype), b = read(x, x1, dtype);
      write(y, x0, dtype, a * c - b * s);
      write(y, x1, dtype, a * s + b * c);
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/separate_table_rope.h>
#include "aclrtlaunch_infini_separate_table_rope.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::SeparateTableRope> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (auto status = active_domain(c); !status) return status;
    if (type(a.input) < 0) return Support::No("domain.dtype: input has no native storage code");
    if (type(a.sin_table) < 0) return Support::No("domain.dtype: sin_table has no native storage code");
    if (!(type(a.positions) == 3 || type(a.positions) == 4 ||
                         a.positions.dtype() == DataType::kUInt32 || a.positions.dtype() == DataType::kUInt64))
      return Support::No("domain.dtype: positions require signed or unsigned 32/64-bit indices");
    if (!a.positions.IsContiguous()) return Support::No("domain.layout: positions must be contiguous");
    if (!a.input.IsContiguous()) return Support::No("domain.layout: input must be contiguous");
    if (!a.out.IsContiguous()) return Support::No("domain.layout: out must be contiguous");
    if (!a.sin_table.IsContiguous()) return Support::No("domain.layout: sin_table must be contiguous");
    if (!a.cos_table.IsContiguous()) return Support::No("domain.layout: cos_table must be contiguous");
    return Support::Yes();
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_separate_table_rope(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), ptr(a.positions), ptr(a.sin_table), ptr(a.cos_table), ptr(a.out),
        a.input.numel() / a.input.size(-1), a.input.size(-2), a.positions.numel(),
        a.input.size(-1), v.is_neox, type(a.input), type(a.sin_table), a.positions.dtype() == DataType::kUInt64 ? 3 : a.positions.dtype() == DataType::kUInt32 ? 7 : type(a.positions)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
