#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_rotary_embedding_host_positions(
    GM_ADDR query, GM_ADDR key, GM_ADDR cache, int64_t row, int64_t pos,
    int64_t qsize, int64_t ksize, int64_t head, int dtype) {
  using namespace infini_vector;
  for (int t = 0; t < 2; ++t) {
    GM_ADDR x = t ? key : query;
    int64_t width = t ? ksize : qsize;
    for (int64_t base = row * width; base < (row + 1) * width; base += head)
      for (int64_t j = 0; j < head / 2; ++j) {
        float c = read(cache, pos * head + j, dtype);
        float s = read(cache, pos * head + head / 2 + j, dtype);
        float a = read(x, base + j, dtype), b = read(x, base + head / 2 + j, dtype);
        write(x, base + j, dtype, a * c - b * s);
        write(x, base + head / 2 + j, dtype, a * s + b * c);
      }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/rotary_embedding_host_positions.h>
#include "aclrtlaunch_infini_storage_rotary_embedding_host_positions.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::RotaryEmbeddingHostPositions> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (auto status = active_domain(c); !status) return status;
    if (type(a.query) != 0 && type(a.query) != 1)
      return Support::No("domain.dtype: query requires FP16 or FP32");
    return Support::Yes();
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    for (auto p : v.positions)
      if (p < 0 || uint64_t(p) >= a.cos_sin_cache.size(0))
        throw std::invalid_argument("invalid host rotary position");
    for (std::size_t i = 0; i < v.positions.size(); ++i)
      check(aclrtlaunch_infini_storage_rotary_embedding_host_positions(1, static_cast<aclrtStream>(c.stream),
        ptr(a.query), ptr(a.key), ptr(a.cos_sin_cache), i, v.positions[i],
          a.query.size(1), a.key.size(1), v.head_size, type(a.query)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
