#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_top_k_top_p_sampling_from_logits(
    GM_ADDR logits, GM_ADDR indices, GM_ADDR out, int64_t request, int64_t row,
    int64_t batch, int n, int k, float p, int first, int it, uint64_t counter) {
  using namespace infini_vector;
  if (indices) row = index(indices, request, it);
  if (row < 0 || row >= batch) return;
  uint64_t values[512];
  int order[512];
  for (int j = 0; j < n; ++j) {
    values[j] = get<uint64_t>(logits, row * n + j);
    int i = j;
    while (i > 0 && f64::key(values[order[i - 1]]) < f64::key(values[j])) {
      order[i] = order[i - 1];
      --i;
    }
    order[i] = j;
  }
  uint64_t high = values[order[0]], total = 0;
  for (int i = 0; i < (first ? k : n); ++i) {
    uint64_t mass = f64::exponential(f64::sub(values[order[i]], high));
    values[order[i]] = mass;
    total = f64::add(total, mass);
  }
  uint64_t sum = 0, cutoff = f64::mul(f64::from_float(p), total);
  int count = 0;
  while (count < k && sum < cutoff) sum = f64::add(sum, values[order[count++]]);
  // SplitMix64 counter stream. Seed/offset arrive at each invocation.
  counter = (counter ^ (counter >> 30)) * 0xbf58476d1ce4e5b9ULL;
  counter = (counter ^ (counter >> 27)) * 0x94d049bb133111ebULL;
  counter ^= counter >> 31;
  uint64_t draw = f64::mul(f64::from_float(float(int32_t(counter >> 40)) / 16777216.f), sum);
  int index_in_cdf = 0;
  while (index_in_cdf + 1 < count && draw >= values[order[index_in_cdf]])
    draw = f64::sub(draw, values[order[index_in_cdf++]]);
  write_index(out, request, it, order[index_in_cdf]);
}
#else
#include <random>
#include "../../launch.h"
#include <infini/ops/contracts/top_k_top_p_sampling_from_logits.h>
#include "aclrtlaunch_infini_storage_top_k_top_p_sampling_from_logits.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::TopKTopPSamplingFromLogits> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (auto status = active_domain(c); !status) return status;
    if (!wide(a.logits)) return Support::No("domain.dtype: logits must use FP64");
    if (a.logits.size(1) > 512) return Support::No("domain.shape: logit width exceeds 512");
    if (!dense(a.logits)) return Support::No("domain.layout: logits must be dense");
    if (!dense(a.out)) return Support::No("domain.layout: out must be dense");
    if (a.top_p.dtype() != DataType::kFloat32) return Support::No("domain.dtype: top_p requires FP32");
    if (a.indices && !dense(*a.indices))
      return Support::No("domain.layout: indices must be dense when provided");
    return Support::Yes();
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    auto read_integer = [](const Tensor &t, std::size_t i) -> int64_t {
      auto pos = i * t.strides()[0];
      if (t.dtype() == DataType::kInt64) return static_cast<const int64_t *>(t.data())[pos];
      return static_cast<const int32_t *>(t.data())[pos];
    };
    const bool host = a.indices && a.indices->device().type() == Device::Type::kCpu;
    const auto seed = a.seed ? uint64_t(*a.seed) : uint64_t(std::random_device{}());
    auto n = int64_t(a.logits.size(1));
    for (std::size_t i = 0; i < a.out.numel(); ++i) {
      int64_t row = host ? read_integer(*a.indices, i) : int64_t(i);
      if (host && (row < 0 || uint64_t(row) >= a.logits.size(0)))
        throw std::invalid_argument("invalid host sampling row");
      int64_t k = read_integer(a.top_k, i);
      if (k <= 0 || k > n) k = n;
      float p = static_cast<const float *>(a.top_p.data())[i * a.top_p.strides()[0]];
      if (!(p > 0.f && p < 1.f)) p = 1.f;
      uint64_t counter = seed + 0x9e3779b97f4a7c15ULL * (uint64_t(a.offset.value_or(0)) + i + 1);
      check(aclrtlaunch_infini_storage_top_k_top_p_sampling_from_logits(1, static_cast<aclrtStream>(c.stream),
        ptr(a.logits), a.indices && !host ? ptr(*a.indices) : nullptr, ptr(a.out), i, row,
          a.logits.size(0), n, k, p, v.top_k_first, type(a.out), counter));
    }
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
