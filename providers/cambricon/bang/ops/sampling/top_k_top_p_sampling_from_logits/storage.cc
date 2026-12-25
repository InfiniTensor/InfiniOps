#include "../../activation64.h"

struct StorageSampling {
  BangArray logits, out;
  int row, vocab, k;
  bang_fp64::Bits p, seed, offset;
  bool top_k_first;
};
void launch_bang_sampling_storage(StorageSampling, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
using namespace bang_fp64;
__mlu_func__ unsigned mix(unsigned x) {
  x = (x ^ (x >> 16))*0x7feb352du;
  x = (x ^ (x >> 15))*0x846ca68bu;
  return x ^ (x >> 16);
}
// Keep the ordered vocabulary and weights in local memory. The joint
// filter normalizes over the entire vocabulary before intersecting top-k.
__mlu_global__ void sample(StorageSampling a) {
  __nram__ int ids[256];
  __nram__ Word logits[256];
  const int base = a.row * a.vocab;
  for (int i = 0; i < a.vocab; ++i) {
    const auto value = read(a.logits, base+i);
    int j = i;
    while (j > 0 && greater(value, logits[j-1])) {
      logits[j] = logits[j-1];
      ids[j] = ids[j-1];
      --j;
    }
    logits[j] = value;
    ids[j] = i;
  }
  const auto peak = logits[0];
  const int n = a.top_k_first ? a.k : a.vocab;
  Word total{};
  for (int i = 0; i < n; ++i) {
    logits[i] = exp_negative(sum(logits[i], negate(peak)));
    total = sum(total, logits[i]);
  }
  const auto limit = product(total, scalar(a.p));
  Word kept{};
  int end = 0;
  do {
    kept = sum(kept, logits[end]);
    ++end;
  } while (end < a.k && greater(limit, kept));
  const auto counter = add_bits(scalar(a.offset), {unsigned(a.row), 0});
  const unsigned bits = mix(mix(counter.lo ^ a.seed.lo) ^ counter.hi ^ a.seed.hi);
  const auto threshold = product(kept, widen(float(bits >> 8) * 0x1p-24f));
  Word acc{};
  int j = 0;
  for (; j+1 < end; ++j) {
    acc = sum(acc, logits[j]);
    if (greater(acc, threshold)) break;
  }
  write(a.out, a.row, {unsigned(ids[j]), 0});
}
} // namespace
void launch_bang_sampling_storage(StorageSampling a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {1, 1, 1};
  sample<<<grid, cnrtFuncTypeBlock, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/top_k_top_p_sampling_from_logits.h>
#include <random>
namespace {
struct Native final : Numeric<contracts::TopKTopPSamplingFromLogits> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (!active_queue(ctx) || a.indices || a.logits.device() != ctx.device || a.out.device() != ctx.device ||
        !a.logits.IsContiguous() || !a.out.IsContiguous() || a.logits.dtype() != DataType::kFloat64 ||
        a.top_p.dtype() != DataType::kFloat32 || a.logits.size(1) > 256 || a.out.numel() > 256)
      return Support::No("bounded dense FP64 logits with FP32 host controls and no row indirection");
    return Support::Yes();
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const auto seed = a.seed ? std::uint64_t(*a.seed) : std::uint64_t(std::random_device{}());
    const int vocab = a.logits.size(1);
    // Only the contract's host-resident controls are passed by value.
    for (int i = 0; i < int(a.out.numel()); ++i) {
      const auto j = i * a.top_k.stride(0);
      const auto k = a.top_k.dtype() == DataType::kInt32
                         ? static_cast<const int *>(a.top_k.data())[j]
                         : static_cast<const std::int64_t *>(a.top_k.data())[j];
      const auto p = static_cast<const float *>(a.top_p.data())[i * a.top_p.stride(0)];
      launch_bang_sampling_storage({array_of(a.logits), array_of(a.out), i, vocab,
          k > 0 && k < vocab ? int(k) : vocab, bits_of(p > 0 && p < 1 ? double(p) : 1.0),
          bits_of(seed), bits_of(a.offset.value_or(0)), v.top_k_first}, static_cast<cnrtQueue_t>(ctx.stream));
    }
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
