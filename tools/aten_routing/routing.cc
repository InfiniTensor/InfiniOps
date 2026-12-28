#include "execution.h"
#include <ATen/ATen.h>
#include <limits>
#include <infini/ops/contracts/grouped_matmul_plan.h>
#include <infini/ops/contracts/routed_quantized_linear.h>
#include <infini/ops/contracts/routed_sum.h>
#include <infini/ops/contracts/sample_from_uniform.h>

#ifdef INFINIOPS_ROUTING_CUDA
namespace infini::ops::aten_ops {
INFINIOPS_INTERNAL bool try_vector_argmax(const Tensor &input, const Tensor &out);
}
#endif

namespace {
using namespace infini::ops;
using namespace infini::ops::aten_ops;

struct RoutedSum : Kernel<contracts::RoutedSum> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &) {
    auto x = view(a.values);
    if (a.ids) {
      const auto ids = view(*a.ids).to(at::kLong);
      auto valid = ids.ge(0);
      if (a.mapping) {
        const auto map = view(*a.mapping);
        const auto safe = ids.clamp(0, map.numel()-1).flatten();
        valid.logical_and_(ids.lt(map.numel()));
        valid.logical_and_(map.index_select(0, safe).reshape_as(ids).ge(0));
      }
      x = x.masked_fill(valid.logical_not().unsqueeze(-1), 0);
    }
    auto dst = view(a.out);
    // One addition has no intermediate rounding. Longer low-precision
    // reductions need an explicit FP32 accumulator, including masked rows.
    if (x.scalar_type() != at::kFloat && x.size(1) > 2) {
      dst.copy_(x.sum(1, false, at::kFloat));
    } else {
      at::sum_out(dst, x, {1}, false, dst.scalar_type());
      if (dst.data_ptr() != a.out.data())
        throw std::runtime_error("ATen reduction replaced caller-owned output");
    }
  }
};

struct SampleFromUniform : Kernel<contracts::SampleFromUniform> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &v) {
    const bool greedy = !v.uniform || !v.top_p || !v.temperature || v.top_k == 1;
#ifdef INFINIOPS_ROUTING_CUDA
    if (greedy && try_vector_argmax(a.logits, a.out)) return;
#endif
    const auto logits = view(a.logits);
    auto dst = view(a.out);
    if (greedy) {
      // Conversion of finite FP16/BF16 values to float preserves order
      // and ties. Greedy sampling does not need an FP32 copy of the logits.
      if (dst.scalar_type() == at::kLong) {
        auto scalar = dst.reshape({});
        at::argmax_out(scalar, logits);
        if (scalar.data_ptr() != a.out.data())
          throw std::runtime_error("ATen argmax replaced caller-owned output");
      } else {
        dst.copy_(logits.argmax());
      }
      return;
    }
    const auto x = logits.to(at::kFloat);
    auto sorted = x.sort(0, true);
    auto &values = std::get<0>(sorted);
    const auto probs = at::softmax((values - values[0]) / v.temperature, 0);
    const auto cdf = probs.cumsum(0);
    const auto end = std::min<int64_t>(x.numel(), v.top_k) - 1;
    auto threshold = cdf[end].clamp_max(v.top_p) * v.uniform;
    auto idx = at::searchsorted(cdf, threshold.reshape({1})).clamp_max(end);
    dst.copy_(std::get<1>(sorted).index_select(0, idx).reshape({}));
  }
};

at::Tensor offsets(const at::Tensor &counts) {
  return at::cat({at::zeros({1}, counts.options()), counts.cumsum(0, counts.scalar_type())});
}

struct GroupedMatmulPlan : Kernel<contracts::GroupedMatmulPlan> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &v) {
    const auto ids = view(a.ids).flatten().to(at::kLong);
    const auto valid = ids.ge(0).logical_and(ids.lt(v.groups));
    const auto keys = ids.masked_fill(valid.logical_not(), v.groups);
    auto counts = at::zeros({v.groups}, ids.options().dtype(at::kInt));
    counts.scatter_add_(0, keys.clamp_max(v.groups-1), valid.to(at::kInt));
    const auto starts = offsets(counts);
    // All sanitized keys lie in [0, groups], including the masked sentinel.
    // Use a floating sort only if this entire integer domain is exact.
    constexpr auto exact_limit = int64_t{1} << std::numeric_limits<float>::digits;
    const auto order = at::argsort(v.groups <= exact_limit ? keys.to(at::kFloat) : keys, 0, false);
    const auto sequence = at::arange(ids.numel(), ids.options());
    auto input = at::floor_divide(order, int64_t(a.ids.size(1))).masked_fill(sequence.ge(starts[-1]), -1);
    auto output = at::empty_like(ids).scatter_(0, order, sequence);
    output = at::where(valid, output, at::where(ids.eq(-1), starts[-1].to(at::kLong), -1));
    const auto problem = [&](int64_t columns, int64_t reduction) {
      const auto n = at::full_like(counts, columns);
      const auto k = at::full_like(counts, reduction);
      return v.transpose ? at::stack({n, counts, k}, 1) : at::stack({counts, n, k}, 1);
    };
    auto first = problem((v.gated ? 2 : 1) * v.width, v.depth);
    auto second = problem(v.depth, v.width);
    if (a.aligned) {
      auto padded = at::floor_divide(counts + (v.alignment-1), v.alignment) * v.alignment;
      view(*a.aligned).copy_(offsets(padded));
    }
    view(a.offsets).copy_(starts);
    view(a.first).copy_(first);
    view(a.second).copy_(second);
    view(a.gather).copy_(input);
    view(a.scatter).copy_(output);
  }
};

// Expand only a tile of selected routes. Never materialize all experts in FP32.
at::Tensor unpack(at::Tensor x, int64_t bits, int64_t axis) {
  if (bits == 8) return x;
  // An unsigned byte and both nibbles are exactly representable in FP32.
  // Use arithmetic kernels common to the target dispatch keys.
  auto bytes = x.to(at::kFloat);
  auto hi = (bytes * (1.0 / 16)).floor_();
  auto lo = bytes.add_(hi, -16);
  return at::stack({lo, hi}, axis+1).flatten(axis, axis+1);
}

struct RoutedQuantizedLinear : Kernel<contracts::RoutedQuantizedLinear> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &v) {
    auto x = view(a.input);
    auto q = view(a.packed);
    auto scales = view(a.scales);
    auto order = view(a.order).to(at::kLong);
    auto groups = view(a.groups).to(at::kLong).repeat_interleave(v.block_rows);
    const auto n = q.size(1), k = x.size(1), rows = x.size(0) * v.routes;
    auto live = at::arange(order.numel(), order.options()).lt(view(a.count));
    live.logical_and_(groups.ge(0)).logical_and_(groups.lt(q.size(0)));
    live.logical_and_(order.ge(0)).logical_and_(order.lt(rows));
    // Duplicate route IDs accumulate. Padded slots never contribute.
    auto result = at::zeros({rows,n}, x.options().dtype(at::kFloat));
    const int64_t tile = std::max<int64_t>(1, (1<<20) / n / k);
    const int64_t repeat = k / scales.size(2);
    for (int64_t i=0; i<order.numel(); i+=tile) {
      auto ids = groups.slice(0,i,i+tile).clamp(0,q.size(0)-1);
      auto dst = order.slice(0,i,i+tile).clamp(0,rows-1);
      auto weights = unpack(q.index_select(0,ids), v.bits, 2).to(at::kFloat);
      if (a.zeros) {
        auto zp = unpack(view(*a.zeros).index_select(0,ids), v.bits, 1);
        weights.sub_(zp.repeat_interleave(repeat,2));
      } else {
        weights.sub_(1 << (v.bits-1));
      }
      weights.mul_(scales.index_select(0,ids).repeat_interleave(repeat,2));
      auto src = x.index_select(0,at::floor_divide(dst,v.routes)).to(at::kFloat);
      auto value = at::bmm(weights, src.unsqueeze(2)).squeeze(2);
      if (a.weights) value.mul_(view(*a.weights).flatten().index_select(0,dst).unsqueeze(1));
      value.masked_fill_(live.slice(0,i,i+tile).logical_not().unsqueeze(1),0);
      result.index_add_(0,dst,value);
    }
    view(a.out).copy_(result.view({x.size(0),v.routes,n}));
  }
};
} // namespace

struct RoutingOperators {
  static void publish(infini::ops::sdk::Registry &r) {
    using namespace infini::ops::aten_ops;
    bind<RoutedSum,true>(r);
    bind<SampleFromUniform,true>(r);
    bind<GroupedMatmulPlan,true>(r);
    bind<RoutedQuantizedLinear,true>(r);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, RoutingOperators)
