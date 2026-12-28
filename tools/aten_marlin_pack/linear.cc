#include "execution.h"
#include <ATen/ATen.h>
#include <infini/ops/contracts/routed_quantized_linear_marlin.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::aten_ops;

// The storage format encodes consecutive lanes in little-endian int32 words.
// Low and high nibbles are exact in FP32, including for negative packed words.
at::Tensor lanes(const at::Tensor &words, int64_t bits) {
  auto bytes = words.contiguous().view(at::kByte).to(at::kFloat);
  if (bits == 8) return bytes;
  auto hi = (bytes * (1.0 / 16)).floor_();
  return at::stack({bytes.add_(hi, -16), hi}, -1).flatten(-2);
}

// Recover [block, K, N]. Factor the lane layout into axes so no index
// table needs to be uploaded or cached per stream.
at::Tensor unpack(const at::Tensor &words, int64_t bits, bool i8, int64_t k, int64_t n) {
  const int64_t b = words.size(0), h = i8 ? 32 : 16, w = 1024 / h;
  auto data = lanes(words, bits);
  // Decode independent tiles in one flattened batch. This keeps the largest
  // permutation at rank seven. Move the tile grid into matrix order only
  // after releasing the interleaved lanes. One column tile is a view.
  if (!i8 && bits == 4)
    data = data.view({-1,8,4,w/16,2,2,2}).permute({0,6,2,4,3,5,1}).contiguous();
  else if (i8 && bits == 8)
    data = data.view({-1,8,4,w/16,2,2,4}).permute({0,5,2,6,3,4,1}).contiguous();
  else
    data = data.view({-1,8,4,w/16,2,h/8,2}).permute({0,6,2,5,3,4,1}).contiguous();
  return data.view({-1,n/w,h,w}).transpose(1,2).reshape({b,k,n});
}

at::Tensor columns(const at::Tensor &t, bool grouped) {
  if (grouped) return t.reshape({-1,8,8}).transpose(1,2).reshape(t.sizes());
  return t.reshape({-1,4,4,2}).transpose(1,2).reshape(t.sizes());
}

at::Tensor zero_points(const at::Tensor &words, int64_t bits, bool i8) {
  auto z = lanes(words, bits);
  if (!i8) z = z.view({-1,2,16/bits}).transpose(1,2).reshape(z.sizes());
  return columns(z, true);
}

struct Linear : Kernel<contracts::RoutedQuantizedLinearMarlin> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &v) {
    auto input = view(a.input);
    const bool i8 = input.scalar_type() == at::kChar;
    const int64_t rows = input.size(0) * v.routes, k = input.size(1);
    const int64_t e = a.scales.size(0), g = a.scales.size(1), n = a.scales.size(2);
    const int64_t cap = a.order.size(0), blocks = a.groups.size(0);
    auto order = view(a.order).to(at::kLong);
    auto groups = view(a.groups).to(at::kLong);
    auto live = at::arange(cap, order.options()).lt(view(a.count));
    live.logical_and_(order.ge(0)).logical_and_(order.lt(rows));
    // The final route block may be only partially allocated.
    // A block larger than the entire table has no successor. Its missing
    // slots never need to be allocated, even for a large caller-supplied stride.
    const int64_t width = std::min<int64_t>(cap, v.block_rows);
    const auto tail = blocks * width - cap;
    if (tail) {
      order = at::constant_pad_nd(order, {0,tail}, 0);
      live = at::constant_pad_nd(live, {0,tail}, 0);
    }
    auto good = groups.ge(0).logical_and(groups.lt(e));
    live.view({blocks,width}).logical_and_(good.unsqueeze(1));
    groups.clamp_(0,e-1);
    order.clamp_(0,rows-1);
    auto result = at::zeros({rows,n}, input.options().dtype(at::kFloat));
    if (a.perm) {
      // Avoid issuing an unsafe gather if user-supplied indices are malformed.
      auto perm = view(*a.perm);
      auto index = view(*a.group_index);
      auto valid = std::get<0>(perm.sort(1)).eq(at::arange(k, perm.options())).all();
      valid.logical_and_(index.ge(0).logical_and(index.lt(g)).all());
      TORCH_CHECK(valid.item<bool>(), "invalid activation permutation or group index");
    }
    // Bound staging by the larger of one selected matrix and 2^20 elements.
    // Each selected matrix is shared by all rows of its routing block.
    constexpr int64_t budget = 1 << 20;
    const int64_t tile = std::max<int64_t>(1, std::min(budget/n/k, budget/width/std::max(k,n)));
    for (int64_t start = 0; start < blocks; start += tile) {
      auto experts = groups.slice(0, start, start + tile);
      const int64_t b = experts.numel(), lo = start * width, hi = lo + b * width;
      auto dst = order.slice(0,lo,hi);
      auto src = at::floor_divide(dst, v.routes);
      auto x = input.index_select(0,src).to(at::kFloat);
      if (i8) x.mul_(view(*a.input_scales).index_select(0,src));
      x = x.view({b,width,k});
      auto select = [&](const Tensor &t) { return view(t).index_select(0,experts); };
      if (a.perm)
        x = x.gather(2, select(*a.perm).to(at::kLong).unsqueeze(1).expand_as(x));
      auto q = unpack(select(a.packed), v.bits, i8, k, n);
      auto expand = [&](at::Tensor t) {
        if (a.group_index)
          return t.gather(1, select(*a.group_index).to(at::kLong).unsqueeze(2).expand_as(q));
        if (g == 1) return t;
        return t.repeat_interleave(k/g,1);
      };
      if (a.zeros) q.sub_(expand(zero_points(select(*a.zeros), v.bits, i8)));
      else q.sub_(1 << (v.bits-1));
      q.mul_(expand(columns(select(a.scales), g > 1)));
      auto value = at::bmm(x,q);
      if (a.bias) value.add_(columns(select(*a.bias), false).unsqueeze(1));
      value = value.view({-1,n});
      if (a.weights) value.mul_(view(*a.weights).flatten().index_select(0,dst).unsqueeze(1));
      value.masked_fill_(live.slice(0,lo,hi).logical_not().unsqueeze(1),0);
      result.index_add_(0,dst,value);
    }
    view(a.out).copy_(result);
  }
};
struct PackedLinearOperators {
  static void publish(sdk::Registry &r) { bind<Linear,true>(r); }
};
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, PackedLinearOperators)
