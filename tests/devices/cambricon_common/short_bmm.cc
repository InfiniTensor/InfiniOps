#include "device.h"
#include <infini/ops/contracts/gemm.h>
#include <infini/ops/contracts/matmul.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Gemm = contracts::Gemm;
using Word = std::uint16_t;
constexpr auto bf16 = DataType::kBFloat16;

float widen(Word w) {
  const std::uint32_t bits = std::uint32_t(w) << 16;
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

Word narrow(float value) {
  if (std::isnan(value)) return 0x7fc0;
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  Word top = bits >> 16;
  const Word low = bits;
  return top + (low > 0x8000 || (low == 0x8000 && (top & 1)));
}

using Matmul = contracts::Matmul;
enum class Layout { Dense, Transpose, Interleaved, Spaced };
struct Case {
  Layout layout;
  bool transpose_b = false;
  std::size_t rows = 72;
  bool padded = false, share_a = false, share_b = false;
  float alpha = 1.f;
};

// Strides below are logical. The same data can also be presented using
// transposition attributes rather than a transposed tensor description.
struct Sample {
  Sample(Device d, Case c, std::size_t offset, int seed, bool extremes)
      : m(c.rows), origin(offset),
        ar(c.layout == Layout::Dense ? 4 : 1),
        ac(c.layout == Layout::Dense ? 1 : c.layout == Layout::Interleaved ? m * 16 :
           c.layout == Layout::Spaced ? m + 1 : m),
        ab(c.share_a ? 0 : c.layout == Layout::Interleaved ? m : 4 * std::max<std::size_t>(m, ac)),
        br(c.transpose_b ? 1 : 4), bc(c.transpose_b ? 4 : 1), bb(c.share_b ? 0 : 16),
        yr(c.padded ? 5 : 4), a(origin + 15*ab + (m-1)*ar + 3*ac + 2, 0xdead),
        b(origin + 15*bb + 17, 0xdead), y(origin + 16*m*yr + 1, 0xdead),
        x(a.size()*2), w(b.size()*2), out(y.size()*2),
        left(static_cast<Word *>(x.data)+origin, {c.share_a ? 1u : 16u, m, 4},
             bf16, d, {ab, ar, ac}),
        right(static_cast<Word *>(w.data)+origin, {c.share_b ? 1u : 16u, 4, 4},
              bf16, d, {bb, br, bc}),
        result(static_cast<Word *>(out.data)+origin, {16, m, 4}, bf16, d,
               {std::ptrdiff_t(m)*yr, yr, 1}) {
    auto value = [seed](int i) { return narrow(((i*67 + seed*31 + i/7)%197 - 98)/39.f); };
    for (int t = 0; t < 16; ++t) {
      for (int i = 0; i < 16; ++i) b[origin + bb*t + i] = value(23 + 16*t + i);
      for (std::size_t i = 0; i < m; ++i)
        for (int k = 0; k < 4; ++k) a[origin + ab*t + ar*i + ac*k] = value((t*m+i)*4+k);
    }
    if (extremes && !c.share_a && !c.share_b) {
      const Word inputs[][4] = {
          {0x8000,0x8000,0x8000,0x8000}, {1,0,0,0}, {0x7f80,0,0,0}, {0x7fc1,0,0,0},
          {0x7f7f,0x7f7f,0,0}, {0x4b80,0x3f80,0xcb80,0}, {0x4400,0x3f80,0xc400,0},
          {0x3f80,0x3b80,0,0}, {0x3f80,0x3c40,0,0}, {0x7f80,0xff80,0,0}};
      for (int t = 0; t < 10; ++t) {
        std::fill_n(b.begin() + origin + bb*t, 16, narrow(1.f));
        for (int k = 0; k < 4; ++k) a[origin + ab*t + ac*k] = inputs[t][k];
      }
    }
    x.put(a);
    w.put(b);
    out.put(y);
    // Independent reference. Round at each FP32 addition in the original K
    // order and perform just one ties-to-even conversion at the output.
    for (int t = 0; t < 16; ++t)
      for (std::size_t i = 0; i < m; ++i)
        for (int j = 0; j < 4; ++j) {
          float sum = 0.f;
          for (int k = 0; k < 4; ++k)
            sum += widen(a[origin + ab*t + ar*i + ac*k]) * widen(b[origin + bb*t + br*k + bc*j]);
          y[origin + (t*m+i)*yr + j] = narrow(c.alpha == 0 ? 0.f : c.alpha*sum);
        }
  }
  void verify() const {
    require(x.get<Word>() == a && w.get<Word>() == b, "short BMM wrote input");
    auto actual = out.get<Word>();
    for (std::size_t i = 0; i < y.size(); ++i)
      if (actual[i] != y[i] && !(std::isnan(widen(y[i])) && std::isnan(widen(actual[i]))))
        throw std::runtime_error("short BMM index " + std::to_string(i) + " expected " +
                                 std::to_string(y[i]) + " got " + std::to_string(actual[i]));
  }
  std::size_t m, origin;
  std::ptrdiff_t ar, ac, ab, br, bc, bb, yr;
  std::vector<Word> a, b, y;
  Buffer x, w, out;
  Tensor left, right, result;
};

template<class C>
void test_case(const sdk::Registry &registry, Context ctx, const Policy &policy, Case c,
               typename C::Attrs attrs, bool ta = false, bool tb = false) {
  Sample first(ctx.device, c, 0, 11, false), second(ctx.device, c, 1, 37, true);
  auto args = [&](Sample &s) -> typename C::Args {
    return {ta ? Tensor(s.left.data(), {16, 4, s.m}, bf16, ctx.device, {s.ab,s.ac,s.ar}) : s.left,
            tb ? Tensor(s.right.data(), {16, 4, 4}, bf16, ctx.device, {s.bb,s.bc,s.br}) : s.right,
            s.result};
  };
  auto a = args(first), b = args(second);
  auto plan = registry.prepare<C>(ctx, a, attrs, policy);
  require(!plan.workspace_size_in_bytes(), "unexpected workspace");
  plan.run(ctx, a);
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  first.verify();
  Queue other;
  ctx.stream = other.value;
  plan.run(ctx, b);
  check(cnrtQueueSync(other.value));
  second.verify();
  typename C::Args alias{first.left, first.right, first.left};
  require(!registry.can_prepare<C>(ctx, alias, attrs, policy), "accepted alias");
  Tensor overlap(first.result.data(), {16,c.rows,4}, bf16, ctx.device,
                 {std::ptrdiff_t(c.rows)*4,1,1});
  require(!registry.can_prepare<C>(ctx, {first.left,first.right,overlap}, attrs, policy),
          "accepted overlapping output");
  attrs.full_fp32 = true;
  require(!registry.can_prepare<C>(ctx, a, attrs, policy), "accepted BF16 FullFp32");
  require(!plan.run_if_supported(ctx, b, attrs), "plan accepted changed attributes");
}

void regression(const sdk::Registry &registry, Device d, const Policy &gemm, const Policy &matmul) {
  Queue queue;
  Context ctx(d);
  ctx.stream = queue.value;
  for (auto layout : {Layout::Dense, Layout::Transpose, Layout::Interleaved})
    for (bool tb : {false, true}) {
      Case c{layout, tb};
      test_case<Matmul>(registry, ctx, matmul, c, {});
      for (int flags = 0; flags < 4; ++flags) {
        Gemm::Attrs attrs;
        attrs.trans_a = flags & 1;
        attrs.trans_b = flags >> 1;
        attrs.allow_reduced_precision_reduction = bool(flags & 1);
        attrs.allow_split_k = bool(flags & 2);
        test_case<Gemm>(registry, ctx, gemm, c, attrs, flags & 1, flags & 2);
      }
    }
  for (Case c : {Case{Layout::Dense,false,71}, Case{Layout::Transpose,true,73},
                 Case{Layout::Spaced}, Case{Layout::Dense,false,72,true},
                 Case{Layout::Transpose,false,72,false,true},
                 Case{Layout::Interleaved,true,72,false,false,true}}) {
    test_case<Matmul>(registry, ctx, matmul, c, {});
    test_case<Gemm>(registry, ctx, gemm, c, {});
  }
  for (float alpha : {0.f, -0.5f}) {
    Case c{Layout::Interleaved};
    c.alpha = alpha;
    Gemm::Attrs attrs;
    attrs.alpha = alpha;
    test_case<Gemm>(registry, ctx, gemm, c, attrs);
  }
}
} // namespace

int main() {
  try {
    use_isolated_card();
    regression(sdk::global_registry(), Device(Device::Type::kCambricon, 0),
               Policy{"cambricon_bang.cambricon.linear_algebra.gemm.reduced"},
               Policy{"cambricon_bang.cambricon.linear_algebra.matmul.strided"});
    std::cout << "PASS short BF16 BMM\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
