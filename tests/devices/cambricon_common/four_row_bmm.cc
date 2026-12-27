#include "device.h"
#include <infini/ops/contracts/gemm.h>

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
const Policy reduced{"cambricon_bang.cambricon.linear_algebra.gemm.reduced"};

float widen(Word x) {
  std::uint32_t bits = std::uint32_t(x) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

Word narrow(float f) {
  if (std::isnan(f)) return 0x7fc0;
  std::uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  const Word top = bits >> 16, tail = bits;
  return top + (tail > 0x8000 || (tail == 0x8000 && (top & 1)));
}

enum Op { dV, dP, dKt, dQ, square };
struct Case {
  Op op;
  int heads = 16, group = 0;
  int width = 72;
  bool dense = false, pad = false, share_a = false, share_b = false;
  int flags = 0;
  float alpha = 1.f;
  int rows() const { return op == dKt ? width : 4; }
  int depth() const { return op == dP ? width : 4; }
  int cols() const { return op == dV || op == dQ ? width : 4; }
  Gemm::Attrs attrs() const {
    Gemm::Attrs v;
    v.trans_a = flags & 1;
    v.trans_b = (flags >> 1) & 1;
    v.alpha = alpha;
    v.allow_split_k = !(flags & 1);
    v.allow_reduced_precision_reduction = !(flags & 2);
    return v;
  }
};

struct Matrix {
  Matrix(Device device, int h, int m, int n, bool transpose, int group, bool share,
         bool flag, int offset, bool pad = false)
      : start(offset + std::max(0, group - h) * (transpose ? m : n)),
        batch(share ? 0 : group ? (h == 1 && transpose ? group * m * n : transpose ? m : n)
                              : m * (n + pad)),
        row(transpose ? 1 : (n + pad) * std::max(1, group)),
        col(transpose ? m * std::max(1, group) : 1),
        words(start + (h - 1) * batch + (m - 1) * row + (n - 1) * col + 33, 0xdead),
        buf(words.size() * sizeof(Word)),
        view(static_cast<Word *>(buf.data) + start,
             {std::size_t(share ? 1 : h), std::size_t(flag ? n : m), std::size_t(flag ? m : n)},
             bf16, device, {batch, flag ? col : row, flag ? row : col}) {}
  Word &at(int t, int i, int j) { return words[start + t * batch + i * row + j * col]; }
  int start, batch, row, col;
  std::vector<Word> words;
  Buffer buf;
  Tensor view;
};

// The four products occur in this order in attention backward. An input
// sliced from a longer group keeps its physical head pitch.
struct Sample {
  Sample(Device d, Case c, int offset, bool extreme)
      : a(d, c.heads, c.rows(), c.depth(), c.op == dV || (c.op == square && c.dense) ||
          (c.op == dKt && !c.dense),
          c.op == dKt && !c.dense ? c.group : 0, c.share_a, c.flags & 1, offset),
        b(d, c.heads, c.depth(), c.cols(), c.op == dP || (c.op == dKt && c.dense),
          c.op == dP || c.op == dQ || c.op == dV ? c.group : 0, c.share_b, c.flags & 2, offset),
        y(d, c.heads, c.rows(), c.cols(), false, 0, false, false, offset, c.pad),
        args{a.view, b.view, y.view} {
    auto value = [offset](int x) { return narrow(((x * 73 + x / 3 + 31 * offset) % 233 - 116) / 43.f); };
    for (int t = 0; t < c.heads; ++t) {
      for (int i = 0; i < c.rows(); ++i)
        for (int k = 0; k < c.depth(); ++k) a.at(t, i, k) = value((t * c.rows() + i) * c.depth() + k);
      for (int k = 0; k < c.depth(); ++k)
        for (int j = 0; j < c.cols(); ++j) b.at(t, k, j) = value(13 + (t * c.depth() + k) * c.cols() + j);
    }
    if (extreme) {
      const Word rows[][4] = {
          {0x8000,0x8000,0x8000,0x8000}, {1,0,0,0}, {0x7f80,0,0,0}, {0x7fc1,0,0,0},
          {0x7f7f,0x7f7f,0,0}, {0x4b80,0x3f80,0xcb80,0}, {0x4400,0x3f80,0xc400,0},
          {0x3f80,0x3b80,0,0}, {0x3f80,0x3c40,0,0}, {0x7f80,0xff80,0,0},
          {0xff81,0,0,0}, {0xffff,0,0,0}};
      for (int t = 0; t < c.heads; ++t) {
        for (int k = 0; k < c.depth(); ++k) {
          a.at(t, 0, k) = k < 4 ? rows[t % 12][k] : 0;
          b.at(t, k, 0) = narrow(1.f);
        }
        b.at(t, 0, 1) = 0xffc3;
      }
    }
    a.buf.put(a.words);
    b.buf.put(b.words);
    y.buf.put(y.words);
    for (int t = 0; t < c.heads; ++t)
      for (int i = 0; i < c.rows(); ++i)
        for (int j = 0; j < c.cols(); ++j) {
          float sum = 0.f;
          for (int k = 0; k < c.depth(); ++k)
            sum += widen(a.at(t, i, k)) * widen(b.at(t, k, j));
          y.at(t, i, j) = narrow(c.alpha == 0.f ? 0.f : c.alpha * sum);
        }
  }
  void verify() const {
    require(a.buf.get<Word>() == a.words && b.buf.get<Word>() == b.words, "BMM wrote input");
    const auto got = y.buf.get<Word>();
    for (std::size_t i = 0; i < got.size(); ++i)
      if (got[i] != y.words[i])
        throw std::runtime_error("BMM index " + std::to_string(i) + " expected " +
                                 std::to_string(y.words[i]) + " got " + std::to_string(got[i]));
  }
  Matrix a, b, y;
  Gemm::Args args;
};

// Each sign has 127 nonzero BF16 NaN payloads. Exercise all of them
// through the actual reduction and require a positive canonical quiet NaN.
void canonical_nans(const sdk::Registry &r, Context &ctx, const Policy &policy, Case c) {
  Sample s(ctx.device, c, 1, false);
  auto plan = r.prepare<Gemm>(ctx, s.args, c.attrs(), policy);
  for (int start = 0; start < 254; start += c.heads * c.rows()) {
    std::fill(s.y.words.begin(), s.y.words.end(), Word(0xdead));
    s.y.buf.put(s.y.words);
    for (int t = 0; t < c.heads; ++t)
      for (int i = 0; i < c.rows(); ++i) {
        const int index = (start + t * c.rows() + i) % 254;
        s.a.at(t, i, 0) = (index < 127 ? 0x7f81 : 0xff81) + index % 127;
        for (int j = 0; j < c.cols(); ++j)
          s.y.at(t, i, j) = 0x7fc0;
      }
    s.a.buf.put(s.a.words);
    plan.run(ctx, s.args);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    s.verify();
  }
}

void regression(const sdk::Registry &r, Device d, const Policy &policy) {
  Queue first, second;
  Context ctx(d);
  auto test = [&](Case c) {
    Sample x(d, c, 0, false), z(d, c, 1, true);
    auto v = c.attrs();
    ctx.stream = first.value;
    auto p = r.prepare<Gemm>(ctx, x.args, v, policy);
    require(!p.workspace_size_in_bytes(), "unexpected workspace");
    p.run(ctx, x.args);
    check(cnrtQueueSync(first.value));
    x.verify();
    ctx.stream = second.value;
    require(p.run_if_supported(ctx, z.args, v), "rebind rejected");
    check(cnrtQueueSync(second.value));
    z.verify();
    // Keep the output shape and strides valid so only aliasing can reject it.
    Buffer shared(std::max({x.a.buf.bytes, x.b.buf.bytes, x.y.buf.bytes}) + sizeof(Word));
    for (bool left : {false, true}) {
      auto alias = x.args;
      (left ? alias.a : alias.b).data() = shared.data;
      for (int offset : {0, 1}) {
        alias.y.data() = static_cast<Word *>(shared.data) + offset;
        require(!r.can_prepare<Gemm>(ctx, alias, v, policy), "accepted alias");
        require(!p.run_if_supported(ctx, alias, v), "accepted rebound alias");
      }
    }
    Tensor overlap(x.y.view.data(), {std::size_t(c.heads), std::size_t(c.rows()), std::size_t(c.cols())},
                   bf16, d, {x.y.batch, 1, 1});
    require(!r.can_prepare<Gemm>(ctx, {x.a.view, x.b.view, overlap}, v, policy), "overlapping output");
    auto changed = v;
    changed.alpha = c.alpha == 1.f ? 0.5f : 1.f;
    require(!p.run_if_supported(ctx, z.args, changed), "accepted changed alpha");
    v.full_fp32 = true;
    require(!p.run_if_supported(ctx, z.args, v), "accepted changed attributes");
  };
  for (auto op : {dV, dP, dKt, dQ}) {
    for (int h : {1, 2, 7, 8, 15, 16, 17, 31, 32}) {
      test({op, h});
      test({op, h, h < 16 ? 16 : h});
    }
    for (int flags = 0; flags < 4; ++flags) {
      for (int h : {7, 8}) {
        Case c{op, h, h};
        c.flags = flags;
        test(c);
      }
    }
    for (int h : {8, 15}) {
      test({op, h, 16, 72, false, false, true});
      test({op, h, 16, 72, false, false, false, true});
    }
    test({op, 16, 16, 72, false, true});
    test({op, 33});
    // Packed groups exceed both the physical IPU count and, for the
    // larger shapes, the generic scalar work limit. Include an odd tail.
    for (int batches : {3641, 3840, 4096}) test({op, batches});
    for (int flags : {1, 2, 3}) {
      Case packed{op, 65};
      packed.flags = flags;
      test(packed);
    }
    // Larger products can only use the packed ordered route. An altered
    // binding must not fall through to the unbounded scalar loop.
    auto rejected = [&](Case c) {
      Sample x(d, c, 1, false);
      require(!r.can_prepare<Gemm>(ctx, x.args, c.attrs(), policy), "invalid packed extension");
    };
    rejected({op, 4097});
    rejected({op, 3840, 0, 72, false, true});
    rejected({op, 3840, 0, 72, false, false, true});
    Case scaled{op, 3840};
    scaled.alpha = 0.5f;
    rejected(scaled);
    for (int width : {71, 73}) test({op, 16, 0, width});
    for (float alpha : {0.f, -0.5f}) {
      Case c{op};
      c.alpha = alpha;
      test(c);
    }
  }
  test({dKt, 16, 0, 72, true});
  test({dKt, 4095, 0, 72, true});
  test({square, 4096});
  test({square, 4095, 0, 72, true});
  test({dP, 16, 32});
  test({dQ, 16, 32});
  for (int heads : {1, 3, 8, 16, 32, 33}) {
    test({square, heads});
    test({square, heads, 0, 72, true});
  }
  test({dKt, 16, 33});
  test({dP, 16, 33});
  ctx.stream = first.value;
  for (Case sample : {Case{dV}, Case{dP, 16, 16}, Case{dKt, 16, 16},
                      Case{dP, 15, 16}, Case{dKt, 15, 16},
                      Case{dQ, 16, 16}, Case{square}})
    canonical_nans(r, ctx, policy, sample);
  Case c{dKt};
  Sample compact(d, c, 0, false), interleaved(d, {dKt, 16, 16}, 0, false);
  auto p = r.prepare<Gemm>(ctx, compact.args, c.attrs(), policy);
  require(!p.run_if_supported(ctx, interleaved.args, c.attrs()), "accepted changed strides");
}
} // namespace

int main() {
  try {
    use_isolated_card();
    regression(sdk::global_registry(), Device(Device::Type::kCambricon, 0), reduced);
    std::cout << "PASS four-row BF16 BMM\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
