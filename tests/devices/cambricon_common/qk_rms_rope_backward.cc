// Standalone next test for the Cambricon ATen BANG normalization package.
// Build without FP contraction. One nonzero u per selected row and one
// contribution per weight lane make the oracle independent of reduction trees.
#include "device.h"
#include <infini/ops/contracts/qk_rms_rope_backward.h>

#include <algorithm>
#include <cstring>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Op = contracts::QkRmsRopeBackward;
using Word = std::uint16_t;
constexpr auto dtype = DataType::kBFloat16;
constexpr std::size_t tokens = 129;
constexpr Word guard = 0xdead;

Word pack(float x) {
  std::uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

float unpack(Word x) {
  std::uint32_t bits = std::uint32_t(x) << 16;
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

float rounded(float x) { return unpack(pack(x)); }

struct Storage {
  Buffer memory;
  std::vector<Word> host;
  explicit Storage(std::size_t n) : memory((n + 2) * sizeof(Word)), host(n + 2, guard) {}
  void upload() { memory.put(host); }
  void verify() const { require(memory.get<Word>() == host, "wrong data or damaged guard"); }
  Word *at(std::size_t off) { return static_cast<Word *>(memory.data) + off; }
};

struct Side {
  std::size_t heads, width, pitch;
  Storage x, dy, w, dx, dw;
  Buffer inverse;
  std::vector<float> stats;

  Side(std::size_t h, std::size_t n, std::size_t p)
      : heads(h), width(n), pitch(p), x(tokens*h*p), dy(tokens*h*n), w(n),
        dx(tokens*h*n), dw(n), inverse(tokens*h*sizeof(float)), stats(tokens*h) {}

  void initialize(std::size_t off, std::size_t r, bool offset, bool gradient,
                  const Storage &cosine, const Storage &sine) {
    // off=1 rebinds all BF16 operands one word later on the other queue.
    for (auto *dst : {&dx, &dw}) {
      std::fill(dst->host.begin(), dst->host.end(), guard);
      dst->upload();
    }
    for (std::size_t j = 0; j < width; ++j) {
      w.host[off+j] = pack(0.50390625f + (j % 5) / 16.f);
      if (gradient) dw.host[off+j] = 0;
    }
    std::vector<float> p(width), u(width);
    for (std::size_t row = 0; row < tokens*heads; ++row) {
      const auto token = row / heads;
      const auto phase = off + token*r;
      const auto start = off + row*width;
      const auto lane = token == 0 ? 0 : token == 64 ? r/2 : width-1;
      const bool selected = row % heads == heads-1 && token % 64 == 0;
      stats[row] = 0.99609375f + (row % 3) / 8.f;
      for (std::size_t j = 0; j < width; ++j)
        dy.host[start+j] = pack(0.25390625f + ((j + row + off) % 11) / 32.f);
      float dot = 0;
      for (std::size_t j = 0; j < width; ++j) {
        auto &value = x.host[off + row*pitch + j];
        value = selected && j == lane ? pack(1.0078125f) : 0;
        u[j] = unpack(value) * stats[row];
        float g = unpack(dy.host[start+j]);
        if (j < r) {
          const auto partner = (j + r/2) % r;
          float mix = rounded(unpack(dy.host[start+partner]) * unpack(sine.host[phase+partner]));
          g = rounded(rounded(g * unpack(cosine.host[phase+j])) + (j < r/2 ? mix : -mix));
        }
        float weight = unpack(w.host[off+j]);
        p[j] = offset ? g * (1.f + weight) : rounded(g * weight);
        dot += p[j] * u[j];
        if (gradient && value) dw.host[off+j] = pack(g * (offset ? u[j] : rounded(u[j])));
      }
      for (std::size_t j = 0; j < width; ++j)
        dx.host[start+j] = pack(stats[row] * (p[j] - u[j] * (dot / width)));
    }
    x.upload();
    dy.upload();
    w.upload();
    inverse.put(stats);
  }

  void verify() const {
    for (auto *item : {&x, &dy, &w, &dx, &dw}) item->verify();
    require(inverse.get<float>() == stats, "modified saved inverse RMS");
  }
};

void exercise(const sdk::Registry &registry, std::size_t n, std::size_t r,
              bool offset, unsigned mask) {
  const Device dev(Device::Type::kCambricon, 0);
  Queue first, second;
  Context ctx(dev);
  ctx.stream = first.value;
  Side q(n == 256 ? 24 : 32, n, 2*n), k(n == 256 ? 4 : 8, n, n);
  Storage cosine(tokens*r), sine(tokens*r);
  const Op::Attrs attrs{1.e-6f, offset, r == n ? 0 : static_cast<int64_t>(r)};
  auto args = [&](std::size_t off, Word *dq) -> Op::Args {
    auto rows = [&](Side &s, Word *data, std::size_t pitch) {
      auto step = static_cast<Tensor::Stride>(pitch);
      return Tensor(data, {tokens, s.heads, n}, dtype, dev,
                    {static_cast<Tensor::Stride>(s.heads)*step, step, 1});
    };
    auto weight = [&](Storage &s) { return Tensor(s.at(off), {n}, dtype, dev); };
    auto saved = [&](Side &s) {
      return Tensor(s.inverse.data, {tokens, s.heads}, DataType::kFloat32, dev);
    };
    return {rows(q, q.dy.at(off), n), rows(k, k.dy.at(off), n),
            rows(q, q.x.at(off), q.pitch), rows(k, k.x.at(off), k.pitch),
            weight(q.w), weight(k.w), Tensor(cosine.at(off), {tokens,r}, dtype, dev),
            Tensor(sine.at(off), {tokens,r}, dtype, dev), saved(q), saved(k),
            rows(q, dq, n), rows(k, k.dx.at(off), n),
            mask & 1 ? std::optional<Tensor>(weight(q.dw)) : std::nullopt,
            mask & 2 ? std::optional<Tensor>(weight(k.dw)) : std::nullopt};
  };
  auto plan = registry.prepare<Op>(ctx, args(0, q.dx.at(0)), attrs);
  Buffer workspace(plan.workspace_size_in_bytes());
  ctx.workspace = workspace.data;
  ctx.workspace_size_in_bytes = workspace.bytes;
  for (std::size_t off : {0u, 1u}) {
    ctx.stream = off ? second.value : first.value;
    for (std::size_t i = 0; i < tokens*r; ++i) {
      cosine.host[off+i] = pack(0.75390625f + (i % 5) / 32.f);
      sine.host[off+i] = pack((i % r < r/2 ? 0.126953125f : 0.37890625f) + (i % 3) / 32.f);
    }
    cosine.upload();
    sine.upload();
    q.initialize(off, r, offset, mask & 1, cosine, sine);
    k.initialize(off, r, offset, mask & 2, cosine, sine);
    for (auto *alias : {q.dy.at(off), q.dy.at(off+1)})
      require(!plan.run_if_supported(ctx, args(off, alias), attrs), "accepted overlapping dq");
    plan.call(ctx, args(off, q.dx.at(off)));
    check(cnrtQueueSync(off ? second.value : first.value));
    cosine.verify();
    sine.verify();
    q.verify();
    k.verify();
  }
  std::cout << plan.provider_id() << " D=" << n << " R=" << r << " mask=" << mask << '\n';
}
} // namespace

int main() try {
  use_isolated_card();
  const auto &registry = infini::ops::sdk::global_registry();
  for (unsigned mask = 0; mask < 4; ++mask) {
    exercise(registry, 256, 64, true, mask);
    exercise(registry, 128, 128, false, mask);
  }
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
