#include "device.h"

#include <infini/ops/contracts/residual_rms_norm.h>
#include <infini/ops/contracts/residual_rms_norm_backward.h>
#include <infini/ops/contracts/rms_norm_backward.h>
#include <infini/ops/contracts/rms_norm_with_stats.h>
#include <infini/rt/extensions.h>

#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <type_traits>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Word = std::uint16_t;
using Words = std::vector<Word>;
constexpr auto bf = DataType::kBFloat16;
constexpr std::size_t width = 2560;
constexpr Word guard = 0xc214;

Word pack(float f) {
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  return Word((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

float widen(Word b) {
  std::uint32_t u = std::uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

void domain(Context c) {
  using F = contracts::RmsNormWithStats;
  const auto &reg = sdk::global_registry();
  auto accepts = [&](std::size_t n, std::size_t d, int mode, float eps) {
    Tensor x(nullptr, {n, d}, bf, c.device), w(nullptr, {d}, bf, c.device);
    Tensor r(nullptr, {n}, DataType::kFloat32, c.device);
    return reg.can_prepare<F>(c, {x, w, x, r}, {eps, mode});
  };
  require(bool(accepts(1024, width, 1, 1.e-6f)), "missing OFFSET plan");
  for (auto d : {2432, 2559, 2561, 2688, 5120})
    require(!accepts(340, d, 1, 1.e-6f), "unexpected width");
  require(!accepts(1025, width, 1, 1.e-6f) && !accepts(0, width, 1, 1.e-6f) &&
              !accepts(340, width, 0, 1.e-6f) && !accepts(340, width, 1, 0.f) &&
              !accepts(340, width, 1, std::numeric_limits<float>::infinity()),
          "invalid domain");
  c.stream = nullptr;
  require(!accepts(340, width, 1, 1.e-6f), "missing queue");
}

template<bool Residual>
void run(Context c, cnrtQueue_t other, std::size_t rows, bool dw, bool dsum, bool sparse = false) {
  using F = std::conditional_t<Residual, contracts::ResidualRmsNorm, contracts::RmsNormWithStats>;
  using B = std::conditional_t<Residual, contracts::ResidualRmsNormBackward, contracts::RmsNormBackward>;
  const auto &reg = sdk::global_registry();
  const auto n = rows * width;
  Words x(n + 4, guard), skip(x), sum(x), y(x), dy(x), dx(x), ds(x);
  Words w(width + 4, guard), grad(w);
  std::vector<float> r(rows + 4, -71.f);
  Buffer X(x.size()*2), S(X.bytes), A(X.bytes), Y(X.bytes), D(X.bytes), Z(X.bytes),
      G(X.bytes), H(X.bytes), W(w.size()*2), V(W.bytes), R(r.size()*4), scratch(32*width*4);
  auto forward = [&](std::size_t i, bool overlap = false) {
    auto mat = [&](Buffer &b) { return Tensor(static_cast<Word *>(b.data)+i, {rows,width}, bf, c.device); };
    Tensor wt(static_cast<Word *>(W.data)+i, {width}, bf, c.device);
    Tensor rs(static_cast<float *>(R.data)+i, {rows}, DataType::kFloat32, c.device);
    if constexpr (Residual) return typename F::Args{mat(X), mat(S), wt, mat(A), mat(overlap ? X : Y), rs};
    else return typename F::Args{mat(X), wt, mat(overlap ? X : Y), rs};
  };
  auto backward = [&](std::size_t i) {
    auto f = forward(i);
    auto mat = [&](Buffer &b) { return Tensor(static_cast<Word *>(b.data)+i, {rows,width}, bf, c.device); };
    std::optional<Tensor> g, add;
    if (dw) g.emplace(static_cast<Word *>(V.data)+i, Tensor::Shape{width}, bf, c.device);
    if (dsum) add.emplace(mat(G));
    if constexpr (Residual)
      return typename B::Args{mat(D), add, f.sum, f.w, f.r, mat(Z), mat(H), g};
    else return typename B::Args{mat(D), f.x, f.w, f.r, mat(Z), g};
  };
  // For epsilon 1e-6 use a single nonzero dy in each row and column.
  // This removes reduction-order ambiguity without rounding u to BF16.
  const float eps = sparse ? 1.e-6f : 3.f;
  const float inv = 1.f / std::sqrt(1.f + eps);
  auto f = reg.prepare_for<F>(c, forward(0), {eps,1}, sdk::Use::Cached);
  auto b = reg.prepare_for<B>(c, backward(0), {eps,1}, sdk::Use::Cached);
  require(!f.workspace_size_in_bytes() && b.workspace_size_in_bytes() == (dw ? scratch.bytes : 0),
          "unexpected workspace");
  c.workspace = scratch.data;
  c.workspace_size_in_bytes = scratch.bytes;
  for (std::size_t i : {0,1}) {
    if (i) c.stream = other;
    const Words blank(n + 4, guard), vector(width + 4, guard);
    x = skip = sum = y = dy = dx = ds = blank;
    w = grad = vector;
    r.assign(rows + 4, -71.f);
    std::vector<float> acc(width);
    for (std::size_t j = 0; j < width; ++j)
      w[i+j] = pack((int(j%7)-3)/256.f);
    for (std::size_t t = 0; t < rows; ++t) {
      r[i+t] = inv;
      float dot = 0;
      for (std::size_t j = 0; j < width; ++j) {
        const auto k = i+t*width+j;
        const float sign = ((k+t)%3 ? -1.f : 1.f);
        x[k] = pack(sign);
        // 1 + 1/256 is an exact BF16 tie. Round the sum before normalizing.
        skip[k] = pack(sign/256.f);
        sum[k] = pack(sign);
        dy[k] = pack(sparse ? float(j == t) : (int((j+7*t+i)%17)-8)/8.f);
        ds[k] = pack((int(k%9)-4)/32.f);
        const float u = sign*inv, gain = 1.f+widen(w[i+j]);
        y[k] = pack(u*gain);
        dot += (widen(dy[k])*gain)*u;
        acc[j] += widen(dy[k])*u;
      }
      for (std::size_t j = 0; j < width; ++j) {
        const auto k = i+t*width+j;
        const float u = widen(x[k])*inv;
        const float p = widen(dy[k])*(1.f+widen(w[i+j]));
        dx[k] = pack(inv*(p-u*(dot/width)));
        if (dsum) dx[k] = pack(widen(dx[k])+widen(ds[k]));
      }
    }
    for (std::size_t j = 0; j < width; ++j) grad[i+j] = pack(acc[j]);
    X.put(x); S.put(skip); W.put(w); D.put(dy); G.put(ds);
    Words pad = blank, small = vector;
    std::vector<float> stats(rows+4, -71.f);
    A.put(pad); Y.put(pad); Z.put(pad); H.put(pad); V.put(small); R.put(stats);
    auto a = forward(i);
    auto bad = forward(i, true);
    require(!f.run_if_supported(c, bad, {eps,1}), "overlap accepted");
    if (sparse)
      require(y[i+6] != pack(widen(pack(inv))*(1.f+widen(w[i+6]))*(i ? 1.f : -1.f)),
              "fixture does not distinguish premature rounding");
    f.run(c, a);
    if (dw && !i) {
      Context invalid = c;
      invalid.workspace_size_in_bytes--;
      bool rejected = false;
      try {
        rejected = !b.run_if_supported(invalid, backward(i), {eps,1});
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      require(rejected, "short workspace accepted");
    }
    b.run(c, backward(i));
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(c.stream)));
    require(X.get<Word>() == x && S.get<Word>() == skip && W.get<Word>() == w &&
                D.get<Word>() == dy && G.get<Word>() == ds, "read-only input changed");
    require(R.get<float>() == r, "inverse RMS mismatch");
    require(A.get<Word>() == (Residual ? sum : blank), "saved sum mismatch");
    require(Y.get<Word>() == y, "forward mismatch");
    require(Z.get<Word>() == dx && H.get<Word>() == (Residual ? dx : blank), "data gradient mismatch");
    require(V.get<Word>() == (dw ? grad : vector), "weight gradient mismatch");
  }
  std::cout << "PASS " << rows << " residual=" << Residual << " dw=" << dw
            << " dsum=" << dsum << " eps=" << eps << " " << f.provider_id() << " " << b.provider_id() << std::endl;
}
} // namespace

int main() try {
  require(std::getenv("INFINIOPS_TEST_CAMBRICON_PCI"), "set approved PCI address");
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Queue q, other;
  Context ctx(Device(Device::Type::kCambricon, 0));
  ctx.stream = q.value;
  domain(ctx);
  for (auto rows : {1,7,8,9,255,256,257,301,330,362,407,414,1024}) {
    run<false>(ctx, other.value, rows, true, false);
    run<true>(ctx, other.value, rows, true, true);
  }
  run<false>(ctx, other.value, 330, true, false, true);
  run<true>(ctx, other.value, 330, true, true, true);
  run<false>(ctx, other.value, 330, false, false);
  run<true>(ctx, other.value, 330, false, true);
  run<true>(ctx, other.value, 330, true, false);
  run<true>(ctx, other.value, 330, false, false);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
