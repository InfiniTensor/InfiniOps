#include <infini/ops/contracts/gated_activation.h>
#include <infini/ops/contracts/gated_activation_backward.h>
#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <cstdint>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using F = contracts::GatedActivation;
using B = contracts::GatedActivationBackward;
using Bits = std::uint16_t;
constexpr auto dtype = DataType::kBFloat16;
constexpr Bits guard = 0xc2c6;

// BF16 bits for x, up, dy, then (y, dgate, dup) for SiLU and tanh GELU.
// Calculated in double with ties-to-even at both BF16 boundaries. Omitting
// round(dy*up) changes row 0 dgate to 3f5c / 3f81. Omitting round(act)
// changes row 1 SiLU y to 3eef and row 2 GELU dup to be93.
constexpr Bits examples[][9] = {
  {0x3f00, 0x3f84, 0x3f90, 0x3ea4, 0x3f5b, 0x3eb3, 0x3eb7, 0x3f80, 0x3ec7},
  {0x3f00, 0x3fc0, 0x3f84, 0x3eee, 0x3f93, 0x3ea4, 0x3f05, 0x3fac, 0x3eb7},
  {0xbf80, 0x3f30, 0x3fe8, 0xbe3e, 0x3db9, 0xbefa, 0xbde0, 0xbdd4, 0xbe94},
  {0x3f90, 0xbf18, 0xbed2, 0xbf01, 0x3e70, 0xbeb2, 0xbf14, 0x3e8a, 0xbecd},
  {0x8000, 0x4000, 0xbf80, 0x8000, 0xbf80, 0x0000, 0x8000, 0xbf80, 0x0000},
  {0x7f80, 0x3f80, 0x3f80, 0x7f80, 0x7fc0, 0x7f80, 0x7f80, 0x7fc0, 0x7f80},
  {0xff80, 0x3f80, 0x3f80, 0x7fc0, 0x7fc0, 0x7fc0, 0x7fc0, 0x7fc0, 0x7fc0},
  {0x7fc1, 0x3f80, 0x3f80, 0x7fc0, 0x7fc0, 0x7fc0, 0x7fc0, 0x7fc0, 0x7fc0}
};

struct Storage {
  std::vector<Bits> data;
  std::unique_ptr<void, decltype(&cudaFree)> allocation{nullptr, cudaFree};
  explicit Storage(std::size_t n) : data(n + 32, guard) {
    void *p = nullptr;
    checked(cudaMalloc(&p, bytes()));
    allocation.reset(p);
  }
  std::size_t bytes() const { return data.size() * sizeof(Bits); }
  Bits *at(std::size_t i) { return static_cast<Bits *>(allocation.get()) + i; }
  void upload() { checked(cudaMemcpy(at(0), data.data(), bytes(), cudaMemcpyHostToDevice)); }
  void check(bool outputs = false) {
    std::vector<Bits> got(data.size());
    checked(cudaMemcpy(got.data(), at(0), bytes(), cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < data.size(); ++i) {
      if (got[i] == data[i]) continue;
      if (outputs && data[i] == 0x7fc0 && (got[i] & 0x7fff) > 0x7f80) continue;
      std::cerr << "index " << i << " expected " << data[i] << " got " << got[i] << '\n';
      throw std::runtime_error("gated activation value or guard mismatch");
    }
  }
};

void exercise(Context ctx, Context other, int act, std::size_t width, bool split, int step,
              std::size_t rows = 5) {
  const auto pitch = width * step * (split ? 2 : 1);
  const auto span = rows * pitch;
  Storage x(span), u(span), dy(span), y(span), dg(span), du(span);
  auto view = [&](Bits *ptr) {
    return Tensor(ptr, {rows, width}, dtype, ctx.device, {std::ptrdiff_t(pitch), step});
  };
  const auto delta = split ? width * step : 0;
  auto forward = [&](int off) -> F::Args {
    return {view(x.at(off)), view((split ? x : u).at(off + delta)), view(y.at(off))};
  };
  auto backward = [&](int off) -> B::Args {
    auto a = forward(off);
    return {view(dy.at(off)), a.gate, a.up, view(dg.at(off)), view((split ? dg : du).at(off + delta))};
  };
  auto &reg = sdk::global_registry();
  auto f = reg.prepare<F>(ctx, forward(8), {act});
  auto b = reg.prepare<B>(ctx, backward(8), {act});
  require(f.provider_id() == "nvidia.cuda.gated_activation" &&
          b.provider_id() == "nvidia.cuda.gated_activation_backward", "unexpected provider");
  require(!f.workspace_size_in_bytes() && !b.workspace_size_in_bytes(), "unexpected workspace");
  const auto a = forward(8);
  const Tensor none(nullptr, {rows, width}, dtype, ctx.device);
  require(bool(reg.can_prepare<B>(ctx, {none, a.gate, a.up, none, none}, {act})), "metadata probe");
  require(!reg.can_prepare<F>(ctx, a, {2}), "invalid mode");
  require(!reg.can_prepare<F>(ctx, {a.gate, a.up, a.gate}, {act}), "overlapping output");
  const Tensor empty(nullptr, {0, width}, dtype, ctx.device);
  require(!reg.can_prepare<F>(ctx, {empty, empty, empty}, {act}), "empty tensor");
  auto missing = ctx;
  missing.stream = nullptr;
  require(!reg.can_prepare<F>(missing, a, {act}), "null stream");
  require(!f.run_if_supported(other, a, {act}) &&
          !b.run_if_supported(other, backward(8), {act}), "changed stream");
  require(!f.run_if_supported(ctx, a, {1 - act}), "changed mode");
  require(!f.run_if_supported(ctx, {view(nullptr), a.up, a.y}, {act}), "null input");
  require(!b.run_if_supported(ctx, {view(nullptr), a.gate, a.up, view(dg.at(8)), view(du.at(8))},
                              {act}), "null dy");
  for (int off : {8, 9}) {
    for (auto s : {&x, &u, &dy, &y, &dg, &du}) std::fill(s->data.begin(), s->data.end(), guard);
    y.upload();
    dg.upload();
    du.upload();
    for (std::size_t i = 0; i < rows * width; ++i) {
      const auto j = off + (i / width) * pitch + (i % width) * step;
      const auto &e = examples[(i + off) % 8];
      x.data[j] = e[0];
      (split ? x : u).data[j + delta] = e[1];
      dy.data[j] = e[2];
      y.data[j] = e[3 + 3 * act];
      dg.data[j] = e[4 + 3 * act];
      (split ? dg : du).data[j + delta] = e[5 + 3 * act];
    }
    x.upload();
    u.upload();
    dy.upload();
    checked(cudaDeviceSynchronize());
    f.run(ctx, forward(off));
    b.run(ctx, backward(off));
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    x.check();
    u.check();
    dy.check();
    y.check(true);
    dg.check(true);
    du.check(true);
  }
  std::cout << f.provider_id() << ' ' << b.provider_id() << " act=" << act << " width=" << width
            << " rows=" << rows << " split=" << split << " step=" << step << " PASS\n";
}
} // namespace

int main() {
  try {
    checked(cudaSetDevice(0));
    Stream s, t;
    Context first{Device(Device::Type::kNvidia, 0)}, second{first.device};
    first.stream = s.handle;
    second.stream = t.handle;
    for (int act : {0, 1}) {
      for (bool split : {false, true}) {
        exercise(first, second, act, 1024, split, 1);
        exercise(second, first, act, 257, split, 1);
      }
      // Only a dense view allows a vector to cross an odd-width row.
      exercise(first, second, act, 257, false, 1, 4);
      exercise(first, second, act, 257, true, 1, 4);
      exercise(first, second, act, 11, false, 3);
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
