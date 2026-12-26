#include "../ascend_common/device_fixture.h"
#include <infini/ops/contracts/gated_activation.h>
#include <infini/ops/contracts/gated_activation_backward.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using Forward = contracts::GatedActivation;
using Backward = contracts::GatedActivationBackward;
using Word = std::uint16_t;
using Words = std::vector<Word>;
constexpr auto bf = DataType::kBFloat16;
constexpr Word poison = 0x55aa;

Word round_bf(float f) {
  if (std::isnan(f)) return 0x7fc0;
  std::uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}
float expand(Word w) {
  auto bits = std::uint32_t(w) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

void compare(const Words &actual, const Words &expected, const char *name) {
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (actual[i] == expected[i] ||
        (std::isnan(expand(actual[i])) && std::isnan(expand(expected[i])))) continue;
    std::cerr << name << "[" << i << "] " << actual[i] << " expected " << expected[i] << "\n";
    throw std::runtime_error("wrong BF16 result or damaged guard");
  }
}

void exercise(const Context &ctx, const Context &other, std::size_t rows,
              std::size_t width, bool split, std::int64_t act) {
  auto &reg = sdk::global_registry();
  const Tensor::Shape shape{rows, width};
  const auto pitch = split ? 2 * width : width;
  const auto step = split ? width + 7 : width;
  auto view = [&](Word *ptr, std::size_t stride) {
    return Tensor(ptr, shape, bf, ctx.device, {static_cast<std::int64_t>(stride), 1});
  };
  auto null = view(nullptr, step), meta = view(nullptr, pitch);
  require(bool(reg.can_prepare<Backward>(ctx, {null, meta, meta, null, null}, {act})), "metadata probe");
  require(!reg.can_prepare<Forward>(ctx, {meta, meta, null}, {2}), "mode");
  require(!reg.can_prepare<Forward>(ctx, {meta, meta, Tensor(nullptr, shape, DataType::kFloat32, ctx.device)}, {act}), "dtype");
  Tensor empty(nullptr, {0, width}, bf, ctx.device);
  require(!reg.can_prepare<Forward>(ctx, {empty, empty, empty}, {act}), "empty");
  Tensor inner(nullptr, shape, bf, ctx.device, {static_cast<std::int64_t>(2 * width), 2});
  require(!reg.can_prepare<Forward>(ctx, {inner, meta, null}, {act}), "unsupported inner stride");
  auto f = reg.prepare<Forward>(ctx, {meta, meta, null}, {act});
  auto b = reg.prepare<Backward>(ctx, {null, meta, meta, null, null}, {act});
  require(!f.workspace_size_in_bytes() && !b.workspace_size_in_bytes(), "workspace");
  require(f.provider_id().find("ascend.ascendc.gated_activation:") == 0 &&
          b.provider_id().find("ascend.ascendc.gated_activation_backward:") == 0, "provider");
  unsigned staged = 0, staged_grad = 0;
  for (unsigned seed : {1u, 18u}) {
    Words gate(rows * pitch + 64, poison), up(gate), dy(rows * step + 64, poison);
    Words blank(dy), y(blank), dg(blank), du(blank);
    for (std::size_t i = 0; i < rows * width; ++i) {
      const auto gi = seed + i / width * pitch + i % width;
      const auto j = seed + i / width * step + i % width;
      const float xs[] = {0.5f, -0.5f, 0.25f, -1, 1.25f, -2, 2, 0, NAN, INFINITY, -INFINITY};
      float x = xs[(i + seed) % 11];
      float u = i % 23 == 1 ? INFINITY : (i % 17 == 1 ? NAN : 1.5f);
      float d = i % 29 == 1 ? NAN : expand(round_bf(0.19f + (i % 9) * 0.13f));
      gate[gi] = round_bf(x);
      (split ? gate[gi + width] : up[gi]) = round_bf(u);
      dy[j] = round_bf(d);
      const double z = act ? 0.7978845608028654 * (x + 0.044715 * x * x * x) : x;
      const double t = std::tanh(z);
      const double s = act ? (1 + t) / 2 : 1 / (1 + std::exp(-z));
      // ACLNN tanh-GELU uses its limiting slope at both infinities.
      const double derivative = act && std::isinf(x) ? double(x > 0) :
                                act ? s + 0.5 * x * (1 - t * t) * 0.7978845608028654 *
                                           (1 + 3 * 0.044715 * x * x)
                                    : s * (1 + x * (1 - s));
      const float a = expand(round_bf(x * s));
      y[j] = round_bf(a * u);
      du[j] = round_bf(a * d);
      dg[j] = round_bf(expand(round_bf(d * u)) * derivative);
      staged += std::isfinite(x * u) && y[j] != round_bf(x * s * u);
      staged_grad += std::isfinite(x * u * d) && dg[j] != round_bf(d * u * derivative);
    }
    Buffer<Word> g(ctx.stream, gate), u(ctx.stream, up), d(ctx.stream, dy);
    Buffer<Word> out(ctx.stream, blank), go(ctx.stream, blank), uo(ctx.stream, blank);
    auto address = [&](const Buffer<Word> &buf) {
      return static_cast<Word *>(buf.view(ctx.device, {1}, bf).data()) + seed;
    };
    auto x = view(address(g), pitch), v = view(split ? address(g) + width : address(u), pitch);
    auto grad = view(address(d), step), result = view(address(out), step);
    auto dx = view(address(go), step), dv = view(address(uo), step);
    Forward::Args fa{x, v, result};
    Backward::Args ba{grad, x, v, dx, dv};
    require(!f.run_if_supported(ctx, {x, v, null}, {act}), "null output");
    require(!b.run_if_supported(ctx, {null, x, v, dx, dv}, {act}), "null dy");
    require(!f.run_if_supported(ctx, {x, v, view(address(g) + 1, step)}, {act}), "overlap");
    require(!b.run_if_supported(ctx, {grad, x, v, dx, dx}, {act}), "gradient overlap");
    require(!f.run_if_supported(ctx, fa, {1 - act}), "changed mode");
    require(!f.run_if_supported(other, fa, {act}) && !b.run_if_supported(other, ba, {act}), "wrong stream");
    check(rt::StreamSynchronize(other.stream), "drain other");
    out.compare(blank);
    go.compare(blank);
    uo.compare(blank);
    f.run(ctx, fa);
    b.run(ctx, ba);
    check(rt::StreamSynchronize(ctx.stream), "drain owner");
    auto verify = [&] {
      compare(out.read(), y, "y");
      compare(go.read(), dg, "dgate");
      compare(uo.read(), du, "dup");
      g.compare(gate);
      u.compare(up);
      d.compare(dy);
    };
    verify();
    // Finish every upload and owner submission before crossing streams.
    reg.prepare<Forward>(other, fa, {act}).run(other, fa);
    reg.prepare<Backward>(other, ba, {act}).run(other, ba);
    check(rt::StreamSynchronize(other.stream), "finish second plan");
    verify();
  }
  if (rows * width > 128) require(staged && staged_grad, "missing rounding witnesses");
  std::cout << "PASS " << rows << "x" << width << " split=" << split << " act=" << act
            << " staged=" << staged << "/" << staged_grad << " " << f.provider_id()
            << " " << b.provider_id() << std::endl;
}
} // namespace

int main() {
  try {
    auto device = select_device(0);
    Stream first, second;
    Context a(device), b(device);
    a.stream = first.value;
    b.stream = second.value;
    for (auto mode : {0, 1})
      for (bool split : {false, true})
        for (auto width : {1, 15, 16, 17, 257, 4095, 4096, 4097, 10240, 12288})
          exercise(a, b, width >= 10240 ? 67 : 3, width, split, mode);
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
