#include <infini/ops/contracts/safe_softmax.h>
#include <infini/ops/contracts/softmax_backward.h>
#include "../metax_device_fixture.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <utility>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Safe = contracts::SafeSoftmax;
using Back = contracts::SoftmaxBackward;
constexpr size_t width = 4096, chunk = width * 64;

void fixture(float *x, float *g, size_t first) {
  for (size_t i = 0; i < chunk; ++i) {
    const size_t r = first + i / width, c = i % width;
    float value = (int((r * 401 + c * 79) % 509) - 254) / 13.f;
    switch (r % 32) {
    case 0: value = -INFINITY; break;
    case 1: value = c ? -INFINITY : NAN; break;
    case 2: value = c + 1 == width ? -NAN : -INFINITY; break;
    case 3: value = c == width / 2 ? INFINITY : -INFINITY; break;
    case 4: value = c == r % width ? std::numeric_limits<float>::lowest() : -INFINITY; break;
    case 5: value = c + 1 == width ? -0.f : -INFINITY; break;
    case 6: if (c + 1 == width) value = INFINITY; break;
    case 7: if (!c) value = -INFINITY; break;
    case 9: value = std::numeric_limits<float>::lowest(); break;
    case 10: value = c ? 0.f : std::numeric_limits<float>::denorm_min(); break;
    case 11: if (!c) value = 100.f; break;
    }
    if (r == 8 && !c) require(value == -0x1.ec4ec4p+2f, "lost 2-ULP regression input");
    x[i] = value;
    g[i] = (int((r * 73 + c * 113) % 271) - 135) * 0x1p-7f;
  }
}

void exercise(size_t heads, Context ctx, mcStream_t other) {
  const size_t rows = heads * width, n = rows * width, stride = n + 16;
  const auto &reg = sdk::global_registry();
  constexpr auto fp = DataType::kFloat32;
  void *raw{};
  check(mcMalloc(&raw, 6 * stride * sizeof(float)));
  std::unique_ptr<void, decltype(&mcFree)> owner(raw, mcFree);
  check(mcMemset(raw, 0xa5, 6 * stride * sizeof(float)));
  auto *x = static_cast<float *>(raw) + 4, *g = x + stride;
  auto *a = g + stride, *b = a + stride, *da = b + stride, *db = da + stride;
  auto flat = [&](float *p) { return Tensor(p, {rows, width}, fp, ctx.device); };
  auto full = [&](float *p) { return Tensor(p, {1, heads, width, width}, fp, ctx.device); };
  const Policy id{std::string("metax.maca.safe_softmax.staged:") + Safe::hash};
  const Policy original{std::string("metax.maca.safe_softmax:") + Safe::hash};
#ifdef METAX_TEST_STAGED_DEFAULT
  const Policy expected{std::string("metax.maca.safe_softmax.prefer_staged:") + Safe::hash};
  require(reg.is_composed<Safe>(expected.provider_id, ctx.device.type()) &&
              !reg.is_composed<Safe>(id.provider_id, ctx.device.type()) &&
              !reg.replaceable<Safe>(ctx), "lost child qualification or standalone variant");
  auto explicit_plan = reg.prepare<Safe>(ctx, {flat(x), flat(b)}, {-1}, id);
  require(explicit_plan.provider_id() == id.provider_id, "explicit staged ID changed");
  auto base = reg.prepare<Safe>(ctx, {flat(x), flat(a)}, {-1}, original);
  auto test = reg.prepare<Safe>(ctx, {flat(x), flat(b)}, {-1});
#else
  const auto &expected = id;
  auto base = reg.prepare<Safe>(ctx, {flat(x), flat(a)}, {-1});
  auto test = reg.prepare<Safe>(ctx, {flat(x), flat(b)}, {-1}, id);
#endif
  require(base.provider_id() == original.provider_id, "wrong reference provider");
  require(test.provider_id() == expected.provider_id && !test.workspace_size_in_bytes(), "wrong variant");
  auto vjp = reg.prepare<Back>(ctx, {full(g), full(a), full(da)}, {3});
  require(!vjp.workspace_size_in_bytes(), "unexpected VJP workspace");
  require(!reg.can_prepare<Safe>(ctx, {flat(x), flat(b)}, {0}, id), "non-last axis");
  require(!reg.can_prepare<Safe>(ctx, {full(x), full(b)}, {-1}, id), "unflattened input");
  require(!test.run_if_supported(ctx, {flat(x), flat(x)}, {-1}), "exact alias");
  require(!test.run_if_supported(ctx, {flat(x), flat(x+1)}, {-1}), "partial alias");
  Tensor unaligned(reinterpret_cast<char *>(b)+1, {rows, width}, fp, ctx.device);
  require(!test.run_if_supported(ctx, {flat(x), unaligned}, {-1}), "byte-shifted output");
  Tensor strided(x, {rows, width}, fp, ctx.device, {1, static_cast<Tensor::Stride>(rows)});
  require(!reg.can_prepare<Safe>(ctx, {strided, flat(b)}, {-1}, id), "strided input");
  auto bad = ctx;
  bad.stream = nullptr;
  require(!test.run_if_supported(bad, {flat(x), flat(b)}, {-1}), "null stream");

  std::vector<float> in(chunk), grad(chunk), first(chunk), second(chunk);
  const size_t bytes = chunk * sizeof(float);
  auto initial = ctx.stream;
  for (unsigned shift : {0u, 1u}) {
    ctx.stream = shift ? other : initial;
    auto *input = x + shift, *ya = a + shift, *yb = b + shift;
    check(mcMemset(raw, 0xa5, 6 * stride * sizeof(float)));
    for (size_t i = 0; i < n; i += chunk) {
      fixture(in.data(), grad.data(), i / width);
      check(mcMemcpy(input + i, in.data(), bytes, mcMemcpyHostToDevice));
      check(mcMemcpy(g + i, grad.data(), bytes, mcMemcpyHostToDevice));
    }
    check(mcDeviceSynchronize());
    base.call(ctx, {flat(input), flat(ya)});
    require(test.run_if_supported(ctx, {flat(input), flat(yb)}, {-1}), "stream/pointer rebind");
    vjp.call(ctx, {full(g), full(ya), full(da)});
    vjp.call(ctx, {full(g), full(yb), full(db)});
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    for (size_t i = 0; i < n; i += chunk) {
      fixture(in.data(), grad.data(), i / width);
      auto read = [&](float *p, float *to) { check(mcMemcpy(to, p+i, bytes, mcMemcpyDeviceToHost)); };
      read(input, first.data()); read(g, second.data());
      require(!std::memcmp(first.data(), in.data(), bytes) && !std::memcmp(second.data(), grad.data(), bytes),
              "input or upstream gradient changed");
      for (auto pair : {std::make_pair(ya, yb), std::make_pair(da, db)}) {
        read(pair.first, first.data()); read(pair.second, second.data());
        if (std::memcmp(first.data(), second.data(), bytes)) {
          size_t j = 0;
          while (j < chunk && !std::memcmp(&first[j], &second[j], sizeof(float))) ++j;
          std::cerr << (pair.first == ya ? "forward" : "VJP") << " mismatch index " << i + j
                    << std::hexfloat << " default " << first.at(j) << " staged " << second.at(j) << '\n';
          throw std::runtime_error("changed bits");
        }
        if (pair.first == ya)
          for (size_t j = 0; j < chunk; ++j) {
            auto kind = (j / width) % 32;
            if (!kind) require(second[j] == 0.f && !std::signbit(second[j]), "masked zero");
            if ((kind >= 1 && kind <= 3) || kind == 6) require(std::isnan(second[j]), "NaN lost");
          }
      }
    }
    for (auto *p : {input, g, ya, yb, da, db})
      for (auto *edge : {p - 1, p + n}) {
        std::uint32_t value;
        check(mcMemcpy(&value, edge, sizeof(value), mcMemcpyDeviceToHost));
        require(value == 0xa5a5a5a5u, "guard changed");
      }
    std::cout << "verified heads=" << heads << " shift=" << shift << " id=" << test.provider_id()
              << " backward=" << vjp.provider_id() << '\n';
  }

  // Refill with dense finite scores. Only time retained forward submissions,
  // alternating the synchronization order on every pair.
  ctx.stream = initial;
  for (size_t i = 0; i < n; i += chunk) {
    for (size_t j = 0; j < chunk; ++j) in[j] = (int((i+j)*137 % 4093) - 2046) / 256.f;
    check(mcMemcpy(x+i, in.data(), bytes, mcMemcpyHostToDevice));
  }
  check(mcDeviceSynchronize());
  const Safe::Args left{flat(x), flat(a)}, right{flat(x), flat(b)};
  for (int pair = -6; pair < 24; ++pair) {
    for (int i : {0, 1}) {
      const bool candidate = (pair % 2 != 0) != (i != 0);
      auto start = std::chrono::steady_clock::now();
      if (candidate) test.call(ctx, right); else base.call(ctx, left);
      check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
      const auto dt = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start);
      if (pair >= 0) std::cout << "sample " << heads << " " << pair << " " << candidate << " " << dt.count() << '\n';
    }
  }
  for (size_t i = 0; i < n; i += chunk) {
    check(mcMemcpy(first.data(), a+i, bytes, mcMemcpyDeviceToHost));
    check(mcMemcpy(second.data(), b+i, bytes, mcMemcpyDeviceToHost));
    require(!std::memcmp(first.data(), second.data(), bytes), "dense timed output changed");
  }
}
} // namespace

int main() try {
  int count{};
  check(mcGetDeviceCount(&count));
  require(count == 1, "expose exactly one authorized device");
  check(mcSetDevice(0));
  infini::rt::set_runtime_device_type(Device::Type::kMetax);
  Stream first, other;
  Context ctx(Device(Device::Type::kMetax, 0));
  ctx.stream = first.value;
  for (size_t h : {8, 16}) exercise(h, ctx, other.value);
  std::cout << "PASS staged safe softmax\n";
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
