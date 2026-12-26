#include <infini/ops/contracts/cat.h>
#include <infini/ops/local_providers.h>
#include "../metax_device_fixture.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Cat = contracts::Cat;
constexpr auto dtype = DataType::kFloat32;

void verify_rebinding(const sdk::Registry &registry, const Context &ctx) {
  // More than 4096 logical rows. The second input swaps the head and token
  // strides. Only the first half of each physical row belongs to the view.
  constexpr int tokens = 513, heads = 4, width = 8, pitch = 20;
  const auto views = [&](float *a, float *b, float *out) {
    return Cat::Args{{
        Tensor(a, {heads, tokens, width}, dtype, ctx.device),
        Tensor(nullptr, {heads, tokens, 0}, dtype, ctx.device),
        Tensor(b, {heads, tokens, width}, dtype, ctx.device, {2 * width, 2 * heads * width, 1})},
        Tensor(out, {heads, tokens, 2 * width}, dtype, ctx.device, {tokens * pitch, pitch, 1})};
  };
  auto plan = registry.prepare<Cat>(ctx, views(nullptr, nullptr, nullptr), {-1});
  require(plan.provider_id() == std::string("metax.maca.cat:") + Cat::hash &&
              !plan.workspace_size_in_bytes() && !plan.capture_safe(), "unexpected Cat plan");
  for (int shift : {0, 1, 2}) {
    std::vector<float> a(heads * tokens * width + 4), b(2 * a.size());
    std::vector<float> expected(heads * tokens * pitch + 4, -37);
    for (int h = 0; h < heads; ++h)
      for (int t = 0; t < tokens; ++t)
        for (int k = 0; k < width; ++k) {
          const auto row = h * tokens + t;
          const auto value = float(1 + row * width + k + shift);
          a[shift + row * width + k] = value;
          b[shift + (t * heads + h) * 2 * width + k] = -value;
          expected[shift + row * pitch + k] = value;
          expected[shift + row * pitch + width + k] = -value;
        }
    Buffer x(a), y(b), z(std::vector<float>(expected.size(), -37));
    auto ptr = [shift](Buffer &buf) { return static_cast<float *>(buf.storage.get()) + shift; };
    auto args = views(ptr(x), ptr(y), ptr(z));
    const Cat::Args changed{{args.inputs[2], args.inputs[1], args.inputs[0]}, args.out};
    bool rejected = false;
    try {
      plan.call(ctx, changed);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    require(rejected && z.matches(std::vector<float>(expected.size(), -37)), "changed Cat order");
    plan.call(ctx, args);
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    require(z.matches(expected) && x.matches(a) && y.matches(b), "Cat rebind or padding");
  }
}

void verify_views(const sdk::Registry &registry, const Context &ctx) {
  Buffer a({1, 2, 3, 4}), b({5, 6}), out(std::vector<float>(9, -1));
  const Tensor left(a.storage.get(), {2, 2}, dtype, ctx.device);
  const Tensor right(b.storage.get(), {2, 2}, dtype, ctx.device, {0, 1});
  const Tensor dst(out.storage.get(), {4, 2}, dtype, ctx.device);
  const Tensor empty(nullptr, {0, 2}, dtype, ctx.device);
  const Cat::Args args{{left, empty, right}, dst};
  auto plan = registry.prepare<Cat>(ctx, args, {0});
  plan.call(ctx, args);
  auto noop = registry.prepare<Cat>(ctx, {{empty, empty}, empty}, {0});
  noop.call(ctx, {{empty, empty}, empty});
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  require(out.matches({1, 2, 3, 4, 5, 6, 5, 6, -1}), "Cat broadcast and empty slices");
  require(!registry.can_prepare<Cat>(Context(ctx.device), args, {0}) &&
              !registry.can_prepare<Cat>(ctx, {{left}, left}, {0}) &&
              !registry.can_prepare<Cat>(ctx, {{left}, right}, {0}) &&
              !registry.can_prepare<Cat>(ctx, {{}, empty}, {0}), "invalid Cat accepted");

  // A rank outside the kernel limit retains both the copy route and its budget.
  const auto high_rank = [&](std::size_t rows, void *target) {
    Tensor::Shape shape{1, 1, 1, 1, 1, 1, 1, rows, 2};
    return Cat::Args{{Tensor(b.storage.get(), shape, dtype, ctx.device, {0, 0, 0, 0, 0, 0, 0, 0, 1})},
                     Tensor(target, shape, dtype, ctx.device)};
  };
  auto fallback = registry.prepare<Cat>(ctx, high_rank(4, out.storage.get()), {0});
  fallback.call(ctx, high_rank(4, out.storage.get()));
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  require(out.matches({5, 6, 5, 6, 5, 6, 5, 6, -1}), "Cat high rank copy");
  require(!registry.can_prepare<Cat>(ctx, high_rank(4097, nullptr), {0}), "Cat copy budget");
}

void verify_shards(const sdk::Registry &registry, const Context &ctx) {
  // Skewed slices skip the balanced gather. The last slice crosses a block
  // boundary, and the shifted binding requires the wide-row copy fallback.
  constexpr std::size_t rows = 8, width = 32772, pitch = width + 20;
  auto views = [&](float *a, float *b, float *y) {
    return Cat::Args{{Tensor(a, {rows, 20}, dtype, ctx.device),
                      Tensor(nullptr, {rows, 0}, dtype, ctx.device),
                      Tensor(b, {rows, width}, dtype, ctx.device)},
                     Tensor(y, {rows, pitch}, dtype, ctx.device)};
  };
  auto plan = registry.prepare<Cat>(ctx, views(nullptr, nullptr, nullptr), {-1});
  for (std::size_t shift : {0, 1}) {
    std::vector<float> left(rows * 20 + 2), right(rows * width + 2);
    std::vector<float> expected(rows * pitch + 2, -37);
    for (std::size_t i = 0; i < rows * pitch; ++i) {
      const auto row = i / pitch, col = i % pitch;
      const float value = float(i + 1);
      if (col < 20) left[shift + row * 20 + col] = value;
      else right[shift + row * width + col - 20] = value;
      expected[shift + i] = value;
    }
    Buffer x(left), y(right), z(std::vector<float>(expected.size(), -37));
    auto ptr = [shift](Buffer &buf) { return static_cast<float *>(buf.storage.get()) + shift; };
    auto args = views(ptr(x), ptr(y), ptr(z));
    plan.call(ctx, args);
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    require(x.matches(left) && y.matches(right) && z.matches(expected), "wide shard Cat");
  }
}

// Eight dense BF16 shards. The long rows cross the 64 KiB transfer
// threshold. Exercise both an aligned pitch and a one-element tail.
void verify_eight(const sdk::Registry &registry, const Context &first, std::size_t tail) {
  constexpr std::size_t rows = 8;
  constexpr auto bf = DataType::kBFloat16;
  const std::size_t widths[]{65544, 32768, 512, 128, 16, 16, 32776, tail};
  std::size_t pitch = 0;
  for (auto w : widths) pitch += w;
  auto views = [&](std::uint16_t *src, std::uint16_t *dst) {
    std::vector<Tensor> inputs;
    for (auto w : widths) {
      inputs.emplace_back(src, Tensor::Shape{rows, w}, bf, first.device);
      if (src) src += rows * w;
    }
    return Cat::Args{inputs, Tensor(dst, {rows, pitch}, bf, first.device)};
  };
  auto plan = registry.prepare<Cat>(first, views(nullptr, nullptr), {-1});
  Stream other;
  Context second(first.device);
  second.stream = other.value;
  for (std::size_t shift : {0, 1, 3}) {
    const auto &ctx = shift == 1 ? second : first;
    // Buffer stores float-sized words. Copy the raw BF16 bits, including
    // all NaN payloads, infinities, subnormals and signed zeros.
    std::vector<float> source(rows * pitch / 2 + 8, -37), guard(source.size(), -37);
    auto expected = guard;
    std::size_t start = 0;
    for (auto w : widths) {
      for (std::size_t i = 0; i < rows * w; ++i) {
        const auto bits = static_cast<std::uint16_t>(i + 71 * start + shift);
        const auto from = shift + rows * start + i;
        const auto to = 3 * shift + (i / w) * pitch + start + i % w;
        std::memcpy(reinterpret_cast<char *>(source.data()) + 2 * from, &bits, 2);
        std::memcpy(reinterpret_cast<char *>(expected.data()) + 2 * to, &bits, 2);
      }
      start += w;
    }
    Buffer x(source), y(guard);
    auto *src = static_cast<std::uint16_t *>(x.storage.get()) + shift;
    auto *dst = static_cast<std::uint16_t *>(y.storage.get()) + 3 * shift;
    bool rejected = false;
    try {
      plan.call(ctx, views(src, src + 1));
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    require(rejected && x.matches(source) && y.matches(guard), "Cat accepted overlapping rebind");
    plan.call(ctx, views(src, dst));
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    require(x.matches(source) && y.matches(expected), "eight BF16 shards or guard mismatch");
  }
}

// The negated half is already dense. The other half still views [B,T,H,256]
// after transposing T and H. The unselected channels carry unrelated bits.
void verify_half_views(const sdk::Registry &registry, const Context &first,
                       std::size_t heads, std::size_t tokens) {
  constexpr auto bf = DataType::kBFloat16;
  constexpr std::size_t width = 128;
  const auto n = heads * tokens * width;
  const Tensor::Shape shape{1, heads, tokens, width};
  const auto views = [&](void *a, void *b, void *out) {
    return Cat::Args{{Tensor(a, shape, bf, first.device),
                      Tensor(b, shape, bf, first.device,
                             {static_cast<Tensor::Stride>(2 * n), 2 * width,
                              static_cast<Tensor::Stride>(2 * heads * width), 1})},
                     Tensor(out, {1, heads, tokens, 2 * width}, bf, first.device)};
  };
  auto plan = registry.prepare<Cat>(first, views(nullptr, nullptr, nullptr), {-1});
  require(plan.workspace_size_in_bytes() == 0, "unexpected half Cat workspace");
  Stream stream;
  Context second(first.device);
  second.stream = stream.value;
  for (std::size_t shift : {0, 1, 8}) {
    const auto &ctx = shift == 1 ? second : first;
    const auto left = 8 + shift, right = 8 + 2 * shift, dst = 8 + 3 * shift;
    std::vector<float> a(n / 2 + 32, -37), b(n + 32, -37), guard(n + 32, -37);
    auto expected = guard;
    auto put = [](std::vector<float> &buf, std::size_t index, std::uint16_t word) {
      std::memcpy(reinterpret_cast<char *>(buf.data()) + 2 * index, &word, 2);
    };
    for (std::size_t h = 0; h < heads; ++h) {
      for (std::size_t t = 0; t < tokens; ++t) {
        const auto row = h * tokens + t;
        const auto src = t * heads + h;
        for (std::size_t k = 0; k < width; ++k) {
          // Include every BF16 encoding, including signaling NaNs and signed zeros.
          const auto x = static_cast<std::uint16_t>(row * width + k + shift + row / 512);
          const auto y = static_cast<std::uint16_t>(~(src * width + k + shift + src / 512));
          put(a, left + row * width + k, x);
          put(b, right + src * 2 * width + k, y);
          put(expected, dst + row * 2 * width + k, x);
          put(expected, dst + row * 2 * width + width + k, y);
        }
      }
    }
    Buffer x(a), y(b), z(guard);
    auto ptr = [](Buffer &buf, std::size_t offset) {
      return static_cast<std::uint16_t *>(buf.storage.get()) + offset;
    };
    auto args = views(ptr(x, left), ptr(y, right), ptr(z, dst));
    bool rejected = false;
    try {
      plan.call(ctx, views(ptr(x, left), ptr(y, right), ptr(y, right + 1)));
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    require(rejected && y.matches(b), "half Cat accepted overlapping output");
    plan.call(ctx, args);
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    require(x.matches(a) && y.matches(b) && z.matches(expected), "half Cat bits or guards");
  }
}
} // namespace

int main(int argc, char **argv) {
  require(argc == 2, "pass the MACA device index");
  Device device(Device::Type::kMetax, std::stoi(argv[1]));
  infini::rt::set_runtime_device_type(device.type());
  check(mcSetDevice(device.index()));
  Stream stream;
  Context ctx(device);
  ctx.stream = stream.value;
  sdk::Registry registry;
  sdk::register_local_providers(registry);
  registry.freeze();
  verify_rebinding(registry, ctx);
  verify_views(registry, ctx);
  verify_shards(registry, ctx);
  verify_eight(registry, ctx, 512);
  verify_eight(registry, ctx, 513);
  verify_half_views(registry, ctx, 8, 407);
  verify_half_views(registry, ctx, 4, 513);
  std::cout << "METAX_CAT_PASS\n";
}
