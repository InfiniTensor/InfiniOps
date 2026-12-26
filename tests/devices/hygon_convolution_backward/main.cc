#include <infini/ops/contracts/convolution_backward.h>
#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Op = contracts::ConvolutionBackward;
using Values = std::vector<float>;
constexpr auto fp32 = DataType::kFloat32;
constexpr float guard = -12345.f;

struct Sample {
  std::size_t channels, h, w;
  Values x, weight, dy, dx, dw, db;
  Sample(std::size_t channels, std::size_t h, std::size_t w, unsigned seed, bool extreme)
      : channels(channels), h(h), w(w), x(588 * h * w), weight(channels * 588),
        dy(channels * h * w), dx(x.size()), dw(weight.size()), db(channels) {
    // Binary fractions give exact products and exact sums for both reduction orders.
    std::mt19937 rng(seed);
    for (auto *operand : {&x, &weight, &dy})
      for (auto &v : *operand) v = (static_cast<int>(rng() % 17) - 8) * 0.125f;
    // Isolate low mantissa bits which would disappear under a reduced-precision GEMM.
    const float precise = std::nextafter(1.f, 2.f);
    std::fill_n(dy.begin(), h * w, 0.f);
    for (std::size_t o = 0; o < channels; ++o) dy[o * h * w] = 0.f;
    dy[0] = 1.f;
    x.front() = precise;
    weight[1] = -precise;
    if (extreme) {
      x.back() = std::numeric_limits<float>::infinity();
      weight.front() = std::numeric_limits<float>::quiet_NaN();
      dy.back() = -std::numeric_limits<float>::infinity();
      x[1] = std::ldexp(1.f, 80);
      weight.back() = -std::ldexp(1.f, 80);
    }
    // Spatial cross-correlation reference, independent of the device tile mapping.
    for (std::size_t o = 0; o < channels; ++o)
      for (std::size_t y = 0; y < h; ++y)
        for (std::size_t z = 0; z < w; ++z) {
          const float grad = dy[(o * h + y) * w + z];
          db[o] += grad;
          for (std::size_t c = 0; c < 3; ++c)
            for (std::size_t i = 0; i < 14; ++i)
              for (std::size_t j = 0; j < 14; ++j) {
                const auto a = ((c * h + y) * 14 + i) * (w * 14) + z * 14 + j;
                const auto b = ((o * 3 + c) * 14 + i) * 14 + j;
                dx[a] += weight[b] * grad;
                dw[b] += x[a] * grad;
              }
        }
  }
};

struct Binding {
  const Sample &s;
  Buffer x, weight, dy, dx, dw, db;

  explicit Binding(const Sample &s)
      : s(s), x(s.x), weight(s.weight), dy(s.dy), dx(Values(s.dx.size() + 2, guard)),
        dw(Values(s.dw.size() + 2, guard)), db(Values(s.db.size() + 2, guard)) {}

  Op::Args args(Device device, int mask) {
    auto output = [&](Buffer &b, Tensor::Shape shape, int flag) -> std::optional<Tensor> {
      if (!(mask & flag)) return std::nullopt;
      return Tensor(static_cast<float *>(b.data.get()) + 1, shape, fp32, device);
    };
    return {Tensor(dy.data.get(), {1, s.channels, s.h, s.w}, fp32, device),
            Tensor(x.data.get(), {1, 3, s.h * 14, s.w * 14}, fp32, device),
            Tensor(weight.data.get(), {s.channels, 3, 14, 14}, fp32, device),
            output(dx, {1, 3, s.h * 14, s.w * 14}, 1),
            output(dw, {s.channels, 3, 14, 14}, 2), output(db, {s.channels}, 4)};
  }

  void check(int mask) { check(mask, s); }
  void check(int mask, const Sample &ref) {
    auto check_values = [](const Values &actual, const Values &ref, bool written, const char *name) {
      require(actual.front() == guard && actual.back() == guard, "output guard overwritten");
      for (std::size_t i = 0; i < ref.size(); ++i) {
        const float expected = written ? ref[i] : guard;
        const float value = actual[i + 1];
        if (value != expected && !(std::isnan(expected) && std::isnan(value))) {
          std::cerr << name << "[" << i << "]=" << value << " expected=" << expected << '\n';
          throw std::runtime_error("gradient mismatch");
        }
      }
    };
    check_values(dx.read(), ref.dx, mask & 1, "dx");
    check_values(dw.read(), ref.dw, mask & 2, "dw");
    check_values(db.read(), ref.db, mask & 4, "db");
  }
};

void patches(const sdk::Registry &reg, Context ctx, std::size_t channels, std::size_t h,
             std::size_t w, bool extreme) {
  Sample first(channels, h, w, 53, false), second(channels, h, w, 67, extreme);
  for (bool deterministic : {false, true}) {
    const Op::Attrs attrs{{14, 14}, {0, 0}, {1, 1}, 1, deterministic};
    for (int mask = 1; mask <= 7; ++mask) {
      // Other no-bias geometries use the original MIOpen solution search.
      if (!deterministic && channels != 1024 && !(mask & 4)) continue;
      Binding a(first), b(second);
      const auto initial = a.args(ctx.device, mask), rebound = b.args(ctx.device, mask);
      ctx.workspace = nullptr;
      ctx.workspace_size_in_bytes = 0;
      auto plan = reg.prepare<Op>(ctx, initial, attrs);
      require(plan.provider_id() == "hygon.miopen.convolution_backward", "wrong default provider");
      const auto bytes = plan.workspace_size_in_bytes();
      if (deterministic || (mask & 4)) require(!bytes, "unexpected deterministic workspace");
      Buffer scratch(Values(bytes / sizeof(float) + 2, guard));
      ctx.workspace = bytes ? static_cast<float *>(scratch.data.get()) + 1 : nullptr;
      ctx.workspace_size_in_bytes = bytes;
      if (bytes) {
        auto reject_workspace = [&](void *address, std::size_t size) {
          auto invalid = ctx;
          invalid.workspace = address;
          invalid.workspace_size_in_bytes = size;
          try { plan.run(invalid, initial); }
          catch (const std::invalid_argument &) { return; }
          throw std::runtime_error("accepted invalid workspace");
        };
        reject_workspace(ctx.workspace, bytes - 1);
        reject_workspace(a.x.data.get(), bytes);
      }
      Stream other;
      auto wrong = ctx;
      wrong.stream = other.handle;
      bool rejected = false;
      try { plan.validate_execution(wrong, initial); }
      catch (const std::invalid_argument &) { rejected = true; }
      require(rejected && !plan.run_if_supported(wrong, initial, attrs),
              "cross-stream submission passed preflight");
      a.check(0);

      const auto stream = static_cast<cudaStream_t>(ctx.stream);
      plan.validate_execution(ctx, initial);
      plan.run(ctx, initial);
      plan.run(ctx, rebound);
      checked(cudaStreamSynchronize(stream));
      a.check(mask);
      b.check(mask);

      // Change only the read addresses. Rebind dY at a single-float offset.
      Values shifted(second.dy.size() + 2, guard);
      std::copy(second.dy.begin(), second.dy.end(), shifted.begin() + 1);
      Buffer moved(shifted);
      const Tensor dy(static_cast<float *>(moved.data.get()) + 1, {1, channels, h, w},
                      fp32, ctx.device);
      Op::Args alternate{dy, rebound.input, rebound.weight, initial.grad_input,
                         initial.grad_weight, initial.grad_bias};
      auto leased = ctx;
      leased.workspace = nullptr;
      leased.workspace_size_in_bytes = 0;
      int requests = 0;
      leased.acquire_workspace = [&](std::size_t size) {
        require(size == bytes && bytes, "unexpected lease");
        ++requests;
        // The caller keeps scratch alive through stream completion.
        return WorkspaceLease{std::shared_ptr<void>(ctx.workspace, [](void *) {}), bytes};
      };
      plan.call(leased, alternate);
      checked(cudaStreamSynchronize(stream));
      require(requests == int(bytes != 0), "wrong workspace lease count");
      a.check(mask, second);
      if (h == 32 && w == 32 && (mask & 2) && (deterministic || (mask & 4))) {
        // Shift the RGB input by one float and check both ends of every row.
        Values pixels(second.x.size() + 2, guard);
        std::copy(second.x.begin(), second.x.end(), pixels.begin() + 1);
        Buffer moved_x(pixels);
        const Tensor x(static_cast<float *>(moved_x.data.get()) + 1, {1, 3, h * 14, w * 14},
                       fp32, ctx.device);
        a.dw.reset(Values(a.dw.count, guard));
        plan.run(ctx, {dy, x, rebound.weight, initial.grad_input,
                       initial.grad_weight, initial.grad_bias});
        checked(cudaStreamSynchronize(stream));
        a.check(mask, second);
        require(std::memcmp(moved_x.read().data(), pixels.data(), moved_x.bytes()) == 0,
                "shifted RGB input changed");
      }
      const auto saved = scratch.read();
      require(saved.front() == guard && saved.back() == guard, "workspace guard overwritten");
      if (deterministic) {
        for (Buffer *dst : {&a.dx, &a.dw, &a.db}) dst->reset(Values(dst->count, guard));
        plan.run(ctx, initial);
        checked(cudaStreamSynchronize(stream));
        a.check(mask);
      }
      if (mask != 7) continue;
      const auto device = ctx.device;
      auto reject = [&](const Op::Args &args) {
        try {
          plan.run(ctx, args);
        } catch (const std::invalid_argument &) { return; }
        throw std::runtime_error("invalid rebinding accepted");
      };
      reject({initial.grad_out, initial.input, initial.weight, initial.input,
              initial.grad_weight, initial.grad_bias});
      reject({initial.grad_out, initial.input, initial.weight, initial.grad_input,
              initial.grad_weight, Tensor(static_cast<float *>(a.dw.data.get()) + 2,
                                          {channels}, fp32, device)});
      const Tensor transposed(a.dy.data.get(), {1, channels, h, w}, fp32, device,
                              {std::ptrdiff_t(channels * h * w), std::ptrdiff_t(h * w), 1,
                               std::ptrdiff_t(h)});
      require(!reg.can_prepare<Op>(ctx, {transposed, initial.input, initial.weight,
              initial.grad_input, initial.grad_weight, initial.grad_bias}, attrs), "accepted strided dY");
      require(!reg.can_prepare<Op>(ctx, a.args(device, 0), attrs), "accepted empty output mask");
      const Tensor bf16(a.x.data.get(), {1, 3, h * 14, w * 14}, DataType::kBFloat16, device);
      require(!reg.can_prepare<Op>(ctx, {initial.grad_out, bf16, initial.weight,
              initial.grad_input, initial.grad_weight, initial.grad_bias}, attrs), "accepted BF16");
    }
  }
  std::cout << "PASS channels=" << channels << " patches=" << h << "x" << w << '\n';
}

// A sequential FP32 FMA loop loses the small increments between +1 and -1.
// The 256-lane reference cancels the large terms in lane 0 before the tree.
void cancellation(const sdk::Registry &reg, Context ctx, std::size_t channels, std::size_t side) {
  const auto positions = side * side;
  Values grad(channels * positions);
  constexpr float small = 0x1p-24f;
  const auto end = (positions - 1) / 256 * 256;
  const float expected = static_cast<float>(end - end / 256) * small;
  for (std::size_t o = 0; o < channels; ++o) {
    auto *row = grad.data() + o * positions;
    row[0] = 1.f;
    row[end] = -1.f;
    for (std::size_t j = 1; j < end; ++j)
      if (j % 256) row[j] = small;
  }
  Buffer dy(grad), x(Values(positions * 588, 1.f)), w(Values(channels * 588, 1.f));
  Buffer dw(Values(w.count, guard)), db(Values(channels, guard));
  auto t = [&](Buffer &b, Tensor::Shape shape) {
    return Tensor(b.data.get(), shape, fp32, ctx.device);
  };
  for (bool deterministic : {true, false}) {
    // Non-deterministic calls without bias use the unmodified MIOpen solver.
    const Op::Args args{t(dy, {1, channels, side, side}), t(x, {1, 3, side * 14, side * 14}),
                        t(w, {channels, 3, 14, 14}), std::nullopt, t(dw, {channels, 3, 14, 14}),
                        deterministic ? std::nullopt : std::optional<Tensor>(t(db, {channels}))};
    auto plan = reg.prepare<Op>(ctx, args, {{14, 14}, {0, 0}, {1, 1}, 1, deterministic});
    require(!plan.workspace_size_in_bytes(), "ordered dW must not allocate scratch");
    for (int repeat = 0; repeat < 2; ++repeat) {
      dw.reset(Values(w.count, guard));
      db.reset(Values(channels, guard));
      plan.call(ctx, args);
      checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
      require(dw.read() == Values(w.count, expected), "dW cancellation");
      require(db.read() == Values(channels, deterministic ? guard : expected), "db cancellation");
    }
  }
  std::cout << "PASS exact cancellation channels=" << channels << " side=" << side
            << " end=" << end << " expected=" << expected << '\n';
}

// A single nonzero dY per channel makes every tap observable, including
// cross-image indexing and taps outside the image. The first output channel
// instead checks cancellation in the original 256-way tree.
void spatial(const sdk::Registry &reg, Context ctx) {
  constexpr std::size_t n = 32, ci = 256, co = 512, side = 4, plane = side * side;
  Values pixels(n * ci * plane), grad(n * co * plane), weights(co * ci * 9);
  for (std::size_t i = 0; i < pixels.size(); ++i)
    pixels[i] = (int(i % 127) - 63) * 0.125f;
  for (std::size_t b = 0; b < n; ++b) {
    std::fill_n(pixels.begin() + b * ci * plane, plane, 1.f);
    std::fill_n(grad.begin() + b * co * plane, plane, 0x1p-24f);
  }
  grad[0] = 1.f;
  grad[16 * co * plane] = -1.f;
  for (std::size_t o = 1; o < co; ++o)
    grad[(o / plane * co + o) * plane + o % plane] = float(o);

  Buffer x(pixels), dy(grad), w(weights), dw(Values(weights.size() + 2, guard));
  Buffer db(Values(co, guard));
  const auto d = ctx.device;
  const Op::Args args{Tensor(dy.data.get(), {n, co, side, side}, fp32, d),
                      Tensor(x.data.get(), {n, ci, side, side}, fp32, d),
                      Tensor(w.data.get(), {co, ci, 3, 3}, fp32, d), std::nullopt,
                      Tensor(static_cast<float *>(dw.data.get()) + 1, {co, ci, 3, 3}, fp32, d),
                      Tensor(db.data.get(), {co}, fp32, d)};
  auto plan = reg.prepare<Op>(ctx, args, {{1, 1}, {1, 1}, {1, 1}, 1, false});
  require(plan.workspace_size_in_bytes() == 0, "unexpected spatial workspace");
  plan.run(ctx, args);
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
  const auto result = dw.read(), bias = db.read();
  require(result.front() == guard && result.back() == guard, "spatial guard");
  require(result[5] == 510 * 0x1p-24f && bias[0] == result[5], "spatial reduction order");
  for (std::size_t o = 1; o < co; ++o) {
    require(bias[o] == float(o), "spatial bias");
    for (std::size_t i = 0; i < ci; ++i)
      for (int k = 0; k < 9; ++k) {
        const int y = int(o % plane / side) + k / 3 - 1;
        const int z = int(o % side) + k % 3 - 1;
        const float want = unsigned(y) < side && unsigned(z) < side
            ? pixels[(o / plane * ci + i) * plane + y * side + z] * float(o) : 0.f;
        require(result[1 + (o * ci + i) * 9 + k] == want, "spatial weight");
      }
  }
  std::cout << "PASS spatial 3x3 ordered gradients\n";
}

void overlap(const sdk::Registry &reg, Context ctx) {
  Buffer x({1, 4, -1, 0, 2, 3}), w({2, -1, -1, 4}), dy({2, -3, -1, 2});
  Buffer dx(Values(6)), dw(Values(4)), db(Values(2));
  auto t = [&](Buffer &b, std::size_t width) {
    return Tensor(b.data.get(), {1, 2, 1, width}, fp32, ctx.device);
  };
  const Op::Args args{t(dy, 2), t(x, 3), Tensor(w.data.get(), {2, 1, 1, 2}, fp32, ctx.device),
                      t(dx, 3), Tensor(dw.data.get(), {2, 1, 1, 2}, fp32, ctx.device),
                      Tensor(db.data.get(), {2}, fp32, ctx.device)};
  auto plan = reg.prepare<Op>(ctx, args, {{1, 1}, {0, 0}, {1, 1}, 2, true});
  plan.run(ctx, args);
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
  require(dx.read() == Values{4, -8, 3, 1, -6, 8} && dw.read() == Values{-10, 11, 4, 4} &&
          db.read() == Values{-1, 1}, "overlapping depthwise fallback mismatch");
}
} // namespace

int main(int argc, char **argv) try {
  require(argc == 2, "usage: hygon_convolution_backward ORDINAL");
  const auto ordinal = std::stoi(argv[1]);
  checked(cudaSetDevice(ordinal));
  Stream stream;
  Context ctx(Device(Device::Type::kHygon, ordinal));
  ctx.stream = stream.handle;
  const auto &reg = sdk::global_registry();
  patches(reg, ctx, 1024, 32, 32, true);
  patches(reg, ctx, 1024, 24, 24, true);
  patches(reg, ctx, 513, 17, 19, true);
  cancellation(reg, ctx, 1024, 32);
  cancellation(reg, ctx, 1024, 24);
  cancellation(reg, ctx, 1152, 64);
  spatial(reg, ctx);
  overlap(reg, ctx);
  std::cout << "HYGON_CONVOLUTION_BACKWARD_PASS\n";
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
