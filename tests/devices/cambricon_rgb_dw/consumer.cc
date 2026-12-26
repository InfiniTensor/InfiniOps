#include "device.h"
#include <infini/ops/contracts/convolution_backward.h>

#include <algorithm>
#include <iostream>
#include <optional>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Op = contracts::ConvolutionBackward;
const Device device(Device::Type::kCambricon, 0);
constexpr int taps = 3 * 14 * 14;
constexpr float guard = -12345.f;

struct Storage {
  std::vector<float> host;
  Buffer buffer;
  int offset;

  Storage(int n, int pad)
      : host(n + 2 * pad, guard), buffer(host.size() * sizeof(float)), offset(pad) {}

  Tensor view(const Tensor::Shape &shape) const {
    return Tensor(static_cast<float *>(buffer.data) + offset, shape, DataType::kFloat32, device);
  }

  float &operator[](int i) { return host[offset + i]; }
  void upload() { buffer.put(host); }
  void verify(const char *name) const {
    auto got = buffer.get<float>();
    const auto diff = std::mismatch(host.begin(), host.end(), got.begin());
    if (diff.first == host.end()) return;
    std::cerr << name << " at " << diff.first - host.begin() - offset << " pad=" << offset
              << " expected " << *diff.first << " got " << *diff.second << std::endl;
    throw std::runtime_error("RGB values or guards changed");
  }
};

// Give each output channel two nonzero patch gradients. This exercises all
// 588 taps without assuming a vendor-specific reduction tree. Both products
// and their sum are exactly representable even after BF16 round trips.
struct Batch {
  int rows, cols, channels, positions;
  Storage x, w, dy, dw, db;

  Batch(int h, int width, int c, int pad, int seed)
      : rows(h), cols(width), channels(c), positions(h * width),
        x(positions * taps, pad), w(c * taps, pad), dy(c * positions, pad),
        dw(c * taps, pad), db(c, pad) {
    for (int i = 0; i < positions * taps; ++i)
      x[i] = float((i * 37 + i / 101 + seed) % 83 - 41);
    for (int i = 0; i < c * taps; ++i) w[i] = float(i % 71);
    std::fill_n(&dy[0], c * positions, 0.f);
    for (int k = 0; k < c; ++k) {
      dy[k * positions + k % (positions - 1)] = k % 2 ? 2.f : -2.f;
      dy[(k + 1) * positions - 1] = -1.f;
    }
    for (auto *s : {&x, &w, &dy, &dw, &db}) s->upload();
  }

  Op::Args bind(bool bias) const {
    const Tensor::Shape filter{size_t(channels), 3, 14, 14};
    return {dy.view({1, size_t(channels), size_t(rows), size_t(cols)}),
            x.view({1, 3, size_t(rows * 14), size_t(cols * 14)}),
            w.view(filter), {}, dw.view(filter),
            bias ? std::optional<Tensor>(db.view({size_t(channels)})) : std::nullopt};
  }

  void verify(bool bias) {
    for (int k = 0; k < channels; ++k) {
      if (bias) db[k] = 0.f;
      std::fill_n(&dw[k * taps], taps, 0.f);
      for (int p = 0; p < positions; ++p) {
        const float g = dy[k * positions + p];
        if (!g) continue;
        if (bias) db[k] += g;
        for (int t = 0; t < taps; ++t) {
          int row = t / 196 * rows * 14 + p / cols * 14 + t % 196 / 14;
          int col = p % cols * 14 + t % 14;
          dw[k * taps + t] += g * x[row * cols * 14 + col];
        }
      }
    }
    x.verify("x");
    w.verify("weight");
    dy.verify("dy");
    dw.verify("dw");
    db.verify("db");
  }
};

void exercise(int rows, int cols, int channels, bool bias) {
  Queue first, second;
  Context ctx(device);
  ctx.stream = first.value;
  Batch a(rows, cols, channels, 64, 5), b(rows, cols, channels, 1, 11);
  const Op::Attrs attrs{{14, 14}, {0, 0}, {1, 1}, 1, false};
  auto &registry = sdk::global_registry();
  const auto args = a.bind(bias);
  auto plan = registry.prepare<Op>(ctx, args, attrs);
  Buffer scratch(plan.workspace_size_in_bytes());
  // Scratch contents are unspecified. Make unwritten regions reproducible.
  std::vector<unsigned char> poison(scratch.bytes, 0x5a);
  scratch.put(poison);
  std::cout << "provider=" << plan.provider_id() << " scratch=" << scratch.bytes << std::endl;
  ctx.workspace = scratch.data;
  ctx.workspace_size_in_bytes = scratch.bytes;
  auto bad = args;
  bad.grad_weight.emplace(args.weight);
  require(!plan.run_if_supported(ctx, bad, attrs), "dW aliases weight");
  if (bias) {
    auto overlap = args;
    overlap.grad_bias.emplace(a.dw.view({size_t(channels)}));
    require(!plan.run_if_supported(ctx, overlap, attrs), "dW aliases db");
  }
  plan.run(ctx, args);
  check(cnrtQueueSync(first.value));
  a.verify(bias);
  // Change the scratch pattern as well as the queue and tensor addresses.
  std::fill(poison.begin(), poison.end(), 0x3f);
  scratch.put(poison);
  ctx.stream = second.value;
  plan.run(ctx, b.bind(bias));
  check(cnrtQueueSync(second.value));
  b.verify(bias);
  a.verify(bias);
  std::cout << "PASS " << rows << "x" << cols << " channels=" << channels
            << " db=" << bias << " " << plan.provider_id() << std::endl;
}
} // namespace

int main() try {
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  int failures = 0;
  for (bool bias : {false, true}) {
    for (int rows : {32, 31, 3}) {
      try {
        // 31 x 33 leaves one position missing from the last spatial tile.
        exercise(rows, rows == 32 ? 32 : 33, rows == 3 ? 65 : 1024, bias);
      } catch (const std::exception &e) {
        std::cerr << "FAIL rows=" << rows << " db=" << bias << " " << e.what() << std::endl;
        ++failures;
      }
    }
  }
  return failures ? 1 : 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
