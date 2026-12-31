#include "device.h"
#include <infini/ops/contracts/convolution_backward.h>

#include <cnnl.h>
#include <algorithm>
#include <cstring>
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

// This is a standalone consumer. The provider's private build macro is not exported.
bool expect_missing_kernel() {
#ifdef EXPECT_CNNL_ONLY
  cnrtDeviceProp_t prop{};
  check(cnrtGetDeviceProperties(&prop, 0));
  int major, minor, patch;
  cnnlGetLibVersion(&major, &minor, &patch);
  return major == 2 && minor == 2 && patch == 14 && !std::strcmp(prop.name, "MLU590-M9D");
#else
  return false;
#endif
}

// Cross a tile boundary when the grid is long enough. Losing the unit at
// 2^24 before cancellation differs from regrouping the two large terms.
void deterministic_rgb(int rows, int cols, bool bias) {
  Queue first, second;
  Context ctx(device);
  ctx.stream = first.value;
  Batch batch(rows, cols, 1024, 1, 5);
  std::fill_n(&batch.x[0], batch.positions * taps, 1.f);
  std::fill_n(&batch.dy[0], batch.channels * batch.positions, 0.f);
  for (int k = 0; k < batch.channels; ++k) {
    auto *g = &batch.dy[k * batch.positions];
    const int start = batch.positions > 33 ? 30 : 0;
    g[start] = 0x1p24f;
    g[start + 1] = 1.f;
    g[start + 2] = -0x1p24f;
    g[batch.positions - 1] = float(k % 5 - 2);
  }
  batch.x.upload();
  batch.dy.upload();
  const Op::Attrs attrs{{14, 14}, {0, 0}, {1, 1}, 1, true};
  const auto args = batch.bind(bias);
  auto &registry = sdk::global_registry();
  cnrtDeviceProp_t prop{};
  check(cnrtGetDeviceProperties(&prop, 0));
  int major, minor, patch;
  cnnlGetLibVersion(&major, &minor, &patch);
  if (expect_missing_kernel() || major != 2 || minor != 2 || patch != 14 ||
      std::strcmp(prop.name, "MLU590-M9D")) {
    require(!registry.can_prepare<Op>(ctx, args, attrs), "uncertified deterministic route");
    return;
  }
  auto plan = registry.prepare<Op>(ctx, args, attrs);
  Buffer scratch(plan.workspace_size_in_bytes());
  ctx.workspace = scratch.data;
  ctx.workspace_size_in_bytes = scratch.bytes;
  std::vector<unsigned char> poison(scratch.bytes);
  auto bad = args;
  bad.grad_weight.emplace(args.weight);
  require(!plan.run_if_supported(ctx, bad, attrs), "deterministic dW aliases weight");
  Context no_stream = ctx;
  no_stream.stream = nullptr;
  require(!plan.run_if_supported(no_stream, args, attrs), "missing stream");
  std::vector<float> prior_dw, prior_db;
  for (auto queue : {first.value, second.value}) {
    ctx.stream = queue;
    std::fill(poison.begin(), poison.end(), queue == first.value ? 0 : 0x5a);
    scratch.put(poison);
    std::fill(batch.dw.host.begin(), batch.dw.host.end(), guard);
    std::fill(batch.db.host.begin(), batch.db.host.end(), guard);
    batch.dw.upload();
    batch.db.upload();
    plan.run(ctx, args);
    check(cnrtQueueSync(queue));
    batch.verify(bias);
    const auto dw = batch.dw.buffer.get<float>();
    const auto db = batch.db.buffer.get<float>();
    if (queue == first.value) {
      prior_dw = dw;
      prior_db = db;
    } else {
      require(!std::memcmp(prior_dw.data(), dw.data(), batch.dw.buffer.bytes), "dW repeat");
      require(!std::memcmp(prior_db.data(), db.data(), batch.db.buffer.bytes), "db repeat");
    }
  }
  std::cout << "PASS ordered deterministic " << rows << "x" << cols << " db=" << bias << std::endl;
}

// A valid convolution can consume only part of the last input row or
// column. Include a batch-dependent term so a channel/batch swap is visible.
void verify_geometry(int batch, int height, int width, int stride, int padding) {
  constexpr int channels = 1024, kernel = 14;
  const int rows = (height + 2 * padding - kernel) / stride + 1;
  const int cols = (width + 2 * padding - kernel) / stride + 1;
  const int positions = rows * cols;
  Storage x(batch * 3 * height * width, 1), dy(batch * channels * positions, 1),
          weight(channels * taps, 1), dw(channels * taps, 1), db(channels, 1);
  for (int i = 0; i < batch * 3 * height * width; ++i)
    x[i] = float((37 * i + i / 101) % 83 - 41);
  std::fill_n(&dy[0], batch * channels * positions, 0.f);
  std::fill_n(&dw[0], channels * taps, 0.f);
  std::fill_n(&db[0], channels, 0.f);
  for (int n = 0; n < batch; ++n) {
    for (int o = 0; o < channels; ++o) {
      const int p = (17 * o + n) % positions;
      const float g = n == 0 ? -2.f : 1.f;
      dy[(n * channels + o) * positions + p] = g;
      db[o] += g;
      for (int t = 0; t < taps; ++t) {
        const int y = p / cols * stride + t / kernel % kernel - padding;
        const int z = p % cols * stride + t % kernel - padding;
        if (y < 0 || y >= height || z < 0 || z >= width) continue;
        const int plane = 3 * n + t / (kernel * kernel);
        dw[o * taps + t] += g * x[(plane * height + y) * width + z];
      }
    }
  }
  for (auto *s : {&x, &dy, &weight}) s->upload();
  const Tensor::Shape filter{channels, 3, kernel, kernel};
  const Op::Args args{dy.view({size_t(batch), channels, size_t(rows), size_t(cols)}),
                      x.view({size_t(batch), 3, size_t(height), size_t(width)}),
                      weight.view(filter), {}, dw.view(filter), db.view({channels})};
  const Op::Attrs attrs{{stride, stride}, {padding, padding}, {1, 1}, 1, false};
  Queue q;
  Context ctx(device);
  ctx.stream = q.value;
  auto plan = sdk::global_registry().prepare<Op>(ctx, args, attrs);
  Buffer scratch(plan.workspace_size_in_bytes());
  ctx.workspace = scratch.data;
  ctx.workspace_size_in_bytes = scratch.bytes;
  for (unsigned char fill : {0, 0x5a, 0xff}) {
    std::vector<unsigned char> poison(scratch.bytes, fill);
    scratch.put(poison);
    for (auto *s : {&dw, &db}) {
      std::vector<float> empty(s->host.size(), guard);
      s->buffer.put(empty);
    }
    plan.run(ctx, args);
    check(cnrtQueueSync(q.value));
    for (auto *s : {&x, &dy, &weight, &dw, &db}) s->verify("patch gradient");
  }
  std::cout << "PASS batch=" << batch << " image=" << height << "x" << width
            << " stride=" << stride << " padding=" << padding << std::endl;
}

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
  // Use a real allocation large enough even on a regressed build.
  Buffer shared(std::max(scratch.bytes, a.dw.buffer.bytes) + 256);
  auto reject = [&](void *ptr, std::size_t bytes, const Op::Args &live) {
    Context invalid = ctx;
    invalid.workspace = ptr;
    invalid.workspace_size_in_bytes = bytes;
    try {
      plan.run(invalid, live);
    } catch (const std::invalid_argument &) {
      return;
    }
    throw std::runtime_error("invalid workspace accepted");
  };
  reject(shared.data, scratch.bytes - 1, args);
  reject(static_cast<char *>(shared.data) + 1, scratch.bytes, args);
  auto rebound = args;
  rebound.grad_weight.emplace(shared.data, args.weight.shape(), DataType::kFloat32, device);
  reject(shared.data, scratch.bytes, rebound);
  reject(static_cast<char *>(shared.data) + 256, scratch.bytes, rebound);
  if (bias) {
    auto overlap = args;
    overlap.grad_bias.emplace(a.dw.view({size_t(channels)}));
    require(!plan.run_if_supported(ctx, overlap, attrs), "dW aliases db");
  }
  plan.run(ctx, args);
  check(cnrtQueueSync(first.value));
  a.verify(bias);
  // Change only workspace contents. Do not also rebind the inputs or stream.
  std::fill(poison.begin(), poison.end(), 0x3f);
  scratch.put(poison);
  std::fill(a.dw.host.begin(), a.dw.host.end(), guard);
  a.dw.upload();
  if (bias) {
    std::fill(a.db.host.begin(), a.db.host.end(), guard);
    a.db.upload();
  }
  plan.run(ctx, args);
  check(cnrtQueueSync(first.value));
  a.verify(bias);
  // Also rebind the queue and tensor addresses.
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
  verify_geometry(1, 336, 337, 14, 0);
  verify_geometry(2, 336, 336, 14, 0);
  verify_geometry(2, 337, 339, 14, 0);
  verify_geometry(1, 313, 313, 13, 0);
  verify_geometry(2, 334, 334, 14, 1);
  verify_geometry(1, 173, 173, 7, 1);
  verify_geometry(2, 359, 359, 15, 0);
  for (bool bias : {false, true}) {
    for (int rows : {32, 31, 3}) {
      try {
        // 31 x 33 leaves one position missing from the last spatial tile.
        exercise(rows, rows == 32 ? 32 : 33, rows == 3 ? 65 : 1024, bias);
        if (rows != 3) deterministic_rgb(rows, rows == 32 ? 32 : 33, bias);
      } catch (const std::exception &e) {
        std::cerr << "FAIL rows=" << rows << " db=" << bias << " " << e.what() << std::endl;
        ++failures;
      }
    }
  }
  for (bool bias : {false, true}) {
    // Default dW must also work without the optional ordered kernel.
    exercise(24, 24, 1024, bias);
    exercise(1, 32, 1024, bias);
    exercise(1, 31, 1024, bias);
    exercise(25, 41, 1024, bias);
    exercise(17, 23, 1024, bias);
    exercise(16, 16, 1024, bias);
    deterministic_rgb(1, 32, bias);
    deterministic_rgb(1, 33, bias);
    deterministic_rgb(16, 16, bias);
    deterministic_rgb(24, 24, bias);
    deterministic_rgb(31, 32, bias);
    deterministic_rgb(33, 31, bias);
  }
  Queue q;
  Context ctx(device);
  ctx.stream = q.value;
  const Op::Attrs attrs{{14, 14}, {0, 0}, {1, 1}, 1, true};
  for (int positions : {31, 1025}) {
    Batch b(1, positions, 1024, 1, 11);
    require(!sdk::global_registry().can_prepare<Op>(ctx, b.bind(true), attrs),
            "deterministic positions outside NRAM bounds");
  }
  auto &registry = sdk::global_registry();
  Batch small(3, 33, 65, 1, 7);
  require(!registry.can_prepare<Op>(ctx, small.bind(true), attrs), "deterministic DIRECT");
  Batch rgb(24, 24, 1024, 1, 7);
  auto a = rgb.bind(true);
  Storage extra(3 * 337 * 336, 1);
  // Valid output geometry, but a trailing pixel changes the input row pitch.
  Op::Args fringe{a.grad_out, extra.view({1, 3, 336, 337}), a.weight,
                  {}, a.grad_weight, a.grad_bias};
  require(!registry.can_prepare<Op>(ctx, fringe, attrs), "incomplete RGB patch");
  Tensor strided(extra.buffer.data, {1, 3, 336, 336}, DataType::kFloat32, device,
                 Tensor::Strides{3 * 336 * 337, 336 * 337, 337, 1});
  Op::Args padded{a.grad_out, strided, a.weight, {}, a.grad_weight, a.grad_bias};
  require(!registry.can_prepare<Op>(ctx, padded, attrs), "noncontiguous RGB");
  a.grad_input.emplace(extra.view({1, 3, 336, 336}));
  require(!registry.can_prepare<Op>(ctx, a, attrs), "uncertified dX");
  a.grad_input.reset();
  a.grad_weight.reset();
  require(!registry.can_prepare<Op>(ctx, a, attrs), "uncertified db only");
  return failures ? 1 : 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
