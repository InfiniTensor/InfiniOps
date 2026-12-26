#include "device.h"
#include <infini/ops/contracts/softmax.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Op = contracts::Softmax;
const Policy rows{"cambricon_bang.cambricon.reduction.softmax.long_rows"};
const Device device(Device::Type::kCambricon, 0);

std::vector<float> pattern(int width, int count, int shift) {
  std::vector<float> x(count * width);
  const float large = std::numeric_limits<float>::max();
  for (int i = 0; i < count; ++i) {
    for (int j = 0; j < width; ++j) {
      float v = ((j * 37 + shift + i * 17) % 137 - 68) * 0.125f;
      switch (i % 12) {
      case 1: v = -INFINITY; break;
      case 2: if (j == width - 1) v = INFINITY; break;
      case 3: if (j == width / 2) v = NAN; break;
      case 4: v = j == width - 1 ? large : -large; break;
      case 5: if (j % 3 == 1) v = -INFINITY; break;
      case 6: v = -large; break;
      case 7: v = j == 0 ? NAN : -INFINITY; break;
      case 8: v = j == width - 1 ? NAN : large; break;
      case 9: v = j == 0 ? 0.f : -105.f; break;
      case 10: v = j == width - 1 ? 0.f : -INFINITY; break;
      case 11: v = j == 0 ? 0.f : j == 1 ? -1.f : -INFINITY; break;
      }
      x[i * width + j] = v;
    }
  }
  return x;
}

void verify(const std::vector<float> &input, const float *out, int width) {
  std::vector<double> exp_row(width);
  for (size_t i = 0; i < input.size(); i += width) {
    double peak = -INFINITY;
    bool nan = false;
    for (int j = 0; j < width; ++j) {
      const double v = input[i + j];
      nan |= std::isnan(v);
      peak = std::max(v, peak);
    }
    double sum = 0;
    for (int j = 0; j < width; ++j) {
      exp_row[j] = std::exp(double(input[i + j]) - peak);
      sum += exp_row[j];
    }
    for (int j = 0; j < width; ++j) {
      const float y = out[i + j];
      const float ref = !std::isfinite(peak) || nan ? NAN : float(exp_row[j] / sum);
      const bool ok = std::isnan(ref) ? std::isnan(y) :
          std::isfinite(y) && y >= 0 && std::abs(y - ref) <= 2.e-6f * ref;
      if (!ok) {
        std::cerr << "width=" << width << " row=" << i / width << " col=" << j
                  << " got=" << y << " expected=" << ref << '\n';
        throw std::runtime_error("FP64 reference mismatch");
      }
    }
  }
}

void exercise(const sdk::Registry &reg, int width, int count) {
  auto a = pattern(width, count, 0), b = pattern(width, count, 53);
  // Rebind to a one-element offset on a second stream.
  std::vector<float> shifted(b.size() + 2, -31.f);
  std::copy(b.begin(), b.end(), shifted.begin() + 1);
  Buffer x(a.size() * sizeof(float)), u(shifted.size() * sizeof(float));
  // Offset both outputs and guard the storage on either side of the last tile.
  std::vector<float> guard(a.size() + 2, -17.f);
  Buffer y(guard.size() * sizeof(float)), v(y.bytes);
  x.put(a);
  u.put(shifted);
  y.put(guard);
  v.put(guard);
  const Tensor::Shape shape{1, 1, size_t(count), size_t(width)};
  auto view = [&](Buffer &p, int offset = 0) {
    return Tensor(static_cast<float *>(p.data) + offset, shape, DataType::kFloat32, device);
  };
  const Op::Args first{view(x), view(y, 1)}, second{view(u, 1), view(v, 1)};
  Queue q1, q2;
  Context ctx(device);
  ctx.stream = q1.value;
  const int dim = count % 2 ? -1 : 3;
  auto plan = reg.prepare<Op>(ctx, first, {dim}, rows);
  require(plan.workspace_size_in_bytes() == 0, "unexpected workspace");
  cnrtNotifier_t done;
  check(cnrtNotifierCreate(&done));
  plan.run(ctx, first);
  check(cnrtPlaceNotifier(done, q1.value));
  check(cnrtQueueWaitNotifier(done, q2.value, 0));
  ctx.stream = q2.value;
  plan.run(ctx, second);
  check(cnrtQueueSync(q2.value));
  check(cnrtNotifierDestroy(done));
  auto check_output = [&](const std::vector<float> &source, Buffer &output) {
    const auto result = output.get<float>();
    require(result.front() == -17.f && result.back() == -17.f, "out of bounds write");
    verify(source, result.data() + 1, width);
  };
  check_output(a, y);
  check_output(b, v);
  auto original = x.get<float>(), rebound = u.get<float>();
  require(!std::memcmp(original.data(), a.data(), x.bytes) &&
          !std::memcmp(rebound.data(), shifted.data(), u.bytes), "input mutated");
  require(!plan.run_if_supported(ctx, {view(x), view(x)}, {dim}), "rebound alias accepted");
  require(!plan.run_if_supported(ctx, {view(u, 1), view(u)}, {dim}), "partial alias accepted");
}

void qualification(const sdk::Registry &reg) {
  Queue q;
  Context ctx(device);
  ctx.stream = q.value;
  Buffer x(128), y(128);
  const auto fp = DataType::kFloat32;
  Tensor a(x.data, {2, 3}, fp, device), b(y.data, {2, 3}, fp, device);
  Tensor padded(y.data, {2, 3}, fp, device, {4, 1});
  Tensor overlap(static_cast<float *>(x.data) + 1, {2, 3}, fp, device);
  Tensor bf(y.data, {2, 3}, DataType::kBFloat16, device);
  auto rejects = [&](Tensor src, Tensor dst, int dim = -1) {
    require(!reg.can_prepare<Op>(ctx, {src, dst}, {dim}, rows), "unexpected qualification");
  };
  rejects(a, b, 0);
  rejects(a, b, 2);
  Tensor negative(y.data, {2, 3}, fp, device, {3, -1});
  rejects(negative, a);
  rejects(a, padded);
  rejects(padded, a);
  rejects(a, overlap);
  rejects(a, bf);
  Tensor packed(nullptr, {1, 16, 4096, 4096}, DataType::kBFloat16, device);
  rejects(packed, packed);
  Tensor dense(nullptr, {1, 16, 4096, 4096}, fp, device);
  require(bool(reg.can_prepare<Op>(ctx, {dense, dense}, {-1}, rows)), "last axis rejected");
  Tensor oversized(nullptr, {1, 64, 4096, 4096}, fp, device);
  rejects(oversized, oversized);
  Tensor empty(nullptr, {3, 0}, fp, device);
  rejects(empty, empty, -3);
  reg.prepare<Op>(ctx, {empty, empty}, {}, rows).run(ctx, {empty, empty});
  Tensor wide(nullptr, {3, 8193}, fp, device);
  rejects(wide, wide);
  ctx.stream = nullptr;
  rejects(a, b);
}

void regression(const sdk::Registry &reg) {
  qualification(reg);
  // Full attention matrices and partial tiles on either side of the
  // 1024-row threshold. Include the last task's next DMA slot.
  for (int w : {1024, 2048}) {
    for (int n : {1023, 1024, 1025, 1033, 1535, 1537, 2048})
      exercise(reg, w, n);
    std::cout << "PASS FP32 masked rows width=" << w << std::endl;
  }
  // Every possible tail, initial partial loads, task boundary and slot reuse.
  for (int n : {1, 9, 10, 11, 12, 319, 320, 321, 576, 641, 642, 643, 644, 645,
                646, 647, 648, 649, 650})
    exercise(reg, 4096, n);
  std::cout << "PASS FP32 tiled rows, tails, guards and rebind" << std::endl;
  for (int w : {1, 2, 63, 64, 65, 4095, 4097, 8191, 8192}) {
    exercise(reg, w, 12);
    std::cout << "PASS FP32 fallback width=" << w << std::endl;
  }
}
} // namespace

int main() try {
  use_isolated_card();
  regression(sdk::global_registry());
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
