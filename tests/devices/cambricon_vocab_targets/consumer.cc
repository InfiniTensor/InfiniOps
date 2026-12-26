#include "device.h"
#include <infini/ops/contracts/vocab_cross_entropy.h>
#include <infini/ops/contracts/vocab_cross_entropy_backward.h>

#include <cmath>
#include <iostream>
#include <limits>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Forward = contracts::VocabCrossEntropy;
using Backward = contracts::VocabCrossEntropyBackward;
constexpr auto fp = DataType::kFloat32;
constexpr std::size_t rows = 6;
constexpr float guard = -713.f;

// Equal logits make the exact normalization independent of tile boundaries.
// The SDK has no ignore_index. Even a zero upstream derivative must not
// silently turn an invalid target into a valid class.
struct Batch {
  Buffer logits, targets, loss, peak, inverse, dy, dx;
  std::vector<float> input, upstream;
  std::vector<std::int64_t> ids;
  Forward::Args f;
  Backward::Args b;

  Batch(Device device, std::size_t width, bool all_invalid)
      : logits((rows * width + 2) * 4), targets((rows + 2) * 8),
        loss((rows + 2) * 4), peak(loss.bytes), inverse(loss.bytes),
        dy(loss.bytes), dx(logits.bytes), input(rows * width + 2, guard),
        upstream(rows + 2, guard),
        ids{-7, 0, std::int64_t(width - 1), -100, std::int64_t(width),
            (std::int64_t{1} << 32) + 1, std::numeric_limits<std::int64_t>::min(), -7},
        f{view(logits, device, {rows, width}),
          Tensor(static_cast<std::int64_t *>(targets.data) + 1, {rows}, DataType::kInt64, device),
          view(loss, device), view(peak, device), view(inverse, device)},
        b{f.logits, f.targets, f.row_max, f.inverse_sum, view(dy, device),
          view(dx, device, {rows, width})} {
    for (std::size_t i = 0; i < rows; ++i) {
      if (all_invalid) ids[i + 1] = -100;
      upstream[i + 1] = i < 2 && !all_invalid ? -2.f : 0.f;
      for (std::size_t j = 0; j < width; ++j)
        input[1 + i * width + j] = float(i) + (all_invalid ? 8.f : -4.f);
    }
    logits.put(input);
    targets.put(ids);
    dy.put(upstream);
    std::vector<float> stats(rows + 2, guard), gradient(input.size(), guard);
    for (auto *out : {&loss, &peak, &inverse}) out->put(stats);
    dx.put(gradient);
  }

  static Tensor view(Buffer &buf, Device device, Tensor::Shape shape = {rows}) {
    return {static_cast<float *>(buf.data) + 1, shape, fp, device};
  }

  void verify(std::size_t width) const {
    require(logits.get<float>() == input && targets.get<std::int64_t>() == ids &&
            dy.get<float>() == upstream, "input overwritten");
    const auto l = loss.get<float>(), m = peak.get<float>(), inv = inverse.get<float>();
    const auto grad = dx.get<float>();
    for (auto *out : {&l, &m, &inv, &grad})
      require(out->front() == guard && out->back() == guard, "output overrun");
    for (std::size_t i = 1; i <= rows; ++i) {
      const bool valid = ids[i] >= 0 && std::size_t(ids[i]) < width;
      const auto start = 1 + (i - 1) * width;
      require(m[i] == input[start] && inv[i] == 1.f / width, "saved statistics");
      require(valid ? std::abs(l[i] - std::log(float(width))) < 2.e-6f : std::isnan(l[i]),
              "target loss");
      for (std::size_t j = 0; j < width; ++j) {
        const auto value = grad[start + j];
        require(valid ? value == (inv[i] - float(std::int64_t(j) == ids[i])) * upstream[i]
                      : std::isnan(value), "target gradient");
      }
    }
  }
};

void test(std::size_t width) {
  Device device(Device::Type::kCambricon, 0);
  Queue first, second;
  Context ctx(device);
  ctx.stream = first.value;
  Batch mixed(device, width, false), invalid(device, width, true);
  const auto &registry = sdk::global_registry();
  auto forward = registry.prepare<Forward>(ctx, mixed.f, {});
  auto backward = registry.prepare<Backward>(ctx, mixed.b, {});
  const auto &f = mixed.f;
  Forward::Args bad{f.logits, f.targets, f.loss, f.row_max, f.loss};
  require(!Forward::validate(ctx, bad, {}, true), "overlapping statistics");
  Backward::Args bad_grad{f.logits, f.targets, f.row_max, f.inverse_sum, mixed.b.grad_loss, f.logits};
  require(!Backward::validate(ctx, bad_grad, {}, true), "gradient aliases logits");
  for (auto *batch : {&mixed, &invalid}) {
    auto queue = batch == &mixed ? first.value : second.value;
    ctx.stream = queue;
    forward.run(ctx, batch->f);
    backward.run(ctx, batch->b);
    check(cnrtQueueSync(queue));
    batch->verify(width);
  }
  mixed.verify(width);
  std::cout << "checked width=" << width << " " << forward.provider_id()
            << " " << backward.provider_id() << std::endl;
}
} // namespace

int main() try {
  cambricon_test::use_isolated_card();
  for (auto width : {1, 1025, 151936}) test(width);
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << std::endl;
  return 1;
}
