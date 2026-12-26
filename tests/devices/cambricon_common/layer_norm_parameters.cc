// Standalone next SDK regression for the mtp_592 LayerNormBackward package.
// The runner must expose one approved card and set INFINIOPS_TEST_CAMBRICON_PCI.
#include "device.h"
#include <infini/ops/contracts/layer_norm_backward.h>

#include <algorithm>
#include <iostream>
#include <random>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Grad = contracts::LayerNormBackward;
using Word = std::uint16_t;
using Shape = Tensor::Shape;

void compare(Context ctx, std::size_t rows, std::size_t width, int mask,
             const char *mode, bool expected, bool rank2 = false) {
  const auto bf = DataType::kBFloat16, fp = DataType::kFloat32;
  const auto n = rows * width;
  const Shape shape = rank2 ? Shape{rows, width} : Shape{1, rows, width};
  const Shape stats = rank2 ? Shape{rows, 1} : Shape{1, rows, 1};
  Buffer x(2 * n), dy(2 * n), m(4 * rows), s(4 * rows), gamma(2 * width);
  Buffer dx(2 * n), dw(2 * (width + 2)), db(2 * (width + 2));
  std::vector<Word> values(n), grads(n), weights(width, 0x3f80);
  std::vector<float> mean(rows, 0.f), inv(rows, 1.f);
  gamma.put(weights);
  Grad::Attrs attrs{bool(mask & 1), bool(mask & 2), bool(mask & 4)};
  Grad::Args a{Tensor(dy.data, shape, bf, ctx.device), Tensor(x.data, shape, bf, ctx.device),
               Tensor(m.data, stats, fp, ctx.device), Tensor(s.data, stats, fp, ctx.device),
               Tensor(gamma.data, {width}, bf, ctx.device), {}, {}, {}};
  if (attrs.need_grad_input) a.grad_input.emplace(dx.data, shape, bf, ctx.device);
  if (attrs.need_grad_weight)
    a.grad_weight.emplace(static_cast<Word *>(dw.data) + 1, Shape{width}, bf, ctx.device);
  if (attrs.need_grad_bias)
    a.grad_bias.emplace(static_cast<Word *>(db.data) + 1, Shape{width}, bf, ctx.device);

  // Prepare independent plans. Changing the mode must not invalidate a
  // previously prepared plan or change its workspace requirement.
  const auto &registry = sdk::global_registry();
  const char *key = "INFINIOPS_EXPERIMENTAL_BF16_LN";
  unsetenv(key);
  auto reference = registry.prepare<Grad>(ctx, a, attrs);
  setenv(key, mode, 1);
  auto trial = registry.prepare<Grad>(ctx, a, attrs);
  require(trial.provider_id().rfind("cambricon.cnnl.layer_norm_backward:", 0) == 0,
          "wrong provider");
  const auto size = trial.workspace_size_in_bytes();
  require(expected ? size == 16 * width * sizeof(float) && size < reference.workspace_size_in_bytes()
                   : size == reference.workspace_size_in_bytes(), "incorrect parameter route");
  Buffer scratch(reference.workspace_size_in_bytes()), temp(size);
  auto submit = [&](auto &plan, Buffer &space, Word guard) {
    std::vector<Word> sentinel(width + 2, guard);
    dw.put(sentinel);
    db.put(sentinel);
    ctx.workspace = space.data;
    ctx.workspace_size_in_bytes = space.bytes;
    plan.run(ctx, a);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    auto weight = dw.get<Word>(), bias = db.get<Word>();
    for (auto *out : {&weight, &bias}) {
      require(out->front() == guard && out->back() == guard, "parameter boundary write");
      out->front() = out->back() = 0;
    }
    if (!a.grad_weight) weight.clear();
    if (!a.grad_bias) bias.clear();
    return std::array<std::vector<Word>, 3>{a.grad_input ? dx.get<Word>() : std::vector<Word>{},
                                            std::move(weight), std::move(bias)};
  };
  if (expected) {
    ctx.workspace = temp.data;
    ctx.workspace_size_in_bytes = size - 1;
    bool rejected = false;
    try { trial.run(ctx, a); } catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "short workspace accepted");
  }
  std::mt19937 rng(41);
  for (int pattern = 0; pattern < (expected ? 4 : 1); ++pattern) {
    for (std::size_t i = 0; i < n; ++i) {
      values[i] = 0x4000; // 2
      grads[i] = i >= n - width ? 0x3f80 : 0; // Only the very last row contributes.
      if (pattern == 1) {
        values[i] = (rng() & 0x8000) | (0x3800 + rng() % 0xc00);
        grads[i] = (rng() & 0x8000) | (0x3400 + rng() % 0x1000);
      } else if (pattern == 2) {
        grads[i] = 0x8000;
      } else if (pattern == 3) {
        values[i] = Word(i);
        grads[i] = Word(179 * i);
      }
    }
    x.put(values);
    dy.put(grads);
    m.put(mean);
    s.put(inv);
    const auto ref = submit(reference, scratch, 0xaaaa);
    const auto test = submit(trial, temp, 0x5555);
    require(ref == test, "gradient bits changed");
    if (pattern == 0 && expected) {
      for (std::size_t j = 1; j <= width; ++j)
        require(test[1][j] == 0x4000 && test[2][j] == 0x3f80, "incorrect tail gradient");
    }
    require(x.get<Word>() == values && dy.get<Word>() == grads &&
            m.get<float>() == mean && s.get<float>() == inv && gamma.get<Word>() == weights,
            "input modified");
  }
  std::cout << rows << 'x' << width << " rank=" << shape.size() << " mask=" << mask
            << " mode=" << mode << " workspace=" << size << " PASS" << std::endl;
}
} // namespace

int main() {
  require(std::getenv("INFINIOPS_TEST_CAMBRICON_PCI"), "missing authorized PCI");
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Queue queue;
  Context ctx(Device(Device::Type::kCambricon, 0));
  ctx.stream = queue.value;
  for (std::size_t width : {1024, 1152}) {
    const std::size_t rows = width == 1024 ? 1025 : 4096;
    compare(ctx, rows, width, 6, "2", true);
    for (int mask : {1, 2, 3, 4, 5, 7}) compare(ctx, rows, width, mask, "2", false);
    for (auto mode : {"1", "22"}) compare(ctx, rows, width, 6, mode, false);
    compare(ctx, rows, width, 6, "2", false, true);
    compare(ctx, rows - 1, width, 6, "2", false);
    compare(ctx, rows + 1, width, 6, "2", false);
    compare(ctx, rows, width - 1, 6, "2", false);
    compare(ctx, rows, width + 1, 6, "2", false);
  }
}
