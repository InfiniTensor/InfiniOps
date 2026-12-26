// Standalone next SDK regression for the mtp_592 LayerNormBackward package.
// The runner must expose one approved card and set INFINIOPS_TEST_CAMBRICON_PCI.
#include "device.h"
#include <infini/ops/contracts/layer_norm_backward.h>

#include <algorithm>
#include <iostream>
#include <random>
#include <type_traits>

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
  unsetenv(key);
  require(trial.provider_id().rfind("cambricon.cnnl.layer_norm_backward:", 0) == 0,
          "wrong provider");
  const auto size = trial.workspace_size_in_bytes();
  const auto pitch = width == 1025 ? 1152 : width;
  const auto vectors = mask == 6 ? 2 : 1;
  const auto ordered_size = 8 * vectors * pitch * sizeof(float);
  if (mask == 1 && rows == 1025 && width == 1024 && std::string(mode) == "2") {
    require(size == 0 && reference.workspace_size_in_bytes() == 2109440,
            "incorrect input-only route");
  } else {
    require(expected ? size == ordered_size && size < reference.workspace_size_in_bytes()
                     : size == reference.workspace_size_in_bytes(), "incorrect parameter route");
  }
  Buffer scratch(reference.workspace_size_in_bytes()), temp(size);
  auto submit = [&](auto &plan, Buffer &space, Word guard, const Grad::Args &args,
                    Buffer &weight_out, Buffer &bias_out) {
    std::vector<Word> sentinel(width + 2, guard);
    weight_out.put(sentinel);
    bias_out.put(sentinel);
    ctx.workspace = space.data;
    ctx.workspace_size_in_bytes = space.bytes;
    plan.run(ctx, args);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    auto weight = weight_out.get<Word>(), bias = bias_out.get<Word>();
    for (auto *out : {&weight, &bias}) {
      require(out->front() == guard && out->back() == guard, "parameter boundary write");
      out->front() = out->back() = 0;
    }
    if (!args.grad_weight) {
      require(std::all_of(weight.begin() + 1, weight.end() - 1,
                          [=](Word x) { return x == guard; }), "unrequested weight write");
      weight.clear();
    }
    if (!args.grad_bias) {
      require(std::all_of(bias.begin() + 1, bias.end() - 1,
                          [=](Word x) { return x == guard; }), "unrequested bias write");
      bias.clear();
    }
    return std::array<std::vector<Word>, 3>{args.grad_input ? dx.get<Word>() : std::vector<Word>{},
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
  for (int pattern = 0; pattern < (expected ? 5 : 1); ++pattern) {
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
      } else if (pattern == 4) {
        // Cancellation across tiles makes a change in reduction order visible.
        values[i] = 0x3f80;
        grads[i] = i / width == rows - 1 ? 0xe0ad : (i / width == i % width ? 0x60ad : 0x3f80);
      }
    }
    x.put(values);
    dy.put(grads);
    m.put(mean);
    s.put(inv);
    const auto ref = submit(reference, scratch, 0xaaaa, a, dw, db);
    const auto test = submit(trial, temp, 0x5555, a, dw, db);
    require(ref == test, "gradient bits changed");
    if (pattern == 0 && expected) {
      for (std::size_t j = 1; j <= width; ++j)
        require((!a.grad_weight || test[1][j] == 0x4000) &&
                (!a.grad_bias || test[2][j] == 0x3f80), "incorrect tail gradient");
    }
    if (expected && pattern == 1) {
      // Both plans have completed. Reuse them on a second queue with new
      // storage and a one-element offset for each input, including statistics.
      const auto original_stream = ctx.stream;
      Queue other;
      ctx.stream = other.value;
      Buffer x2(2 * (n + 1)), dy2(2 * (n + 1)), g2(2 * (width + 1));
      Buffer m2(4 * (rows + 1)), s2(4 * (rows + 1)), space(size);
      auto shifted = [&](Buffer &buf, auto &host, const Shape &dims, DataType dtype) {
        using T = typename std::decay_t<decltype(host)>::value_type;
        std::vector<T> data(host.size() + 1);
        std::copy(host.begin(), host.end(), data.begin() + 1);
        buf.put(data);
        return Tensor(static_cast<T *>(buf.data) + 1, dims, dtype, ctx.device);
      };
      std::vector<float> means(rows), scales(rows);
      for (std::size_t r = 0; r < rows; ++r) {
        means[r] = static_cast<float>(r % 29) * 0.017f - 0.2f;
        scales[r] = static_cast<float>(r % 37) * 0.031f + 0.7f;
      }
      Grad::Args rebound{shifted(dy2, values, shape, bf), shifted(x2, grads, shape, bf),
                         shifted(m2, means, stats, fp), shifted(s2, scales, stats, fp),
                         shifted(g2, weights, {width}, bf), {}, {}, {}};
      Buffer dw2(dw.bytes), db2(db.bytes);
      if (a.grad_weight)
        rebound.grad_weight.emplace(static_cast<Word *>(dw2.data) + 1, Shape{width}, bf, ctx.device);
      if (a.grad_bias)
        rebound.grad_bias.emplace(static_cast<Word *>(db2.data) + 1, Shape{width}, bf, ctx.device);
      const auto second = submit(reference, scratch, 0xaaaa, rebound, dw2, db2);
      require(second == submit(trial, space, 0x5555, rebound, dw2, db2), "rebound gradient bits changed");
      // Input views may coincide. Output views must remain disjoint.
      auto shared = rebound;
      shared.weight.emplace(static_cast<Word *>(x2.data) + 1, Shape{width}, bf, ctx.device);
      const auto shared_ref = submit(reference, scratch, 0xaaaa, shared, dw2, db2);
      require(shared_ref == submit(trial, space, 0x5555, shared, dw2, db2),
              "shared input gradient bits changed");
      auto reject = [&](Context bad, const Grad::Args &args) {
        try { trial.run(bad, args); } catch (const std::invalid_argument &) { return; }
        require(false, "overlap accepted");
      };
      auto bad = rebound;
      (bad.grad_weight ? bad.grad_weight : bad.grad_bias).emplace(*bad.weight);
      reject(ctx, bad);
      (bad.grad_weight ? bad.grad_weight : bad.grad_bias).emplace(
          static_cast<Word *>(x2.data), Shape{width}, bf, ctx.device);
      reject(ctx, bad);
      if (a.grad_weight && a.grad_bias) {
        auto same = rebound;
        same.grad_bias.emplace(*same.grad_weight);
        reject(ctx, same);
      }
      auto overlap = ctx;
      overlap.workspace = x2.data;
      reject(overlap, rebound);
      overlap.workspace = static_cast<char *>(space.data) + 1;
      reject(overlap, rebound);
      auto unchanged = [](const Buffer &buf, const auto &host) {
        using T = typename std::decay_t<decltype(host)>::value_type;
        auto copy = buf.get<T>();
        return copy.front() == T{} && std::equal(host.begin(), host.end(), copy.begin() + 1);
      };
      require(unchanged(x2, grads) && unchanged(dy2, values) && unchanged(g2, weights) &&
              unchanged(m2, means) && unchanged(s2, scales), "rebound input modified");
      ctx.stream = original_stream;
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
  for (std::size_t width : {1024, 1025, 1152}) {
    const std::size_t rows = width == 1152 ? 4096 : 1025;
    for (int mask : {6, 2, 4}) {
      compare(ctx, rows, width, mask, "2", true);
      compare(ctx, rows, width, mask, "2", true, true);
    }
    for (int mask : {1, 3, 5, 7}) compare(ctx, rows, width, mask, "2", false);
    for (auto mode : {"1", "22"}) {
      compare(ctx, rows, width, 6, mode, false);
      compare(ctx, rows, width, 1, mode, false);
    }
    compare(ctx, rows - 1, width, 1, "2", false);
    compare(ctx, rows + 1, width, 1, "2", false);
    compare(ctx, rows - 1, width, 6, "2", false);
    compare(ctx, rows + 1, width, 6, "2", false);
    compare(ctx, rows, width - 1, 6, "2", width == 1025);
    compare(ctx, rows, width + 1, 6, "2", width == 1024);
  }
}
