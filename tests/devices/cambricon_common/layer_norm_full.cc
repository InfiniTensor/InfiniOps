// Standalone next SDK regression for the MLU590-M9D CNNL 2.2.14 path.
// Run with one visible device and INFINIOPS_TEST_CAMBRICON_PCI set.
#include "device.h"
#include <infini/ops/contracts/layer_norm_backward.h>

#include <algorithm>
#include <cstring>
#include <iostream>
#include <random>
#include <limits>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Grad = contracts::LayerNormBackward;
using Word = std::uint16_t;
using Shape = Tensor::Shape;
constexpr std::size_t rows = 1025, width = 1024, count = rows * width;
constexpr auto bf = DataType::kBFloat16, fp = DataType::kFloat32;
constexpr Grad::Attrs full{true, true, true};

struct Batch {
  Buffer dy{2 * (count + 2)}, x{2 * (count + 2)}, w{2 * (width + 2)};
  Buffer mean{4 * (rows + 2)}, inv{4 * (rows + 2)};
  Buffer dx{2 * (count + 2)}, dw{2 * (width + 2)}, db{2 * (width + 2)};

  Grad::Args bind(Device dev, bool flat, int offset) {
    const Shape data = flat ? Shape{rows, width} : Shape{1, rows, width};
    const Shape stats = flat ? Shape{rows, 1} : Shape{1, rows, 1};
    auto tensor = [&](Buffer &b, const Shape &shape) {
      return Tensor(static_cast<Word *>(b.data) + offset, shape, bf, dev);
    };
    return {tensor(dy, data), tensor(x, data),
            Tensor(static_cast<float *>(mean.data) + offset, stats, fp, dev),
            Tensor(static_cast<float *>(inv.data) + offset, stats, fp, dev),
            tensor(w, {width}), tensor(dx, data), tensor(dw, {width}), tensor(db, {width})};
  }
};

template <class T>
void unchanged(const Buffer &buffer, const std::vector<T> &host) {
  const auto actual = buffer.get<T>();
  require(!std::memcmp(host.data(), actual.data(), buffer.bytes), "input changed");
}

void exercise(Context ctx, bool flat) {
  Batch initial, shifted;
  const auto a = initial.bind(ctx.device, flat, 0);
  const auto &registry = sdk::global_registry();
  const char *key = "INFINIOPS_EXPERIMENTAL_BF16_LN";
  unsetenv(key);
  auto ref = registry.prepare<Grad>(ctx, a, full);
  setenv(key, "2", 1);
  auto trial = registry.prepare<Grad>(ctx, a, full);
  unsetenv(key);
  require(ref.provider_id() == trial.provider_id() &&
          trial.provider_id().rfind("cambricon.cnnl.layer_norm_backward:", 0) == 0,
          "expected CNNL provider");
  const auto bytes = trial.workspace_size_in_bytes();
  require(bytes > 0 && bytes <= ref.workspace_size_in_bytes(), "unexpected workspace");
  Buffer reference(ref.workspace_size_in_bytes()), workspace(bytes), alternate(bytes);
  Queue other;
  const auto stream = ctx.stream;
  std::mt19937 rng(2301);
  for (int pattern = 0; pattern < 7; ++pattern) {
    const int off = pattern % 2;
    auto &b = off ? shifted : initial;
    auto args = b.bind(ctx.device, flat, off);
    ctx.stream = off ? other.value : stream;
    std::vector<Word> x(count + 2), dy(count + 2), gamma(width + 2, 0x3f80);
    std::vector<float> mean(rows + 2), inv(rows + 2, 1.f);
    if (pattern == 0) {
      // The last row contains +2^30, 1 and -2^30. Even/odd group
      // reduction preserves the unit. Serial addition loses it.
      const auto tail = count - width;
      dy[tail] = 0x4e80;
      dy[tail + 16] = 0x3f80;
      dy[tail + 32] = 0xce80;
    } else {
      for (auto &v : gamma) v = 0x3e80 + rng() % 384;
      for (auto &v : mean) v = (int(rng() % 4096) - 2048) * 0.000137f;
      for (auto &v : inv) v = 0.98f + (rng() % 1024) * 0.00087f;
      for (std::size_t i = 0; i < count; ++i) {
        x[i + off] = (rng() & 0x8000) | (0x3a00 + rng() % 0x800);
        dy[i + off] = (rng() & 0x8000) | (0x3400 + rng() % 0xe00);
        if (pattern == 2) dy[i + off] = (rng() & 0x8000) | (rng() % 256);
        if (pattern == 3) {
          x[i + off] = Word(i);
          dy[i + off] = Word(179 * i);
        }
        if (pattern == 4) dy[i + off] = 0x8000;
      }
      if (pattern == 5) {
        mean[off] = std::numeric_limits<float>::quiet_NaN();
        inv[rows - 1 + off] = std::numeric_limits<float>::infinity();
        dy[count - 1 + off] = 0xff80;
      }
      if (pattern == 6) args.weight.emplace(b.x.data, Shape{width}, bf, ctx.device);
    }
    b.x.put(x);
    b.dy.put(dy);
    b.w.put(gamma);
    b.mean.put(mean);
    b.inv.put(inv);
    auto submit = [&](auto &plan, Buffer &scratch, Word poison) {
      std::vector<Word> data(count + 2, poison), param(width + 2, poison);
      b.dx.put(data);
      b.dw.put(param);
      b.db.put(param);
      ctx.workspace = scratch.data;
      ctx.workspace_size_in_bytes = scratch.bytes;
      plan.run(ctx, args);
      check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
      unchanged(b.x, x);
      unchanged(b.dy, dy);
      unchanged(b.w, gamma);
      unchanged(b.mean, mean);
      unchanged(b.inv, inv);
      std::array<std::vector<Word>, 3> result{b.dx.get<Word>(), b.dw.get<Word>(), b.db.get<Word>()};
      for (auto &out : result) {
        const auto n = out.size() - 2;
        for (std::size_t i : {std::size_t(0), n, n + 1}) {
          if (i >= std::size_t(off) && i < n + off) continue;
          require(out[i] == poison, "gradient boundary changed");
          out[i] = 0;
        }
      }
      return result;
    };
    const auto expected = submit(ref, reference, 0x5555);
    const auto actual = submit(trial, off ? alternate : workspace, 0xaaaa);
    require(expected == actual, "gradient bits changed");
    if (pattern == 0) {
      const auto tail = count - width;
      for (std::size_t i = 0; i < count; ++i) {
        const Word dx = i < tail ? 0 : (dy[i] ? dy[i] : 0xba80);
        require(actual[0][i] == dx, "wrong cancellation gradient");
      }
      for (std::size_t j = 0; j < width; ++j)
        require(actual[1][j] == 0 && actual[2][j] == dy[tail + j], "wrong tail gradient");
    }
    if (pattern == 1) {
      auto reject = [&](Context bad, const Grad::Args &binding) {
        try { trial.run(bad, binding); } catch (const std::invalid_argument &) { return; }
        require(false, "invalid binding accepted");
      };
      auto bad = args;
      bad.grad_input.emplace(args.input);
      reject(ctx, bad);
      bad.grad_input.emplace(b.dy.data, args.input.shape(), bf, ctx.device);
      reject(ctx, bad);
      auto overlap = args;
      overlap.grad_bias.emplace(*args.grad_weight);
      reject(ctx, overlap);
      overlap.grad_bias.emplace(b.dx.data, Shape{width}, bf, ctx.device);
      reject(ctx, overlap);
      auto altered = ctx;
      altered.workspace = b.x.data;
      reject(altered, args);
      altered.workspace = b.dx.data;
      reject(altered, args);
      altered.workspace = static_cast<char *>(ctx.workspace) + 1;
      reject(altered, args);
      altered = ctx;
      --altered.workspace_size_in_bytes;
      reject(altered, args);
    }
    std::cout << "rank=" << args.input.ndim() << " pattern=" << pattern << " offset=" << off
              << " workspace=" << bytes << " PASS" << std::endl;
  }
}
} // namespace

int main() {
  require(std::getenv("INFINIOPS_TEST_CAMBRICON_PCI"), "missing approved PCI");
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Queue queue;
  Context ctx(Device(Device::Type::kCambricon, 0));
  ctx.stream = queue.value;
  for (bool flat : {false, true}) exercise(ctx, flat);
}
