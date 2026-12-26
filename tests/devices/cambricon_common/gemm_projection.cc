// Standalone device regression for the modern CNNL + BANG Gemm SDK.
#include "device.h"
#include <infini/ops/contracts/gemm.h>

#include <algorithm>
#include <iostream>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Gemm = contracts::Gemm;
using Word = std::uint16_t;
constexpr auto bf16 = DataType::kBFloat16;
constexpr Word guard = 0xdead;

enum class Layout { Dense, View, Flag };

void exercise(Device device, std::size_t m, std::size_t k, Layout layout) {
  const bool flag = layout == Layout::Flag;
  const bool dense = layout == Layout::Dense;
  const Tensor::Shape shape = flag ? Tensor::Shape{8, k} : Tensor::Shape{k, 8};
  const Tensor::Strides strides = flag ? Tensor::Strides{static_cast<long>(k), 1}
      : dense ? Tensor::Strides{8, 1} : Tensor::Strides{1, static_cast<long>(k)};
  Buffer a((m * k + 2) * sizeof(Word)), b((k * 8 + 2) * sizeof(Word)),
      y((m * 8 + 2) * sizeof(Word));
  auto args = [&](int offset) -> Gemm::Args {
    return {Tensor(static_cast<Word *>(a.data) + offset, {m, k}, bf16, device),
            Tensor(static_cast<Word *>(b.data) + offset, shape, bf16, device, strides),
            Tensor(static_cast<Word *>(y.data) + offset, {m, 8}, bf16, device)};
  };
  Queue first, second;
  Context ctx(device);
  ctx.stream = first.value;
  Gemm::Attrs attrs{};
  attrs.allow_split_k = false;
  if (flag) attrs.trans_b = 1;
  const auto &registry = sdk::global_registry();
  auto plan = registry.prepare<Gemm>(ctx, args(0), attrs);
  require(plan.provider_id() == "cambricon_bang.cambricon.linear_algebra.gemm.reduced" &&
              plan.workspace_size_in_bytes() == 0,
          "expected the zero-workspace BANG projection");
  for (int offset : {0, 1}) {
    std::vector<Word> x(m * k + 2, guard), w(k * 8 + 2, guard);
    std::vector<Word> expected(m * 8 + 2, guard), poison(expected);
    std::fill_n(x.begin() + offset, m * k, Word{0});
    std::fill_n(w.begin() + offset, k * 8, Word{0});
    // (2^25 + 1) - 2^25 must round to zero in FP32 across a tile boundary.
    // The last K position then selects the exact signed weight for each row.
    for (std::size_t row = 0; row < m; ++row) {
      auto *p = x.data() + offset + row * k;
      p[0] = 0x4c00;
      p[511] = 0x3f80;
      p[512] = 0xcc00;
      p[k - 1] = (row + offset) % 2 ? 0xbf80 : 0x3f80;
    }
    for (std::size_t col = 0; col < 8; ++col) {
      auto weight = [&](std::size_t j) -> Word & {
        return w[offset + (dense ? j * 8 + col : col * k + j)];
      };
      weight(0) = weight(511) = weight(512) = 0x3f80;
      weight(k - 1) = static_cast<Word>(0x3f80 + 16 * col);
      for (std::size_t row = 0; row < m; ++row)
        expected[offset + row * 8 + col] = weight(k - 1) ^ ((row + offset) % 2 ? 0x8000 : 0);
    }
    a.put(x);
    b.put(w);
    y.put(poison);
    auto queue = offset ? second.value : first.value;
    ctx.stream = queue;
    plan.run(ctx, args(offset));
    check(cnrtQueueSync(queue));
    require(y.get<Word>() == expected, "projection words or guard changed");
    require(a.get<Word>() == x && b.get<Word>() == w, "projection changed input");
  }
}
} // namespace

int main() try {
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  const Device device(Device::Type::kCambricon, 0);
  for (auto layout : {Layout::Dense, Layout::View, Layout::Flag}) {
    for (auto m : {1, 31, 32, 33, 106, 115, 117, 119, 120, 121, 128, 204})
      exercise(device, m, 2560, layout);
    for (auto m : {97, 100, 102}) exercise(device, m, 5120, layout);
    for (auto m : {1, 29, 30}) exercise(device, m, 17408, layout);
    exercise(device, 17, 2048, layout); // previous tiled kernel
  }
  std::cout << "BF16 projection regression passed\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
