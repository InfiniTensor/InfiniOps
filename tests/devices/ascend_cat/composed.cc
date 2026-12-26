#include <infini/ops/contracts/cat.h>
#include "../ascend_common/device_fixture.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using Cat = contracts::Cat;
using Word = std::uint16_t;
constexpr auto bf16 = DataType::kBFloat16;
const std::string vendor = std::string("pilot.ascend.cat.0:") + Cat::hash;
const std::string route = std::string("ascend.composed.cat:") + Cat::hash;
const std::string runtime = std::string("runtime.contiguous.cat:") + Cat::hash;
const Policy pair{"ascend_aclnn.ascend.movement.cat.strided_pair"};

// Specify the expected assembly externally. Never infer it from the inventory
// under test. The Cat package itself publishes both vendor and route.
void check_inventory(Device d, bool has_runtime, bool has_pair) {
  auto &reg = sdk::global_registry();
  std::vector<std::string> expected{vendor, route};
  if (has_runtime) expected.push_back(runtime);
  if (has_pair) expected.push_back(pair.provider_id);
  auto ids = reg.provider_ids<Cat>(d.type());
  std::sort(expected.begin(), expected.end());
  std::sort(ids.begin(), ids.end());
  require(ids == expected && reg.is_composed<Cat>(route, d.type()),
          "wrong Ascend Cat assembly");
}

enum class Right { Dense, Transposed, Padded };

void exercise(Device d, bool has_runtime, bool has_pair, std::size_t h,
              std::size_t t, Right layout) {
  Stream first, second;
  Context x(d), y(d);
  x.stream = first.value;
  y.stream = second.value;
  const auto rows = h * t;
  const bool dense = layout == Right::Dense;
  const bool swapped = layout == Right::Transposed;
  const std::size_t pitch = dense ? 128 : swapped ? 256 : 257;
  using S = Tensor::Stride;
  const Tensor::Strides strides{S(rows * pitch), S(swapped ? pitch : t * pitch),
                                S(swapped ? h * pitch : pitch), 1};
  auto bind = [&](Word *a, Word *b, Word *out) -> Cat::Args {
    return {{Tensor(a, {1, h, t, 128}, bf16, d),
             Tensor(b, {1, h, t, 128}, bf16, d, strides)},
            Tensor(out, {1, h, t, 256}, bf16, d)};
  };
  auto &reg = sdk::global_registry();
  const auto meta = bind(nullptr, nullptr, nullptr);
  const Cat::Attrs attrs{swapped ? -1 : 3};
  const bool bounded = rows <= 2048;
  const bool allowed = dense || (has_runtime && bounded);
  require(bool(reg.can_prepare<Cat>(x, meta, attrs, Policy{vendor})) == dense,
          "vendor domain changed");
  require(bool(reg.can_prepare<Cat>(x, meta, attrs, Policy{runtime})) ==
              (has_runtime && (dense || bounded)), "runtime domain changed");
  require(bool(reg.can_prepare<Cat>(x, meta, attrs, pair)) ==
              (has_pair && bounded && swapped), "unexpected strided pair support");
  require(bool(reg.can_prepare<Cat>(x, meta, attrs)) == allowed,
          "composition changed default support");
  require(!reg.can_prepare<Cat>(Context(d), meta, attrs), "missing stream accepted");
  if (!allowed) return;

  auto plan = reg.prepare_for<Cat>(x, meta, attrs, sdk::Use::Cached);
  require(plan.provider_id() == route && !plan.capture_safe() &&
              plan.workspace_size_in_bytes() == 0, "wrong Cat default or resources");
  for (std::size_t pad : {0, 1, 3}) {
    auto &ctx = pad == 1 ? y : x;
    std::vector<Word> a(rows * 128 + 17), b(rows * pitch + 17);
    std::vector<Word> expected(rows * 256 + 17, 0xdead);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = Word(31 * i + pad);
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = Word(53 * i + pad + 11);
    Buffer<Word> lhs(ctx.stream, a), rhs(ctx.stream, b), out(ctx.stream, expected);
    auto address = [&](const Buffer<Word> &buf) {
      return static_cast<Word *>(buf.view(d, {1}, bf16).data()) + pad;
    };
    auto *l = address(lhs), *r = address(rhs), *o = address(out);
    require(!plan.run_if_supported(ctx, bind(l, r, r + 1), attrs), "output overlap");
    require(!plan.run_if_supported(ctx, bind(l, r, reinterpret_cast<Word *>(
        reinterpret_cast<char *>(o) + 1)), attrs), "misaligned output");
    const auto live = bind(l, r, o);
    require(!plan.run_if_supported(ctx, live, {0}), "axis changed");
    // Composition checks the selected child's stream at execution.
    bool rejected = false;
    try {
      plan.run(Context(d), live);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "missing live stream accepted");
    out.compare(expected);
    for (std::size_t i = 0; i < rows; ++i) {
      const auto src = swapped ? i % t * h + i / t : i;
      for (std::size_t j = 0; j < 128; ++j) {
        expected[pad + 256 * i + j] = a[pad + 128 * i + j];
        expected[pad + 256 * i + j + 128] = b[pad + pitch * src + j];
      }
    }
    plan.run(ctx, live);
    out.compare(expected); // Synchronizes before the next stream reuses the plan.
    lhs.compare(a);
    rhs.compare(b);
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 3, "pass device and Cat assembly: cat, cat_pair, cat_rt or cat_rt_pair");
    const std::string mode = argv[2];
    const bool rt = mode == "cat_rt" || mode == "cat_rt_pair";
    const bool pair_present = mode == "cat_pair" || mode == "cat_rt_pair";
    require(mode == "cat" || rt || pair_present, "unknown Cat assembly");
    auto d = select_device(std::stoi(argv[1]));
    check_inventory(d, rt, pair_present);
    for (auto h : {4, 8})
      for (auto t : {256, 318, 512, 513})
        for (auto layout : {Right::Dense, Right::Transposed, Right::Padded})
          exercise(d, rt, pair_present, h, t, layout);
    std::cout << "PASS Ascend Cat " << mode << " 24 layouts\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
