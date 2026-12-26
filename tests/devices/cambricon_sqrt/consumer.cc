#include "device.h"
#include <infini/ops/contracts/foreach_sqrt.h>
#include <infini/ops/contracts/sqrt.h>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using F = contracts::ForeachSqrt;
using Word = std::uint32_t;
constexpr Word sentinel = 0x7e112233;

template<bool unary = false>
void check_sqrt(const Context &ctx, const std::vector<std::size_t> &sizes,
                bool rebind = false) {
  const auto total = std::accumulate(sizes.begin(), sizes.end(), sizes.size() * 3 + 1);
  Buffer input(total * sizeof(Word)), output(total * sizeof(Word));
  std::vector<Word> x(total, sentinel), expected(total, sentinel);
  F::Args args;
  std::size_t offset = 1;
  const Word edge[] = {0, 0x80000000, 1, 0x007fffff, 0x00800000, 0x3f7fffff, 0x7f7ffffe,
                       0x7f7fffff, 0x7f800000, 0xff800000, 0xbf800000, 0x7fc00123};
  for (auto n : sizes) {
    args.other.emplace_back(static_cast<Word *>(input.data) + offset, Tensor::Shape{n},
                            DataType::kFloat32, ctx.device);
    args.self.emplace_back(static_cast<Word *>(output.data) + offset, Tensor::Shape{n},
                           DataType::kFloat32, ctx.device);
    for (std::size_t j = 0; j < n; ++j) {
      const auto i = offset + j;
      x[i] = j < std::size(edge) ? edge[j] : Word(i * 2654435761u);
      if (unary || rebind) {
        // Separate full tiles with ordinary data, signed zeros, subnormals
        // and exceptions. Exercise an unaligned partial tile at the end.
        const auto tile = j / 12288;
        const auto lane = j % 12288;
        x[i] = 0x3f000000 + (x[i] & 0xffffff);
        // CNNL preserves even an isolated NaN within a positive tile.
        if (tile % 4 < 2 && lane == 0) x[i] = tile % 2 ? 0xffc00789 : 0x7fc00123;
        if (tile % 4 == 1 && lane == 17) x[i] = 0x80000000;
        if (tile % 4 == 2 && lane == 37) x[i] = 1;
        if (tile % 4 == 3 && lane < std::size(edge)) x[i] = edge[lane];
      }
      float value;
      std::memcpy(&value, &x[i], sizeof(value));
      value = float(std::sqrt(double(value)));
      std::memcpy(&expected[i], &value, sizeof(value));
    }
    offset += n + 3;
  }
  input.put(x);
  std::vector<Word> initial(total, sentinel);
  output.put(initial);
  const auto &registry = sdk::global_registry();
  if constexpr (unary) {
    using U = contracts::Sqrt;
    const U::Args a{args.other[0], args.self[0]};
    auto plan = registry.prepare<U>(ctx, a, {});
    require(plan.provider_id() == std::string("cambricon.cnnl.sqrt:") + U::hash &&
                !plan.workspace_size_in_bytes(), "sqrt route");
    plan.run(ctx, a);
  } else {
    const std::string id = "cambricon_bang.cambricon.arithmetic.foreach_sqrt.batched";
    if (rebind)
      require(sizes.size() == 3 && sizes.front() == sizes.back(), "rebind shapes");
    const auto &out = args.self;
    const auto prepared = rebind ? F::Args{{out[2], out[1], out[0]}, args.other} : args;
    auto plan = registry.prepare<F>(ctx, prepared, {}, Policy{id});
    require(plan.provider_id() == id && !plan.workspace_size_in_bytes(), "foreach_sqrt route");
    if (rebind) {
      const F::Args cross{{out[0], out[1], args.other[0]}, args.other};
      const F::Args repeated{{out[0], out[1], out[0]}, args.other};
      require(!plan.run_if_supported(ctx, cross, {}), "accepted cross-entry alias");
      require(!plan.run_if_supported(ctx, repeated, {}), "accepted repeated output");
      // Same shapes, new destinations and stream after preparation.
      Queue next;
      Context rebound(ctx.device);
      rebound.stream = next.value;
      plan.run(rebound, args);
      check(cnrtQueueSync(next.value));
    } else {
      plan.run(ctx, args);
    }
  }
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  require(input.get<Word>() == x, "sqrt changed input");
  const auto actual = output.get<Word>();
  auto nan = [](Word w) { return (w & 0x7fffffffu) > 0x7f800000u; };
  for (std::size_t i = 0; i < total; ++i) {
    if (unary && nan(x[i])) require(actual[i] == x[i], "sqrt changed a NaN payload");
    require(actual[i] == expected[i] || (nan(actual[i]) && nan(expected[i])),
            "sqrt result or guard mismatch");
  }
}
} // namespace

int main() try {
  use_isolated_card();
  Queue queue;
  Context ctx(Device(Device::Type::kCambricon, 0));
  ctx.stream = queue.value;
  for (auto n : {0, 1, 63, 64, 65, 8191, 8192, 8193})
    check_sqrt(ctx, std::vector<std::size_t>(33, n));
  check_sqrt(ctx, {1, 0, 65, 128, 129, 255, 256, 0, 257, 1023, 1024, 4097});
  check_sqrt(ctx, std::vector<std::size_t>(8, 1024));
  check_sqrt(ctx, std::vector<std::size_t>(64, 35));
  check_sqrt(ctx, {(1u << 24) + 1, 0, (1u << 24) + 1}, true);
  check_sqrt<true>(ctx, {4097});
  check_sqrt<true>(ctx, {(1u << 24) + 1});
  std::cout << "Cambricon sqrt PASS\n";
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
