#include "device.h"
#include <infini/ops/contracts/gelu.h>
#include <algorithm>
#include <iostream>
#include <numeric>

void run_stages(cnrtQueue_t, const void *, void *);

int main(int argc, char **argv) try {
  using namespace cambricon_test;
  using namespace infini::ops;
  using Gelu = contracts::Gelu;
  using Word = std::uint16_t;
  constexpr std::size_t n = 65536;
  use_isolated_card();
  Queue first, second;
  Context ctx(Device(Device::Type::kCambricon, 0));
  ctx.stream = first.value;
  std::vector<Word> words(n + 2, 0x4991), initial(n + 2, 0x52ba);
  std::iota(words.begin() + 1, words.end() - 1, 0u);
  Buffer input(words.size() * sizeof(Word)), reference(input.bytes), trial(input.bytes);
  input.put(words);
  reference.put(initial);
  trial.put(initial);
  auto view = [&](Buffer &buf) {
    return Tensor(static_cast<Word *>(buf.data) + 1, {n}, DataType::kBFloat16, ctx.device);
  };
  auto x = view(input), r = view(reference), y = view(trial);
  Buffer scratch(n * 6 * sizeof(std::uint32_t));
  run_stages(first.value, x.data(), scratch.data);
  check(cnrtGetLastError());
  check(cnrtQueueSync(first.value));
  const auto stages = scratch.get<std::uint32_t>();
  for (std::size_t i = 0; i < 3 * n; ++i) {
    if (stages[i] != stages[i + 3 * n]) {
      std::cerr << "stage " << i / n << " BF16 input 0x" << std::hex << i % n
                << " expected " << stages[i] << " got " << stages[i + 3 * n] << '\n';
      return 1;
    }
  }
  const auto &registry = sdk::global_registry();
  const Policy policy{"cambricon.bang.gelu.ordered_tanh_bf16"};
  const bool ordered = argc == 2 && std::string(argv[1]) == "--ordered";
  require(ordered || argc == 1, "expected optional --ordered");
  auto scalar = registry.prepare_fixed<Gelu>(ctx, {x, r}, {true});
  auto automatic = registry.prepare<Gelu>(ctx, {x, y}, {true});
  require(automatic.provider_id() == (ordered ? policy.provider_id : scalar.provider_id()),
          "unexpected automatic provider");
  require(registry.prepare<Gelu>(ctx, {x, y}, {false}).provider_id() == scalar.provider_id(),
          "erf changed provider");
  require(!registry.try_automatic<Gelu>(ctx, {x, y}, {true}, sdk::Use::Retained, true),
          "selected during capture");
  for (std::size_t count : {4095u, 4096u, 4097u}) {
    Tensor u(input.data, {count}, DataType::kBFloat16, ctx.device);
    Tensor v(trial.data, {count}, DataType::kBFloat16, ctx.device);
    const auto &selected = ordered && count >= 4096 ? policy.provider_id : scalar.provider_id();
    require(registry.prepare<Gelu>(ctx, {u, v}, {true}).provider_id() == selected,
            "wrong threshold");
  }
  auto vector = registry.prepare<Gelu>(ctx, {x, y}, {true}, policy);
  require(scalar.provider_id() == std::string("pilot.cambricon.gelu.0:") + Gelu::hash &&
              vector.provider_id() == policy.provider_id, "unexpected GELU route");
  require(!registry.can_prepare<Gelu>(ctx, {x, y}, {false}, policy), "accepted erf");
  require(!registry.can_prepare<Gelu>(ctx, {x, x}, {true}, policy), "accepted alias");
  scalar.run(ctx, {x, r});
  vector.run(ctx, {x, y});
  check(cnrtQueueSync(first.value));
  const auto expected = reference.get<Word>();
  require(expected.front() == initial.front() && expected.back() == initial.back(), "guard");
  require(trial.get<Word>() == expected && input.get<Word>() == words, "BF16 domain");
  trial.put(initial);
  automatic.run(ctx, {x, y});
  check(cnrtQueueSync(first.value));
  require(trial.get<Word>() == expected && input.get<Word>() == words, "automatic BF16 domain");
  ctx.stream = second.value;
  vector.run(ctx, {y, r});
  scalar.run(ctx, {y, x});
  check(cnrtQueueSync(second.value));
  const auto explicit_result = reference.get<Word>(), rebound = input.get<Word>();
  require(explicit_result.front() == initial.front() && explicit_result.back() == initial.back() &&
              std::equal(explicit_result.begin() + 1, explicit_result.end() - 1, rebound.begin() + 1),
          "explicit rebound result");
  reference.put(initial);
  automatic.run(ctx, {y, r});
  check(cnrtQueueSync(second.value));
  require(trial.get<Word>() == expected, "changed rebound input");
  const auto got = reference.get<Word>(), ref = input.get<Word>();
  require(got.front() == initial.front() && got.back() == initial.back() &&
              ref.front() == words.front() && ref.back() == words.back(), "rebound guard");
  require(std::equal(got.begin() + 1, got.end() - 1, ref.begin() + 1), "rebound result");
  std::cout << "Cambricon tanh GELU PASS (65536 BF16 encodings, 3 FP32 stages)\n";
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
