#include "tensor_fixture.h"
#ifndef TEST_FIXED_SDK
#if __has_include(<infini/ops/contracts/add_v2.h>)
#include <infini/ops/contracts/add_v2.h>
#define CAMBRICON_TEST_HAS_ADD
#else
namespace infini::ops::contracts { struct AddV2; }
#endif
#if __has_include(<infini/ops/contracts/mul.h>)
#include <infini/ops/contracts/mul.h>
#define CAMBRICON_TEST_HAS_MUL
#else
namespace infini::ops::contracts { struct Mul; }
#endif
#endif

#include <iostream>
#include <sstream>
#include <type_traits>

namespace {
using namespace infini::ops;
using namespace cambricon_test;

#ifdef TEST_MODERN_ONLY
using Add = contracts::AddV2;
using Mul = contracts::Mul;
#else
template <class Operation, class Call>
decltype(auto) with_arguments(Call call, const Tensor &input, const Tensor &other,
                              const Tensor &out, double alpha, bool explicit_alpha) {
  if constexpr (std::is_same_v<Operation, Add>) {
    if (explicit_alpha)
      return call(input, other, alpha, out);
  }
  return call(input, other, out);
}
#endif

template <class Operation, class Word>
void verify(const std::string &mode, DataType dtype, std::istream &fixture) {
  double alpha;
  int explicit_alpha;
  require(bool(fixture >> alpha >> explicit_alpha), "missing binary attributes");
  const Device device(Device::Type::kCambricon, 0);
  InputPair<Word> x(fixture, dtype, device), y(fixture, dtype, device), out(fixture, dtype, device);
  Queue first, second;

  const auto result = [&](Queue &queue, const Buffer &input, const Buffer &other,
                          const Buffer &output) {
    check(cnrtQueueSync(queue.value));
    require(input.get<Word>() == x.initial && other.get<Word>() == y.initial,
            "binary operation mutated a read-only input");
    std::cout << "OUTPUT";
    for (auto word : output.get<Word>())
      std::cout << ' ' << word;
    std::cout << '\n';
  };

#ifndef TEST_FIXED_SDK
  constexpr bool is_add = std::is_same_v<Operation, Add>;
  using Contract = std::conditional_t<is_add, contracts::AddV2, contracts::Mul>;
  typename Contract::Attrs attrs{};
  if constexpr (is_add)
    attrs.alpha = alpha;
  const auto &registry = sdk::global_registry();
  if (mode == "reject") {
    Context ctx(device);
    require(!registry.can_prepare<Contract>(ctx, {x.a, y.a, out.a}, attrs),
            "unqualified 64-bit BANG implementation was admitted");
    std::cout << "REJECT\n";
    return;
  }
  if (mode == "modern") {
    Context ctx(device);
    ctx.stream = first.value;
    auto plan = registry.prepare<Contract>(ctx, {x.a, y.a, out.a}, attrs);
    const char *prefix = is_add ? "pilot.cambricon.add.0:" : "pilot.cambricon.mul.0:";
    require(plan.provider_id().rfind(prefix, 0) == 0, "unexpected BANG provider");
    Buffer workspace(plan.workspace_size_in_bytes());
    ctx.workspace = workspace.data;
    ctx.workspace_size_in_bytes = workspace.bytes;
    std::cout << "META " << workspace.bytes << ' ' << plan.capture_safe() << '\n';
    plan.run(ctx, {x.a, y.a, out.a});
    result(first, x.first, y.first, out.first);
    ctx.stream = second.value;
    plan.run(ctx, {x.b, y.b, out.b});
    result(second, x.second, y.second, out.second);
    return;
  }
#endif

#ifndef TEST_MODERN_ONLY
  require(mode == "legacy", "unknown binary entry point");
  require(Operation::active_implementation_indices(device.type()) ==
              std::vector<std::size_t>{0}, "expected frozen BANG slot 0");
  const auto config = Operation::DefaultConfig(device.type());
  auto plan = with_arguments<Operation>([&](const auto &...args) {
    require(Operation::CanMake(config, args...), "legacy CanMake failed");
    return Operation::Make(config, args...);
  }, x.a, y.a, out.a, alpha, explicit_alpha);
  Buffer workspace(plan->workspace_size_in_bytes());
  std::cout << "META " << workspace.bytes << ' ' << plan->capture_safe() << '\n';
  Handle handle;
  handle.set_workspace(workspace.data);
  handle.set_workspace_size_in_bytes(workspace.bytes);
  handle.set_stream(first.value);
  with_arguments<Operation>([&](const auto &...args) { Operation::Call(handle, config, args...); },
                            x.a, y.a, out.a, alpha, explicit_alpha);
  result(first, x.first, y.first, out.first);
  handle.set_stream(second.value);
  with_arguments<Operation>([&](const auto &...args) { (*plan)(handle, args...); },
                            x.b, y.b, out.b, alpha, explicit_alpha);
  result(second, x.second, y.second, out.second);
#else
  throw std::invalid_argument("legacy interface is absent from this SDK");
#endif
}

template <class Word>
void run(const std::string &mode, DataType dtype, std::istream &fixture) {
  std::string operation;
  require(bool(fixture >> operation), "missing binary operation");
#if !defined(TEST_MODERN_ONLY) || defined(CAMBRICON_TEST_HAS_ADD)
  if (operation == "add") {
    verify<Add, Word>(mode, dtype, fixture);
    return;
  }
#endif
#if !defined(TEST_MODERN_ONLY) || defined(CAMBRICON_TEST_HAS_MUL)
  if (operation == "mul") {
    verify<Mul, Word>(mode, dtype, fixture);
    return;
  }
#endif
  throw std::invalid_argument("unknown or unselected binary operation");
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 4, "supply entry point, dtype and a shared fixture");
    use_isolated_card();
    const std::string type(argv[2]);
    std::istringstream fixture(argv[3]);
    if (type == "f32")
      run<std::uint32_t>(argv[1], DataType::kFloat32, fixture);
    else if (type == "f16")
      run<std::uint16_t>(argv[1], DataType::kFloat16, fixture);
    else if (type == "bf16")
      run<std::uint16_t>(argv[1], DataType::kBFloat16, fixture);
    else if (type == "i32")
      run<std::uint32_t>(argv[1], DataType::kInt32, fixture);
    else if (type == "i64")
      run<std::uint64_t>(argv[1], DataType::kInt64, fixture);
    else if (type == "i16")
      run<std::uint16_t>(argv[1], DataType::kInt16, fixture);
    else if (type == "u16")
      run<std::uint16_t>(argv[1], DataType::kUInt16, fixture);
    else if (type == "u32")
      run<std::uint32_t>(argv[1], DataType::kUInt32, fixture);
    else if (type == "u64")
      run<std::uint64_t>(argv[1], DataType::kUInt64, fixture);
    else
      throw std::invalid_argument("unknown fixture dtype");
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
