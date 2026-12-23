#include "device.h"
#ifndef TEST_MODERN_ONLY
#include <infini/ops.h>
#endif
#ifndef TEST_FIXED_SDK
#ifdef TEST_COPY_API
#include <infini/ops/contracts/copy.h>
#else
#include <infini/ops/contracts/softmax.h>
#endif
#endif

#include <cstdint>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
#ifdef TEST_COPY_API
#ifndef TEST_MODERN_ONLY
using Operation = Copy;
#endif
constexpr char provider_prefix[] = "pilot.cambricon.copy.0:";
#else
#ifndef TEST_MODERN_ONLY
using Operation = Softmax;
#endif
constexpr char provider_prefix[] = "pilot.cambricon.softmax.0:";
#endif

template <class Submit>
decltype(auto) with_legacy_arguments(Submit submit, const Tensor &input,
                                     std::int64_t parameter, const Tensor &out) {
#ifdef TEST_COPY_API
  return submit(input, parameter != 0, out);
#else
  return submit(input, parameter, std::optional<DataType>{input.dtype()}, out);
#endif
}

template <class Word>
void verify(const std::string &mode, DataType dtype, std::istream &fixture) {
  std::int64_t parameter;
  std::size_t input_rank, output_rank, input_words, output_words;
  int in_place;
  require(bool(fixture >> parameter >> input_rank >> output_rank >> input_words >>
               output_words >> in_place),
          "missing fixture dimensions");
  auto input_shape = read_words<std::size_t>(fixture, input_rank);
  auto output_shape = read_words<std::size_t>(fixture, output_rank);
  auto in_strides = read_words<std::size_t>(fixture, input_rank);
  auto out_strides = read_words<std::size_t>(fixture, output_rank);
  auto input = read_words<Word>(fixture, input_words);
  auto initial = read_words<Word>(fixture, output_words);
  const Tensor::Shape shape_in(input_shape.begin(), input_shape.end());
  const Tensor::Shape shape_out(output_shape.begin(), output_shape.end());
  const Tensor::Strides strides_in(in_strides.begin(), in_strides.end());
  const Tensor::Strides strides_out(out_strides.begin(), out_strides.end());
  const Device device(Device::Type::kCambricon, 0);
  require(!in_place || (initial.size() == input.size() && shape_in == shape_out &&
                        strides_in == strides_out),
          "in-place fixture views differ");
#ifndef TEST_COPY_API
  require(!in_place || mode == "legacy", "modern Softmax requires disjoint storage");
#endif
  Buffer x(input_words * sizeof(Word)), x2(x.bytes);
  Buffer y(output_words * sizeof(Word)), y2(y.bytes);
  const Tensor a(x.data, shape_in, dtype, device, strides_in);
  const Tensor b(in_place ? x.data : y.data, shape_out, dtype, device, strides_out);
  const Tensor a2(x2.data, shape_in, dtype, device, strides_in);
  const Tensor b2(in_place ? x2.data : y2.data, shape_out, dtype, device, strides_out);
  x.put(input);
  x2.put(input);
  y.put(initial);
  y2.put(initial);
  Queue first, second;
  const auto result = [&](Queue &q, const Buffer &src, const Buffer &dst) {
    check(cnrtQueueSync(q.value));
    if (!in_place)
      require(src.get<Word>() == input, "operation modified its read-only input");
    std::cout << "OUTPUT";
    for (auto v : (in_place ? src : dst).get<Word>())
      std::cout << ' ' << static_cast<std::uint64_t>(v);
    std::cout << '\n';
  };

#ifndef TEST_FIXED_SDK
  if (mode == "modern") {
    Context ctx(device);
    ctx.stream = first.value;
#ifdef TEST_COPY_API
    // Prepare on disjoint addresses before executing the exact-alias case.
    const Tensor disjoint_out(y.data, shape_out, dtype, device, strides_out);
    require(bool(functional::can_prepare_copy(ctx, {a, disjoint_out}, {parameter != 0})),
            "valid modern Cambricon Copy view was rejected");
    auto plan = functional::prepare_copy_args(ctx, {a, disjoint_out}, {parameter != 0});
#else
    require(bool(functional::can_prepare_softmax(ctx, {a, b}, {parameter})) &&
                !functional::can_prepare_softmax(ctx, {a, a}, {parameter}) &&
                !functional::can_prepare_softmax(ctx, {a, b}, {static_cast<std::int64_t>(a.ndim())}),
            "unexpected modern Softmax qualification");
    auto plan = functional::prepare_softmax_args(ctx, {a, b}, {parameter});
#endif
    require(plan.provider_id().rfind(provider_prefix, 0) == 0, "unexpected CNNL provider");
    Buffer workspace(plan.workspace_size_in_bytes());
    ctx.workspace = workspace.data;
    ctx.workspace_size_in_bytes = workspace.bytes;
    std::cout << "META " << workspace.bytes << ' ' << plan.capture_safe() << '\n';
    plan.run(ctx, {a, b});
    result(first, x, y);
    std::vector<Word> poison(input.size());
    x.put(poison);
    ctx.stream = second.value;
    plan.run(ctx, {a2, b2});
    result(second, x2, y2);
    return;
  }
#endif
#ifdef TEST_MODERN_ONLY
  throw std::invalid_argument("the modern SDK consumer accepts only the modern entry point");
#else
  require(mode == "legacy", "unknown entry point");
  require(Operation::active_implementation_indices(device.type()) ==
              std::vector<std::size_t>{0}, "expected frozen slot 0");
  const auto config = Operation::DefaultConfig(device.type());
  const auto plan = with_legacy_arguments([&](const auto &...args) {
    require(Operation::CanMake(config, args...), "legacy CanMake failed");
    return Operation::Make(config, args...);
  }, a, parameter, b);
  Buffer workspace(plan->workspace_size_in_bytes());
  std::cout << "META " << workspace.bytes << ' ' << plan->capture_safe() << '\n';
  Handle handle;
  handle.set_workspace(workspace.data);
  handle.set_workspace_size_in_bytes(workspace.bytes);
  handle.set_stream(first.value);
  with_legacy_arguments([&](const auto &...args) { Operation::Call(handle, config, args...); },
                        a, parameter, b);
  result(first, x, y);
  std::vector<Word> poison(input.size());
  x.put(poison);
  handle.set_stream(second.value);
  with_legacy_arguments([&](const auto &...args) { (*plan)(handle, args...); },
                        a2, parameter, b2);
  result(second, x2, y2);
#endif
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 4, "supply entry point, dtype and a shared fixture");
    use_isolated_card();
    const std::string type(argv[2]);
    std::istringstream fixture(argv[3]);
    if (type == "f32")
      verify<std::uint32_t>(argv[1], DataType::kFloat32, fixture);
    else if (type == "f16")
      verify<std::uint16_t>(argv[1], DataType::kFloat16, fixture);
    else if (type == "bf16")
      verify<std::uint16_t>(argv[1], DataType::kBFloat16, fixture);
    else if (type == "i32")
      verify<std::uint32_t>(argv[1], DataType::kInt32, fixture);
    else if (type == "i64")
      verify<std::uint64_t>(argv[1], DataType::kInt64, fixture);
#ifdef TEST_COPY_API
    else if (type == "f64")
      verify<std::uint64_t>(argv[1], DataType::kFloat64, fixture);
    else if (type == "i8")
      verify<std::uint8_t>(argv[1], DataType::kInt8, fixture);
    else if (type == "u8")
      verify<std::uint8_t>(argv[1], DataType::kUInt8, fixture);
#endif
    else
      throw std::invalid_argument("unknown fixture dtype");
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
