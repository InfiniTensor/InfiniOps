#include <infini/ops/contracts/embedding.h>
#include "../ascend_common/device_fixture.h"
#ifdef INFINIOPS_TEST_LEGACY_EMBEDDING
#include <infini/ops.h>
#endif

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;

template <class Index, class Value>
void verify_gather(Device device, rt::Stream stream, DataType dtype,
                   const std::vector<Value> &values, bool legacy) {
  const auto index_type =
      std::is_same_v<Index, std::int32_t> ? DataType::kInt32 : DataType::kInt64;
  const std::vector<Value> next_values{values[5], values[4], values[3],
                                       values[2], values[1], values[0]};
  const std::vector<Index> first_ids{2, 0}, next_ids{1, 1};
  Buffer<Index> first_indices(stream, first_ids), next_indices(stream, next_ids);
  Buffer<Value> first_table(stream, values), next_table(stream, next_values);
  Buffer<Value> first_output(stream, std::vector<Value>(4));
  Buffer<Value> next_output(stream, std::vector<Value>(4));
  const auto x = first_indices.view(device, {2}, index_type);
  const auto x2 = next_indices.view(device, {2}, index_type);
  const auto w = first_table.view(device, {3, 2}, dtype);
  const auto w2 = next_table.view(device, {3, 2}, dtype);
  const auto y = first_output.view(device, {2, 2}, dtype);
  const auto y2 = next_output.view(device, {2, 2}, dtype);
  const std::vector<Value> expected{values[4], values[5], values[0], values[1]};
  const std::vector<Value> expected_next{values[3], values[2], values[3], values[2]};

#ifdef INFINIOPS_TEST_LEGACY_EMBEDDING
  if (legacy) {
    Handle handle;
    handle.set_stream(stream);
    const auto config = Embedding::DefaultConfig(device.type());
    require(config.implementation_index() == 0 && Embedding::CanMake(config, x, w, y),
            "legacy embedding route changed");
    auto plan = Embedding::Make(config, x, w, y);
    require(plan && !plan->capture_safe() && plan->workspace_size_in_bytes() == 0,
            "legacy embedding plan resources changed");
    (*plan)(handle, x, w, y);
    first_output.compare(expected);
    (*plan)(handle, x2, w2, y2);
  } else
#else
  require(!legacy, "legacy test requires a dual-interface SDK");
#endif
  {
    using Contract = contracts::Embedding;
    Context context(device);
    context.stream = stream;
    auto &registry = sdk::global_registry();
    require(registry.provider_ids<Contract>(device.type()) == std::vector<std::string>{
                std::string("pilot.ascend.embedding.0:") + Contract::hash},
            "modern embedding provider changed");
    auto options = Contract::Attrs{};
    options.max_norm = 0.5;
    require(!registry.can_prepare<Contract>(context, {x, w, y}, options) &&
                !registry.can_prepare<Contract>(Context(device), {x, w, y}, {}),
            "modern Embedding admitted unqualified renorm or default stream");
    auto plan = functional::prepare_embedding(context, x, w, y);
    require(!plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
            "modern Embedding plan resources changed");
    plan.call(context, {x, w, y});
    first_output.compare(expected);
    plan.call(context, {x2, w2, y2});
  }
  next_output.compare(expected_next);
  first_indices.compare(first_ids);
  next_indices.compare(next_ids);
  first_table.compare(values);
  next_table.compare(next_values);
}

#ifdef INFINIOPS_TEST_LEGACY_EMBEDDING
void verify_renorm(Device device, rt::Stream stream) {
  Buffer<std::int32_t> indices(stream, {1});
  Buffer<float> table(stream, {3.f, 4.f, 0.f, 2.f, 6.f, 8.f});
  Buffer<float> output(stream, {-11.f, -11.f});
  const auto x = indices.view(device, {1}, DataType::kInt32);
  const auto w = table.view(device, {3, 2}, DataType::kFloat32);
  const auto y = output.view(device, {1, 2}, DataType::kFloat32);
  Handle handle;
  handle.set_stream(stream);
  auto config = Embedding::DefaultConfig(device.type());
  Embedding::Call(handle, config, x, w, std::nullopt, std::optional<double>{1.0},
                  2.0, false, false, y);
  output.compare({0.f, 1.f});
  table.compare({3.f, 4.f, 0.f, 1.f, 6.f, 8.f});
}
#endif

template <class Index>
void verify_type(Device device, rt::Stream stream, const std::string &type, bool legacy) {
  if (type == "fp32") {
    verify_gather<Index, float>(device, stream, DataType::kFloat32,
                               {1.f, 2.f, 3.f, 4.f, 5.f, 6.f}, legacy);
  } else if (type == "bf16") {
    verify_gather<Index, std::uint16_t>(device, stream, DataType::kBFloat16,
                                       {0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0}, legacy);
  } else if (type == "fp16") {
    verify_gather<Index, std::uint16_t>(device, stream, DataType::kFloat16,
                                       {0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600}, legacy);
  } else {
    throw std::invalid_argument("unknown weight dtype");
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 5, "pass physical device, modern or legacy, weight dtype, and index dtype");
    const int index = std::stoi(argv[1]);
    const std::string mode = argv[2], dtype = argv[3], indices = argv[4];
    require(mode == "modern" || mode == "legacy", "unknown verification mode");
    require(indices == "i32" || indices == "i64", "unknown index dtype");
    const Device device = select_device(index);
    Stream stream;
#ifdef INFINIOPS_TEST_LEGACY_EMBEDDING
    if (mode == "legacy" && dtype == "renorm") {
      verify_renorm(device, stream.value);
    } else
#endif
    if (indices == "i32") {
      verify_type<std::int32_t>(device, stream.value, dtype, mode == "legacy");
    } else {
      verify_type<std::int64_t>(device, stream.value, dtype, mode == "legacy");
    }
    std::cout << "PASS ASCEND EMBEDDING " << mode << ' ' << dtype << ' ' << indices << '\n';
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
