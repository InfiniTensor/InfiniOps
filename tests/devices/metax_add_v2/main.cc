#include <infini/ops/build_config.h>
#include <infini/ops/contracts/add_v2.h>
#include <infini/ops/testing/binary_suite.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../metax_device_fixture.h"

#include <algorithm>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Contract = contracts::AddV2;
const std::string native_provider = std::string("pilot.metax.add.0:") + Contract::hash;

void run_case(const Context &context, const testing::BinaryCase &fixture, double alpha) {
  Buffer input(fixture.input), other(fixture.other), original(fixture.initial), rebound(fixture.initial);
  const auto view = [&](const Buffer &buffer, const Tensor::Shape &shape, const Tensor::Strides &strides) {
    return Tensor(buffer.storage.get(), shape, DataType::kFloat32, context.device,
                  testing::suite_strides(shape, strides));
  };
  const auto a = view(input, fixture.input_shape, fixture.input_strides);
  const auto b = view(other, fixture.other_shape, fixture.other_strides);
  const auto y = view(original, fixture.output_shape, fixture.output_strides);
  const auto z = view(rebound, fixture.output_shape, fixture.output_strides);
  const auto stream = static_cast<mcStream_t>(context.stream);
  auto plan = functional::prepare_add_v2(context, a, b, y, {alpha});
  require(plan.provider_id() == native_provider, "MACA AddV2 default provider changed");
  require(!plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "unexpected MACA AddV2 capture or workspace capability");
  plan.call(context, {a, b, z});
  check(mcStreamSynchronize(stream));
  require(original.matches(fixture.initial), "AddV2 wrote the preparation-only output");
  require(rebound.matches(fixture.expected), "AddV2 differs from the shared fixture");
  const auto alias = view(input, fixture.output_shape, fixture.output_strides);
  require(!sdk::global_registry().can_prepare<Contract>(context, {a, b, alias}, {alpha}),
          "MACA AddV2 accepted an aliased output");

#if INFINIOPS_ENABLE_LM_COMPAT
  const auto config = Add::DefaultConfig(context.device.type());
  require(config.implementation_index() == 0 && Add::CanMake(config, a, b, alpha, y),
          "legacy MACA Add slot or support changed");
  Handle handle;
  handle.set_stream(context.stream);
  Add::Call(handle, config, a, b, alpha, y);
  check(mcStreamSynchronize(stream));
  require(original.matches(fixture.expected), "legacy Add Call differs from AddV2");
  Buffer legacy_rebound(fixture.initial);
  const auto legacy_out = view(legacy_rebound, fixture.output_shape, fixture.output_strides);
  if (alpha == 1.0) {
    require(Add::CanMake(config, a, b, y), "legacy short Add no longer supported");
    auto prepared = Add::Make(config, a, b, y);
    require(!prepared->capture_safe() && prepared->workspace_size_in_bytes() == 0,
            "legacy Add plan capability changed");
    (*prepared)(handle, a, b, legacy_out);
    check(mcStreamSynchronize(stream));
  } else {
    auto prepared = Add::Make(config, a, b, alpha, y);
    require(!prepared->capture_safe() && prepared->workspace_size_in_bytes() == 0,
            "legacy Add plan capability changed");
    (*prepared)(handle, a, b, alpha, legacy_out);
    check(mcStreamSynchronize(stream));
  }
  require(legacy_rebound.matches(fixture.expected), "legacy Add plan differs from AddV2");
#endif
  require(input.matches(fixture.input) && other.matches(fixture.other), "Add modified its inputs");
  std::cout << "PASS SHARED ADDV2 CASE\n";
}
} // namespace

extern "C" int metax_add_v2_main(int argc, char **argv) {
  try {
    const bool aten_alternate = argc == 3 && std::string_view(argv[2]) == "--aten-alternate";
    require(argc == 2 || aten_alternate, "pass the MACA device index and optional --aten-alternate");
    const auto index = std::stoi(argv[1]);
    const Device device(Device::Type::kMetax, index);
    infini::rt::set_runtime_device_type(device.type());
    check(mcSetDevice(index));
    Stream stream;
    Context context(device);
    context.stream = stream.value;
    std::vector<std::string> expected{native_provider};
#if INFINIOPS_ENABLE_LM_COMPAT
    std::vector<std::size_t> slots{0};
    if (aten_alternate) {
      expected.push_back(std::string("metax.aten.add:") + Contract::hash);
      slots.push_back(1);
    }
    require(Add::active_implementation_indices(device.type()) == slots,
            "legacy MACA Add indices changed");
#else
    require(!aten_alternate, "ATen alternate requires a dual SDK");
#endif
    auto providers = sdk::global_registry().provider_ids<Contract>(device.type());
    std::sort(expected.begin(), expected.end());
    std::sort(providers.begin(), providers.end());
    require(providers == expected, "wrong MACA AddV2 provider identities");
#include "cases.inc"
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

#ifndef INFINIOPS_METAX_ADD_PYTHON_HOST
int main(int argc, char **argv) { return metax_add_v2_main(argc, argv); }
#endif
