#include <infini/ops/build_config.h>
#include <infini/ops/contracts/rms_norm.h>
#include <infini/ops/testing/rms_norm_suite.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../metax_device_fixture.h"

#include <iostream>

namespace infini::ops::testing {
template <class Invoke>
void run_metax_rms_norm_case(const RmsNormCase &fixture, float eps, Invoke invoke) {
  invoke(fixture, eps);
  std::cout << "PASS SHARED RMSNORM CASE\n";
}
} // namespace infini::ops::testing

namespace {
using namespace infini::ops;
using namespace infini::ops::testing;
using namespace infini::ops::verification::metax_fixture;
using Contract = contracts::RmsNorm;

void check_case(const Context &context, const RmsNormCase &fixture, float eps) {
  Buffer input(fixture.input), weight(fixture.weight), original(fixture.initial), rebound(fixture.initial);
  const auto view = [&](const Buffer &buffer, const Tensor::Shape &shape, const Tensor::Strides &strides) {
    return Tensor(buffer.storage.get(), shape, DataType::kFloat32, context.device,
                  strides.empty() ? rms_contiguous(shape) : strides);
  };
  const auto x = view(input, fixture.input_shape, fixture.input_strides);
  const auto w = view(weight, fixture.weight_shape, fixture.weight_strides);
  const auto y = view(original, fixture.output_shape, fixture.output_strides);
  const auto z = view(rebound, fixture.output_shape, fixture.output_strides);
  const RmsNormLayout input_layout{fixture.input_shape, Tensor::Strides(x.strides())};
  const RmsNormLayout layout{fixture.output_shape, Tensor::Strides(z.strides())};
  const auto oracle = rms_reference(fixture.input, fixture.weight, fixture.initial, input_layout, layout, eps);
  rms_check_output(fixture.expected, oracle, layout, "shared RMSNorm golden");
  const auto sync = [&] { check(mcStreamSynchronize(static_cast<mcStream_t>(context.stream))); };
  auto plan = functional::prepare_rms_norm(context, x, w, y, {eps});
  require(!plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "MACA RMSNorm capture or workspace contract changed");
  plan.run(context, {x, w, z});
  sync();
  rms_exact(original.read(), fixture.initial, "RMSNorm preparation output");
  rms_check_output(rebound.read(), fixture.expected, layout, "modern RMSNorm");

#if INFINIOPS_ENABLE_LM_COMPAT
  const auto config = RmsNorm::DefaultConfig(context.device.type());
  require(config.implementation_index() == 0 && RmsNorm::CanMake(config, x, w, eps, y)
              && RmsNorm::CanMake(config, x, w, y),
          "legacy MACA RMSNorm slots or overloads changed");
  Handle handle;
  handle.set_stream(context.stream);
  RmsNorm::Call(handle, config, x, w, eps, y);
  sync();
  rms_exact(original.read(), rebound.read(), "RMSNorm legacy Call / modern");
  auto prepared = RmsNorm::Make(config, x, w, eps, y);
  require(!prepared->capture_safe() && prepared->workspace_size_in_bytes() == 0,
          "legacy RMSNorm execution protocol changed");
  Buffer legacy_rebound(fixture.initial);
  const auto legacy_out = view(legacy_rebound, fixture.output_shape, fixture.output_strides);
  (*prepared)(handle, x, w, legacy_out);
  sync();
  rms_exact(legacy_rebound.read(), rebound.read(), "RMSNorm legacy short invocation");
#endif
  rms_exact(input.read(), fixture.input, "RMSNorm input");
  rms_exact(weight.read(), fixture.weight, "RMSNorm weight");
}

void check_alias(const Context &context) {
  const std::vector<float> initial{1, -1, 2, -2, -37};
  const std::vector<float> scale{2, 3};
  Buffer input(initial), weight(scale);
  const Tensor x(input.storage.get(), {2, 2}, DataType::kFloat32, context.device);
  const Tensor w(weight.storage.get(), {2}, DataType::kFloat32, context.device);
  functional::rms_norm(context, x, w, x, {0.F});
  check(mcStreamSynchronize(static_cast<mcStream_t>(context.stream)));
  rms_check_output(input.read(), std::vector<float>{2, -3, 2, -3, -37}, {{2, 2}, {2, 1}},
                   "RMSNorm exact alias and guard");
}
} // namespace

extern "C" int metax_rms_norm_main(int argc, char **argv) {
  try {
    require(argc == 2, "pass the MACA device index");
    const auto index = std::stoi(argv[1]);
    const Device device(Device::Type::kMetax, index);
    infini::rt::set_runtime_device_type(device.type());
    check(mcSetDevice(index));
    Stream stream;
    Context context(device);
    context.stream = stream.value;
    const auto id = std::string("pilot.metax.rms_norm.0:") + Contract::hash;
    require(sdk::global_registry().provider_ids<Contract>(device.type()) == std::vector<std::string>{id},
            "wrong MACA RMSNorm provider identity");
    const auto invoke = [&](const RmsNormCase &fixture, float eps) { check_case(context, fixture, eps); };
#include "cases.inc"
    check_alias(context);
    std::cout << "PASS RMSNORM EXACT ALIAS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

#ifndef INFINIOPS_METAX_RMS_PYTHON_HOST
int main(int argc, char **argv) { return metax_rms_norm_main(argc, argv); }
#endif
