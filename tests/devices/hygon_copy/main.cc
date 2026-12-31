#if HYGON_COPY_LEGACY_REFERENCE || __has_include(<infini/ops.h>)
#include <infini/ops.h>
#endif
#include <infini/ops/testing/unary_suite.h>
#if !HYGON_COPY_LEGACY_REFERENCE
#include <infini/ops/contracts/copy.h>
#endif

#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <cctype>
#include <iostream>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;

void run_case(const Context &context, const Context &rebound,
              const testing::UnaryCase &fixture, bool non_blocking) {
  const auto initial = fixture.initial.empty() ? std::vector<float>{-37} : fixture.initial;
  const auto expected = fixture.expected.empty() ? initial : fixture.expected;
  // Translate source, reference and guards together so stale source bindings cannot pass.
  const auto translated = [](std::vector<float> values) {
    for (auto &value : values)
      value += 64.f;
    return values;
  };
  const auto moved_values = translated(fixture.input);
  const auto moved_initial = translated(initial);
  const auto moved_expected = translated(expected);
  Buffer input(fixture.input), moved_input(moved_values), output(initial), moved_output(moved_initial);
  auto view = [&](const Buffer &buffer, const auto &shape, const auto &strides) {
    return Tensor(buffer.data.get(), shape, DataType::kFloat32, context.device,
                  testing::suite_strides(shape, strides));
  };
  const auto x = view(input, fixture.input_shape, fixture.input_strides);
  const auto moved_x = view(moved_input, fixture.input_shape, fixture.input_strides);
  const auto y = view(output, fixture.output_shape, fixture.output_strides);
  const auto moved_y = view(moved_output, fixture.output_shape, fixture.output_strides);
  const auto moved_stream = static_cast<cudaStream_t>(rebound.stream);

#if HYGON_COPY_LEGACY_REFERENCE || __has_include(<infini/ops.h>)
  const auto stream = static_cast<cudaStream_t>(context.stream);
  const auto config = Copy::DefaultConfig(context.device.type());
  require(config.implementation_index() == 0 && Copy::CanMake(config, x, non_blocking, y),
          "old Copy slot 0 rejected a public layout");
  Handle handle;
  handle.set_stream(stream);
  Copy::Call(handle, config, x, non_blocking, y);
  checked(cudaStreamSynchronize(stream));
  require(output.read() == expected, "old Copy Call changed output or guards");
  auto instance = Copy::Make(config, x, non_blocking, y);
  require(instance && !instance->capture_safe() && instance->workspace_size_in_bytes() == 0,
          "old Copy preparation policy changed");
  handle.set_stream(moved_stream);
  (*instance)(handle, moved_x, !non_blocking, moved_y);
  checked(cudaStreamSynchronize(moved_stream));
  require(moved_output.read() == moved_expected, "old prepared Copy changed rebound output or guards");
  (*instance)(handle, moved_y, non_blocking, moved_y);
  checked(cudaStreamSynchronize(moved_stream));
  require(moved_output.read() == moved_expected, "old identical-view Copy modified storage");

#endif
#if !HYGON_COPY_LEGACY_REFERENCE
  moved_output.reset(moved_initial);
  auto plan = functional::prepare_copy(context, x, y, {non_blocking});
  require(!plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "modern Copy preparation policy changed");
  plan.run(rebound, {moved_x, moved_y});
  checked(cudaStreamSynchronize(moved_stream));
  require(moved_output.read() == moved_expected, "modern Copy changed rebound output or guards");
#endif
  require(input.read() == fixture.input && moved_input.read() == moved_values,
          "Copy changed read-only input");
  std::cout << "COPY_CASE_PASS\n";
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 3, "usage: hygon_copy_conformance ordinal pci-bdf");
    const int ordinal = std::stoi(argv[1]);
    checked(cudaSetDevice(ordinal));
    char bdf[32] = {};
    checked(cudaDeviceGetPCIBusId(bdf, sizeof(bdf), ordinal));
    std::string pci(bdf);
    std::transform(pci.begin(), pci.end(), pci.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    require(pci == argv[2], "wrong physical DCU");
    std::cout << "DEVICE ordinal=" << ordinal << " pci=" << pci << '\n';
    Context context{Device(Device::Type::kHygon, ordinal)}, rebound{context.device};
    Stream first, second;
    context.stream = first.handle;
    rebound.stream = second.handle;
#include "cases.inc"
    std::cout << "HYGON_COPY_CONFORMANCE_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
