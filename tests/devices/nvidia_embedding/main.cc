#include <infini/ops/build_config.h>
#include <infini/ops/contracts/embedding.h>
#include <infini/ops/testing/binary_suite.h>
#include <infini/ops/testing/nvidia_unary_suite.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>

namespace infini::ops::testing {
template <class Invoke>
void run_nvidia_embedding_case(const BinaryCase &fixture, std::optional<std::int64_t> padding_idx,
                               std::optional<double> max_norm, double norm_type,
                               bool scale_grad_by_freq, bool sparse, Invoke invoke) {
  if (max_norm)
    throw std::runtime_error("public gather fixtures must retain their input table");
  std::vector<std::int32_t> indices;
  indices.reserve(fixture.input.size());
  for (double value : fixture.input) {
    if (value != std::trunc(value) || value < std::numeric_limits<std::int32_t>::min() ||
        value > std::numeric_limits<std::int32_t>::max())
      throw std::runtime_error("Embedding suite index is not int32");
    indices.push_back(static_cast<std::int32_t>(value));
  }
  const Device device(Device::Type::kNvidia, 0);
  auto input = nvidia_suite::buffer(indices);
  auto weight = nvidia_suite::buffer(fixture.other);
  auto output = nvidia_suite::buffer(fixture.initial);
  const Tensor x(input.get(), fixture.input_shape, DataType::kInt32, device,
                 suite_strides(fixture.input_shape, fixture.input_strides));
  const Tensor table(weight.get(), fixture.other_shape, DataType::kFloat32, device,
                     suite_strides(fixture.other_shape, fixture.other_strides));
  const Tensor out(output.get(), fixture.output_shape, DataType::kFloat32, device,
                   suite_strides(fixture.output_shape, fixture.output_strides));
  invoke(x, table, padding_idx, max_norm, norm_type, scale_grad_by_freq, sparse, out);
  nvidia_suite::check(cudaStreamSynchronize(nullptr));
  std::vector<std::int32_t> observed_indices(indices.size());
  std::vector<float> observed_weight(fixture.other.size()), observed_out(fixture.initial.size());
  nvidia_suite::download(input.get(), observed_indices);
  nvidia_suite::download(weight.get(), observed_weight);
  nvidia_suite::download(output.get(), observed_out);
  if (observed_indices != indices || observed_weight != fixture.other || observed_out != fixture.expected)
    throw std::runtime_error("Embedding differs from the shared gather fixture");
}
} // namespace infini::ops::testing

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::Embedding;

void exercise_protocol(const Context &context) {
  const auto stream = static_cast<cudaStream_t>(context.stream);
  const std::vector<std::int64_t> ids{1, -99, 1, -99, 0};
  auto index_storage = testing::nvidia_suite::buffer(ids);
  const std::vector<float> initial_table{1, 0, 3, 4};
  const std::vector<float> initial(9, -37.F);
  const std::vector<float> gathered{3, 4, -37, 3, 4, -37, 1, 0, -37};
  const std::vector<float> renormalized{1.5F, 2.F, -37, 1.5F, 2.F, -37, 1.F, 0.F, -37};
  Buffer table(initial_table), out(initial), rebound(initial);
  const Tensor x(index_storage.get(), {3}, DataType::kInt64, context.device, {2});
  const Tensor w(table.data.get(), {2, 2}, DataType::kFloat32, context.device);
  const Tensor y(out.data.get(), {3, 2}, DataType::kFloat32, context.device, {3, 1});
  const Tensor z(rebound.data.get(), {3, 2}, DataType::kFloat32, context.device, {3, 1});
  auto verify_renorm = [&] {
    const auto values = out.read();
    const auto weights = table.read();
    require(weights[0] == 1.F && weights[1] == 0.F && std::abs(weights[2] - 1.5F) <= 1e-6F &&
                std::abs(weights[3] - 2.F) <= 1e-6F, "Embedding renorm wrote the wrong table row");
    for (std::size_t i = 0; i < values.size(); ++i)
      require(std::abs(values[i] - renormalized[i]) <= 1e-6F, "Embedding renorm output differs");
  };

  auto gather = functional::prepare_embedding(context, x, w, y, {});
  require(gather.capture_safe() && gather.workspace_size_in_bytes() == 0,
          "lookup lost its prepared Graph capability");
  gather.run(context, {x, w, y});
  checked(cudaStreamSynchronize(stream));
  require(out.read() == gathered && table.read() == initial_table, "strided lookup differs");
  verify_single_kernel_graph(stream, rebound, initial, gathered, [&] {
    gather.run(context, {x, w, z});
  });
  Contract::Attrs attrs;
  attrs.max_norm = 2.5;
  auto renorm = functional::prepare_embedding(context, x, w, y, attrs);
  require(!renorm.capture_safe(), "mutating Embedding unexpectedly declared Graph-safe");
  out.reset(initial);
  renorm.run(context, {x, w, y});
  checked(cudaStreamSynchronize(stream));
  verify_renorm();

#if INFINIOPS_ENABLE_LM_COMPAT
  const auto config = Embedding::DefaultConfig(context.device.type());
  require(config.implementation_index() == 0 && Embedding::CanMake(config, x, w, y) &&
              Embedding::CanMake(config, x, w, std::int64_t{0}, false, false, y),
          "legacy Embedding slot or gather overload changed");
  Handle handle;
  handle.set_stream(context.stream);
  table.reset(initial_table);
  auto lookup = Embedding::Make(config, x, w, y);
  require(lookup->capture_safe(), "legacy lookup lost Graph support");
  verify_single_kernel_graph(stream, rebound, initial, gathered, [&] {
    (*lookup)(handle, x, w, z);
  });
  const std::optional<std::int64_t> no_padding;
  auto renorm_legacy = Embedding::Make(config, x, w, no_padding, attrs.max_norm,
                                       2.0, false, false, y);
  require(!renorm_legacy->capture_safe(), "legacy renorm Graph eligibility changed");
  out.reset(initial);
  (*renorm_legacy)(handle, x, w, no_padding, attrs.max_norm, 2.0, false, false, y);
  checked(cudaStreamSynchronize(stream));
  verify_renorm();
#endif
  std::vector<std::int64_t> observed(ids.size());
  testing::nvidia_suite::download(index_storage.get(), observed);
  require(observed == ids, "Embedding modified index or padding storage");
}
} // namespace

int main() {
  try {
    using namespace infini::ops;
    constexpr auto device = Device::Type::kNvidia;
    const auto &registry = sdk::global_registry();
    const auto ids = registry.provider_ids<Contract>(device);
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.embedding.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.embedding";
#endif
    require(ids == std::vector<std::string>{id}, "wrong NVIDIA Embedding provider ID");
    checked(cudaSetDevice(0));
#include "cases.inc"
    Context context{Device(device, 0)};
    Stream stream;
    context.stream = stream.handle;
    exercise_protocol(context);
    std::cout << "NVIDIA_EMBEDDING_SHARED_AND_GRAPH_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
