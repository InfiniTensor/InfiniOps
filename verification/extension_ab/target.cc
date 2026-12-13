// The fixture assembly includes an external and a native provider in ONE Registry.
// Only the test profile admits the external demonstration kernel for this workload.
#include <infini/ops/contracts/rms_norm.h>
#include <infini/ops/experimental/tuning_artifact.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <optional>
#include <vector>
#include <iostream>
#include <stdexcept>

using namespace infini::ops;
namespace tune = experimental::tuning;
using Op = contracts::RmsNorm;
namespace {
void check(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}
void require(bool value, const char *message) {
  if (!value) throw std::runtime_error(message);
}
struct Stream {
  cudaStream_t value{};
  Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(value); }
};
struct Memory {
  float *data{};
  Memory() { check(cudaMalloc(reinterpret_cast<void **>(&data), 3 * 128 * sizeof(float))); }
  ~Memory() { cudaFree(data); }
};
struct Graph {
  cudaGraph_t graph{};
  cudaGraphExec_t exec{};
  void capture(cudaStream_t stream, sdk::Plan<Op> &plan, const Context &ctx, const Op::Args &args) {
    require(plan.capture_safe() && plan.workspace_size_in_bytes() == 0, "unqualified plan");
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    plan.run(ctx, args);
    check(cudaStreamEndCapture(stream, &graph));
    std::size_t nodes{};
    check(cudaGraphGetNodes(graph, nullptr, &nodes));
    require(nodes > 0, "empty capture");
    check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  }
  ~Graph() {
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
  }
};
} // namespace

int main() try {
  check(cudaSetDevice(0));
  cudaDeviceProp props{};
  check(cudaGetDeviceProperties(&props, 0));
  const Device dev(Device::Type::kNvidia, 0);
  const std::string arch = std::to_string(props.major) + std::to_string(props.minor);
  const tune::DeviceTarget target{dev, "nvidia", arch,
      std::string(props.uuid.bytes, sizeof(props.uuid.bytes)), 1, {}};
  const auto &registry = sdk::global_registry();
  const tune::Scope scope{target.environment("two-provider-fixture"), tune::ExecutionMode::DeviceGraph, 0};
  Stream stream;
  Context ctx(dev);
  ctx.stream = stream.value;
  Memory memory;
  Tensor input(memory.data, {1, 128}, DataType::kFloat32, dev);
  Tensor weight(memory.data + 128, {128}, DataType::kFloat32, dev);
  Tensor output(memory.data + 256, {1, 128}, DataType::kFloat32, dev);
  Op::Args args{input, weight, output};
  Op::Attrs attrs{0.25f};
  const std::string native = "nvidia.cuda.rms_norm", external = "external.nvidia.rms_norm.f32";
  tune::SelectionSnapshot::Builder builder(registry, scope);
  tune::QualifiedImage image{external, dev.type(), "nvidia", TEST_IMAGE, {}, 0, true};
  auto missing = image;
  missing.architecture += "-absent";
  require(!builder.add_for_target<Op>(registry, "two-provider-fixture", target, ctx,
                                     args, attrs, {missing}), "missing image admitted");
  auto admitted = builder.add_for_target<Op>(registry, "two-provider-fixture", target, ctx,
                                             args, attrs, {missing, image});
  if (!admitted) throw std::runtime_error(admitted.reason);
  tune::SnapshotPublication publication(registry, scope);
  require(publication.publish(0, {1, std::move(builder).finish()}), "publish failed");
  auto old = publication.pin().snapshot->prepare<Op>(registry, scope, ctx, args, attrs);
  auto forced = publication.pin().snapshot->prepare<Op>(registry, scope, ctx, args, attrs, {native});
  require(old.provider_id() == external && forced.provider_id() == native, "wrong target route");
  // Keep both Plans alive beyond both Graphs.
  std::optional<sdk::Plan<Op>> restored;
  Graph previous, current;
  previous.capture(stream.value, old, ctx, args);
  auto defaults = tune::SelectionSnapshot::Builder(registry, scope).finish();
  require(publication.publish(1, {2, defaults}), "restore failed");
  restored.emplace(publication.pin().snapshot->prepare<Op>(registry, scope, ctx, args, attrs));
  require(restored->provider_id() == native, "product default changed");
  current.capture(stream.value, *restored, ctx, args);
  std::vector<float> data(384, 1.0f);
  for (int i = 0; i < 20; ++i) {
    float x = i % 3 == 0 ? -2.0f : 3.0f;
    std::fill_n(data.begin(), 128, x);
    std::fill_n(data.begin() + 256, 128, -37.0f);
    check(cudaMemcpyAsync(memory.data, data.data(), data.size() * sizeof(float),
                          cudaMemcpyHostToDevice, stream.value));
    check(cudaGraphLaunch(i % 2 ? previous.exec : current.exec, stream.value));
    check(cudaMemcpyAsync(data.data(), memory.data, data.size() * sizeof(float),
                          cudaMemcpyDeviceToHost, stream.value));
    check(cudaStreamSynchronize(stream.value));
    for (int j = 0; j < 128; ++j)
      require(data[j] == x && data[128+j] == 1.0f &&
              std::abs(data[256+j] - x / std::sqrt(x*x + 0.25f)) < 2e-5f, "replay mismatch");
  }
  std::cout << "PASS image=" << arch << " before=" << old.provider_id()
            << " restored=" << restored->provider_id() << " replays=20\n";
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
