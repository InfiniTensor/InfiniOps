#include <infini/ops/build_config.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#include <infini/ops/contracts/gemm.h>
#endif
#include <infini/ops/contracts/tril.h>
#include <infini/ops/contracts/triu.h>
#include "triangular_cases.h"
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>

#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {
using namespace infini::ops;
using Contract = contracts::Triu;
#if !INFINIOPS_ENABLE_LM_COMPAT
using Triu = void;
using Tril = void;
#endif

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

void check(mcError_t status) {
  require(status == mcSuccess, mcGetErrorString(status));
}

struct Stream {
  mcStream_t value{};
  Stream() { check(mcStreamCreateWithFlags(&value, mcStreamNonBlocking)); }
  ~Stream() { mcStreamDestroy(value); }
  Stream(const Stream &) = delete;
};

template <class T> struct Buffer {
  Buffer(const std::vector<T> &data) : count(data.size()) {
    void *storage = nullptr;
    check(mcMalloc(&storage, count * sizeof(T)));
    pointer.reset(storage);
    upload(data);
  }

  void upload(const std::vector<T> &data) {
    require(data.size() == count, "unexpected upload size");
    check(mcMemcpy(pointer.get(), data.data(), count * sizeof(T), mcMemcpyHostToDevice));
  }

  std::vector<T> download() const {
    std::vector<T> data(count);
    check(mcMemcpy(data.data(), pointer.get(), count * sizeof(T), mcMemcpyDeviceToHost));
    return data;
  }

  T *data() const { return static_cast<T *>(pointer.get()); }

  std::size_t count;
  std::unique_ptr<void, decltype(&mcFree)> pointer{nullptr, mcFree};
};

template <class LegacyKey, class MaskContract>
void run_case(const Context &context, const testing::UnaryCase &fixture,
              std::int64_t diagonal) {
  testing::run_triangular_case<LegacyKey, MaskContract, Buffer<float>>(
      context, fixture, diagonal, [&] {
        check(mcStreamSynchronize(static_cast<mcStream_t>(context.stream)));
      });
}

void bf16_alias(const Context &context) {
  // Data includes a negative zero and a NaN payload so a numeric conversion
  // in the provider would be visible even when retained values compare equal.
  const std::vector<std::uint16_t> bits{0x8000, 0x7fc3, 0x4000, 0xdead,
                                        0x4040, 0x4080, 0x40a0, 0xbeef};
  auto expected = bits;
  expected[4] = 0;
  Buffer<std::uint16_t> buffer(bits);
  const Tensor tensor(buffer.data(), {2, 3}, DataType::kBFloat16, context.device, {4, 1});
  const auto &registry = sdk::global_registry();
  auto plan = registry.prepare<Contract>(context, {tensor, tensor}, {0});
  plan.run(context, {tensor, tensor});
  check(mcStreamSynchronize(static_cast<mcStream_t>(context.stream)));
  require(buffer.download() == expected, "in-place BF16 mask changed bits or padding");
  buffer.upload(bits);
  const Tensor overlapping(buffer.data() + 1, {2, 3}, DataType::kBFloat16, context.device, {4, 1});
  require(!registry.can_prepare<Contract>(context, {tensor, overlapping}, {0}),
          "typed Triu accepted partial overlap");
  require(buffer.download() == bits, "overlap query changed storage");
}

void reject_foreign_stream(const Context &context) {
  Buffer<float> x(std::vector<float>{1, 2, 3, 4}), y(std::vector<float>(4, -7));
  const Tensor input(x.data(), {2, 2}, DataType::kFloat32, context.device);
  const Tensor out(y.data(), {2, 2}, DataType::kFloat32, context.device);
  const auto &registry = sdk::global_registry();
  auto plan = registry.prepare<Contract>(context, {input, out}, {1});
  mcCtx_t primary{}, alternate{};
  check(mcCtxGetCurrent(&primary));
  check(mcCtxCreate(&alternate, 0, context.device.index()));
  const auto cleanup = [primary](auto value) {
    mcCtxDestroy(value);
    mcCtxSetCurrent(primary);
  };
  const std::unique_ptr<std::remove_pointer_t<mcCtx_t>, decltype(cleanup)> owner(alternate, cleanup);
  Stream other;
  check(mcCtxSetCurrent(primary));
  auto foreign = context;
  foreign.stream = other.value;
  const auto support = registry.can_prepare<Contract>(foreign, {input, out}, {1});
  require(!support && support.reason == "MetaX triangular mask requires a stream in the active native context",
          "unexpected foreign-stream preparation result");
  bool rejected = false;
  try {
    plan.run(foreign, {input, out});
  } catch (const std::invalid_argument &error) {
    rejected = std::string_view(error.what()) == support.reason;
  }
  require(rejected && y.download() == std::vector<float>(4, -7), "foreign stream wrote output");
  check(mcCtxSetCurrent(alternate));
}

void probe_graph(const Context &context, bool include_gemm) {
  auto stream = static_cast<mcStream_t>(context.stream);
  const std::vector<float> input{1, 2, 3, 4, 5, 6};
  const std::vector<float> sentinel(8, -17);
  Buffer<float> x(input), y(sentinel), a(std::vector<float>{1, 2, 3, 4}), b(input);
  const Tensor src(x.data(), {2, 3}, DataType::kFloat32, context.device);
  const Tensor out(y.data(), {2, 3}, DataType::kFloat32, context.device, {4, 1});
  const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
  using GemmContract = contracts::Gemm;
  const GemmContract::Args gemm_args{
      Tensor(a.data(), {2, 2}, DataType::kFloat32, context.device),
      Tensor(b.data(), {2, 3}, DataType::kFloat32, context.device), src};
  std::optional<sdk::Plan<GemmContract>> gemm;
  if (include_gemm) {
    const Policy native{std::string("pilot.metax.gemm.0:") + GemmContract::hash};
    gemm.emplace(registry.prepare<GemmContract>(context, gemm_args, {}, native));
  }
#else
  require(!include_gemm, "mixed GEMM Graph requires the GEMM extension SDK");
#endif
  auto plan = registry.prepare<Contract>(context, {src, out}, {0});
  require(!plan.capture_safe(), "experimental graph probe must preserve provider policy");
  const auto submit = [&] {
#if INFINIOPS_ENABLE_LM_COMPAT
    if (gemm)
      gemm->run(context, gemm_args);
#endif
    plan.run(context, {src, out});
  };
  submit();
  check(mcStreamSynchronize(stream));
  y.upload(sentinel);

  mcGraph_t captured{};
  check(mcStreamBeginCapture(stream, mcStreamCaptureModeRelaxed));
  try {
    check(mcMemsetAsync(y.data(), 0, sentinel.size() * sizeof(float), stream));
    submit();
  } catch (...) {
    mcStreamEndCapture(stream, &captured);
    if (captured)
      mcGraphDestroy(captured);
    throw;
  }
  check(mcStreamEndCapture(stream, &captured));
  const std::unique_ptr<std::remove_pointer_t<mcGraph_t>, decltype(&mcGraphDestroy)>
      graph(captured, mcGraphDestroy);
  require(y.download() == sentinel, "capture executed graph writes early");
  std::size_t nodes{};
  check(mcGraphGetNodes(graph.get(), nullptr, &nodes));
  require(nodes >= (include_gemm ? 3u : 2u), "graph did not capture all planned operations");
  mcGraphExec_t compiled{};
  check(mcGraphInstantiate(&compiled, graph.get(), nullptr, nullptr, 0));
  const std::unique_ptr<std::remove_pointer_t<mcGraphExec_t>, decltype(&mcGraphExecDestroy)>
      executable(compiled, mcGraphExecDestroy);
  for (const float sign : {1.f, -1.f}) {
    auto values = input;
    for (float &value : values)
      value *= sign;
    (include_gemm ? b : x).upload(values);
    y.upload(sentinel);
    check(mcGraphLaunch(executable.get(), stream));
    check(mcStreamSynchronize(stream));
    const std::vector<float> expected = include_gemm
        ? std::vector<float>{9 * sign, 12 * sign, 15 * sign, 0, 0, 26 * sign, 33 * sign, 0}
        : std::vector<float>{values[0], values[1], values[2], 0, 0, values[4], values[5], 0};
    require(y.download() == expected, "graph replay changed Triu values or padding");
  }
  std::cout << "Triu experimental MACA Graph PASS nodes=" << nodes << " replays=2"
            << " vendor_gemm=" << include_gemm << '\n';
}
} // namespace

int main(int argc, char **argv) {
  try {
    const std::string_view mode = argc == 4 ? argv[3] : "";
    const bool mixed_graph = mode == "--probe-gemm-graph";
    const bool graph = mode == "--probe-graph" || mixed_graph;
    require(argc == 3 || graph, "usage: consumer DEVICE_ORDINAL EXPECTED_PCI_BDF [--probe-graph|--probe-gemm-graph]");
    const auto ordinal = std::stoi(argv[1]);
    check(mcSetDevice(ordinal));
    char bdf[32]{};
    check(mcDeviceGetPCIBusId(bdf, sizeof(bdf), ordinal));
    require(std::string_view(bdf) == argv[2], "unexpected MetaX device identity");
    Stream stream;
    Context context(Device(Device::Type::kMetax, ordinal));
    context.stream = stream.value;
#include "triu_cases.inc"
#include "tril_cases.inc"
    bf16_alias(context);
    reject_foreign_stream(context);
#if INFINIOPS_ENABLE_LM_COMPAT
    std::cout << "Triu/Tril public cases, legacy and typed rebind, BF16 bits, and stream ownership PASS\n";
#else
    std::cout << "Triu/Tril public cases, typed rebind, BF16 bits, and stream ownership PASS\n";
#endif
    if (graph)
      probe_graph(context, mixed_graph);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
