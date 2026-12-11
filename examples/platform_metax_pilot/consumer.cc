#include "cases.h"
#include <mcr/mc_runtime.h>
#ifdef PILOT_OLD_REFERENCE
#include "native/cuda/metax/ops/add/kernel.h"
#include "native/cuda/metax/ops/gemm/mcblas.h"
#include "native/cuda/metax/ops/rms_norm/kernel.h"
#else
#include <infini/ops.h>
#include <infini/ops/contracts/rms_norm.h>
#include <infini/ops/functional.h>
#endif
#include <cmath>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing;
constexpr int device_index = 7;
void check(mcError_t result) {
  if (result != mcSuccess)
    throw std::runtime_error(mcGetErrorString(result));
}
struct Stream {
  mcStream_t value{};
  Stream() { check(mcStreamCreateWithFlags(&value, mcStreamNonBlocking)); }
  ~Stream() { mcStreamDestroy(value); }
};
struct Buffer {
  void *value{};
  std::size_t count;
  explicit Buffer(const std::vector<float> &data) : count(data.size()) {
    rms_require(count != 0, "fixture needs retained guard storage");
    check(mcMalloc(&value, count * sizeof(float)));
    put(data);
  }
  ~Buffer() { mcFree(value); }
  Buffer(const Buffer &) = delete;
  void put(const std::vector<float> &data) {
    rms_require(data.size() == count, "buffer size");
    check(mcMemcpy(value, data.data(), count * sizeof(float),
                   mcMemcpyHostToDevice));
  }
  std::vector<float> get() const {
    std::vector<float> data(count);
    check(mcMemcpy(data.data(), value, count * sizeof(float),
                   mcMemcpyDeviceToHost));
    return data;
  }
};
Tensor tensor(Buffer &buffer, Tensor::Shape shape,
              Tensor::Strides strides = {}) {
  if (strides.empty())
    strides = rms_contiguous(shape);
  return Tensor(buffer.value, std::move(shape), DataType::kFloat32,
                Device(Device::Type::kMetax, device_index), std::move(strides));
}
void equal(const std::vector<float> &actual,
           const std::vector<float> &expected) {
  rms_require(actual.size() == expected.size(), "size mismatch");
  for (std::size_t i = 0; i < actual.size(); ++i)
    rms_require(std::isfinite(actual[i]) &&
                    std::abs(actual[i] - expected[i]) < 1e-4f,
                "independent golden mismatch");
}
void dump(const std::string &root, const std::string &name,
          const std::vector<float> &data) {
  std::ofstream f(root + "/" + name + ".bin", std::ios::binary);
  f.write(reinterpret_cast<const char *>(data.data()),
          data.size() * sizeof(float));
  if (!f)
    throw std::runtime_error("dump failed");
}
template <class Key, class... Args> auto make(const Args &...args) {
#ifdef PILOT_OLD_REFERENCE
  return std::unique_ptr<Key>(new Operator<Key, Device::Type::kMetax>(args...));
#else
  Config config;
  config.set_implementation_index(0);
  return Key::Make(config, args...);
#endif
}
template <class Op>
void original_graph_policy(Op &op, const std::function<void()> &replay) {
  rms_require(!op.capture_safe(), "legacy capture bool must remain false");
  // Explicit caller policy: host replay is allowed, device-only is rejected.
  bool rejected = false;
  try {
    if (!op.capture_safe())
      throw std::runtime_error("pilot requires device graph");
  } catch (const std::runtime_error &e) {
    rejected = std::string(e.what()) == "pilot requires device graph";
  }
  rms_require(rejected, "device-only policy must reject legacy declaration");
  replay();
}

// Deliberately separate from capture_safe(): this is an opt-in MACA experiment,
// not a change to the public policy or a claim that all MetaX operators
// capture.
void experimental_graph(Stream &stream, Buffer &output,
                        const std::vector<float> &initial,
                        const std::function<void()> &execute,
                        const std::function<void()> &verify,
                        const std::string &name) {
  output.put(initial);
  mcGraph_t graph{};
  mcGraphExec_t executable{};
  check(mcStreamBeginCapture(stream.value, mcStreamCaptureModeRelaxed));
  try {
    execute();
  } catch (...) {
    mcStreamEndCapture(stream.value, &graph);
    if (graph)
      mcGraphDestroy(graph);
    throw;
  }
  check(mcStreamEndCapture(stream.value, &graph));
  try {
    std::size_t nodes = 0;
    check(mcGraphGetNodes(graph, nullptr, &nodes));
    rms_require(nodes > 0, "native graph contains no work");
    rms_exact(output.get(), initial, "capture must not execute early");
    check(mcGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    for (int replay = 0; replay < 2; ++replay) {
      output.put(initial);
      check(mcGraphLaunch(executable, stream.value));
      check(mcStreamSynchronize(stream.value));
      verify();
    }
    std::cout << "EXPERIMENT native_graph " << name << " nodes=" << nodes
              << " replays=2 legacy_declaration_unchanged=false PASS\n";
  } catch (...) {
    if (executable)
      mcGraphExecDestroy(executable);
    mcGraphDestroy(graph);
    throw;
  }
  check(mcGraphExecDestroy(executable));
  check(mcGraphDestroy(graph));
}
} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2)
      throw std::runtime_error("usage: metax_pilot EXISTING_DUMP_DIRECTORY");
    check(mcSetDevice(device_index));
    Stream stream;
    std::size_t cases = 0;
#ifndef PILOT_OLD_REFERENCE
    std::size_t legacy_calls = 0, modern_cases = 0;
    Handle handle;
    handle.set_stream(stream.value);
    Config slot_zero;
    slot_zero.set_implementation_index(0);
#endif
    {
      Buffer a({1, -2, 3}), b({4, 5, -6}), out({-99, -99, -99});
      auto av = tensor(a, {3}), bv = tensor(b, {3}), ov = tensor(out, {3});
      auto op = make<Add>(av, bv, 2.0, ov);
      op->set_stream(stream.value);
      original_graph_policy(*op, [&] { (*op)(av, bv, 2.0, ov); });
      check(mcStreamSynchronize(stream.value));
      equal(out.get(), {9, 8, -9});
      dump(argv[1], "add", out.get());
#ifndef PILOT_OLD_REFERENCE
      rms_require(
          Add::DefaultConfig(Device::Type::kMetax).implementation_index() == 0,
          "MetaX Add default slot");
      rms_require(Add::CanMake(slot_zero, av, bv, 2.0, ov),
                  "global Add CanMake");
      out.put({-99, -99, -99});
      Add::Call(handle, slot_zero, av, bv, 2.0, ov);
      check(mcStreamSynchronize(stream.value));
      equal(out.get(), {9, 8, -9});
      dump(argv[1], "add-call", out.get());
      ++legacy_calls;
#endif
      ++cases;
    }
    for (const auto &item : shared_cases()) {
      const auto &f = item.data;
      Buffer input(f.input), weight(f.weight), output(f.initial);
      auto x = tensor(input, f.input_shape, f.input_strides);
      auto w = tensor(weight, f.weight_shape, f.weight_strides);
      auto y = tensor(output, f.output_shape, f.output_strides);
      const RmsNormLayout il{f.input_shape, Tensor::Strides(x.strides())};
      const RmsNormLayout ol{f.output_shape, Tensor::Strides(y.strides())};
      const auto oracle =
          rms_reference(f.input, f.weight, f.initial, il, ol, item.eps);
      rms_check_output(f.expected, oracle, ol, "shared literal golden");
      auto op = make<RmsNorm>(x, w, item.eps, y);
      op->set_stream(stream.value);
      original_graph_policy(*op, [&] { (*op)(x, w, item.eps, y); });
      check(mcStreamSynchronize(stream.value));
      rms_check_output(output.get(), oracle, ol, "fixed MetaX RMS");
      rms_exact(input.get(), f.input, "immutable input");
      rms_exact(weight.get(), f.weight, "immutable weight");
      dump(argv[1], std::string("rms-") + item.name, output.get());
      output.put(f.initial);
      (*op)(x, w, y);
      check(mcStreamSynchronize(stream.value));
      rms_check_output(output.get(), oracle, ol, "full to short RMS");
      experimental_graph(
          stream, output, f.initial, [&] { (*op)(x, w, y); },
          [&] {
            rms_check_output(output.get(), oracle, ol, "legacy MACA graph");
          },
          std::string("legacy-") + item.name);
      dump(argv[1], std::string("graph-rms-") + item.name, output.get());
#ifndef PILOT_OLD_REFERENCE
      rms_require(
          RmsNorm::DefaultConfig(Device::Type::kMetax).implementation_index() ==
              0,
          "MetaX RMS default slot");
      rms_require(RmsNorm::CanMake(slot_zero, x, w, item.eps, y),
                  "global RMS CanMake");
      output.put(f.initial);
      RmsNorm::Call(handle, slot_zero, x, w, item.eps, y);
      check(mcStreamSynchronize(stream.value));
      rms_check_output(output.get(), oracle, ol, "global RMS Call");
      dump(argv[1], std::string("call-rms-") + item.name, output.get());
      ++legacy_calls;
      using Contract = contracts::RmsNorm;
      const auto &registry = sdk::global_registry();
      Context context(Device(Device::Type::kMetax, device_index));
      context.stream = stream.value;
      const Policy policy{std::string("pilot.metax.rms_norm.0:") +
                          Contract::hash};
      const auto ids = registry.provider_ids<Contract>(Device::Type::kMetax);
      rms_require(ids.size() == 1 && ids.front() == policy.provider_id,
                  "one registered MetaX canonical view");
      rms_require(bool(registry.can_prepare<Contract>(context, {x, w, y},
                                                      {item.eps}, policy)),
                  "canonical explicit domain query");
      output.put(f.initial);
      functional::rms_norm(context, x, w, y, {item.eps});
      check(mcStreamSynchronize(stream.value));
      rms_check_output(output.get(), oracle, ol, "canonical functional");
      dump(argv[1], std::string("functional-rms-") + item.name, output.get());
      auto plan =
          registry.prepare<Contract>(context, {x, w, y}, {item.eps}, policy);
      rms_require(plan.provider_id() == policy.provider_id &&
                      !plan.capture_safe(),
                  "canonical identity and original capture declaration");
      output.put(f.initial);
      original_graph_policy(plan, [&] { plan.run(context, {x, w, y}); });
      check(mcStreamSynchronize(stream.value));
      rms_check_output(output.get(), oracle, ol, "canonical prepared");
      dump(argv[1], std::string("prepared-rms-") + item.name, output.get());
      experimental_graph(
          stream, output, f.initial, [&] { plan.run(context, {x, w, y}); },
          [&] {
            rms_check_output(output.get(), oracle, ol, "canonical MACA graph");
          },
          std::string("canonical-") + item.name);
      dump(argv[1], std::string("modern-graph-rms-") + item.name, output.get());
      ++modern_cases;
#endif
      std::cout << "CASE RMS " << item.name << " PASS\n";
      ++cases;
    }
    {
      Buffer a({1, 2, 3, 4}), b({5, 6, 7, 8}), out({-99, -99, -99, -99});
      auto av = tensor(a, {2, 2}), bv = tensor(b, {2, 2}),
           ov = tensor(out, {2, 2});
      auto op = make<Gemm>(av, bv, ov);
      Config config;
      op->set_config(config);
      op->set_stream(stream.value);
      original_graph_policy(*op, [&] { (*op)(av, bv, ov); });
      check(mcStreamSynchronize(stream.value));
      equal(out.get(), {19, 22, 43, 50});
      dump(argv[1], "gemm", out.get());
#ifndef PILOT_OLD_REFERENCE
      rms_require(Gemm::CanMake(slot_zero, av, bv, ov), "global Gemm CanMake");
      out.put({-99, -99, -99, -99});
      Gemm::Call(handle, slot_zero, av, bv, ov);
      check(mcStreamSynchronize(stream.value));
      equal(out.get(), {19, 22, 43, 50});
      dump(argv[1], "gemm-call", out.get());
      ++legacy_calls;
#endif
      ++cases;
    }
    rms_require(cases == 6, "fixed pilot case count");
#ifndef PILOT_OLD_REFERENCE
    rms_require(legacy_calls == 6 && modern_cases == 4,
                "installed consumer counts");
    {
      Buffer input({1, 2, 3, 4}), weight({1, 1}), output({-99, -99, -99, -99});
      const Device device(Device::Type::kMetax, device_index);
      Context context(device);
      context.stream = stream.value;
      const auto &registry = sdk::global_registry();
      const Policy policy{std::string("pilot.metax.rms_norm.0:") +
                          contracts::RmsNorm::hash};
      for (auto dtype : {DataType::kFloat16, DataType::kFloat64}) {
        const Tensor x(input.value, {2, 2}, dtype, device),
            w(weight.value, {2}, dtype, device),
            y(output.value, {2, 2}, dtype, device);
        const auto support = registry.can_prepare<contracts::RmsNorm>(
            context, {x, w, y}, {.25f}, policy);
        rms_require(!support && support.reason ==
                                    "MetaX pilot canonical domain is float32",
                    "explicit unsupported dtype");
      }
      const Tensor x(input.value, {0, 2}, DataType::kFloat32, device),
          w(weight.value, {2}, DataType::kFloat32, device),
          y(output.value, {0, 2}, DataType::kFloat32, device);
      const auto support = registry.can_prepare<contracts::RmsNorm>(
          context, {x, w, y}, {.25f}, policy);
      rms_require(
          !support &&
              support.reason ==
                  "fixed MetaX launcher empty-row domain is not qualified",
          "explicit empty-domain rejection");
      rms_exact(output.get(), {-99, -99, -99, -99}, "query-only no write");
    }
    std::cout << "PASS installed_global_legacy_calls=6 "
                 "canonical_shared_cases=4 query_rejections=3\n";
#endif
    std::cout << "PASS cases=6 physical_device=7 legacy_capture_safe=false "
                 "host_replay=6 device_only_rejections=6\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
  }
}
