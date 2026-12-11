// Compile this identical source against both fixed old and candidate SDKs.
// Device outputs may be dumped for exact same-path old/new comparison. The
// independent scalar oracle uses original tolerances, never CPU/GPU bit
// equality.
#include <infini/ops.h>
#include <infini/ops/testing/rms_norm_suite.h>
#ifdef INFINIOPS_TEST_CUDA
#include <cuda_runtime_api.h>
#endif

#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing;
using Half = infini::rt::Float16;
using BFloat = infini::rt::BFloat16;
#ifdef INFINIOPS_TEST_CUDA
void checked(cudaError_t result, const char *operation) {
  if (result != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(result));
}
#endif
struct Environment {
  bool gpu;
  Device device;
  void *stream = nullptr, *other_stream = nullptr;
  int first = 1, second = 2;
  Environment(bool cuda, int index)
      : gpu(cuda),
        device(cuda ? Device::Type::kNvidia : Device::Type::kCpu, index) {
#ifdef INFINIOPS_TEST_CUDA
    if (gpu) {
      checked(cudaSetDevice(index), "select device");
      cudaStream_t a{}, b{};
      checked(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking), "stream");
      checked(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking), "stream");
      stream = a;
      other_stream = b;
      return;
    }
#endif
    rms_require(!gpu, "GPU requested from CPU-only matrix");
    stream = &first;
    other_stream = &second;
  }
  ~Environment() {
#ifdef INFINIOPS_TEST_CUDA
    if (gpu) {
      cudaStreamDestroy(static_cast<cudaStream_t>(other_stream));
      cudaStreamDestroy(static_cast<cudaStream_t>(stream));
    }
#endif
  }
  void sync(void *which = nullptr) const {
#ifdef INFINIOPS_TEST_CUDA
    if (gpu) {
      checked(cudaGetLastError(), "kernel launch");
      checked(cudaStreamSynchronize(
                  static_cast<cudaStream_t>(which ? which : stream)),
              "stream synchronize");
    }
#else
    (void)which;
#endif
  }
  Handle handle() const {
    Handle h;
    h.set_stream(stream);
    return h;
  }
};
template <class T> struct Type;
#define RMS_TYPE(cpp, code, label)                                             \
  template <> struct Type<cpp> {                                               \
    static constexpr DataType dtype = DataType::code;                          \
    static constexpr const char *name = label;                                 \
  }
RMS_TYPE(float, kFloat32, "f32");
RMS_TYPE(double, kFloat64, "f64");
RMS_TYPE(Half, kFloat16, "f16");
RMS_TYPE(BFloat, kBFloat16, "bf16");
#undef RMS_TYPE
template <class T> struct Buffer {
  Environment &env;
  std::vector<T> host;
  void *allocated = nullptr;
  Buffer(Environment &e, const std::vector<T> &data)
      : env(e), host(data.size()) {
    rms_require(!data.empty(), "fixture must retain guard allocation");
#ifdef INFINIOPS_TEST_CUDA
    if (env.gpu)
      checked(cudaMalloc(&allocated, data.size() * sizeof(T)), "allocate");
#endif
    upload(data);
  }
  ~Buffer() {
#ifdef INFINIOPS_TEST_CUDA
    if (allocated)
      cudaFree(allocated);
#endif
  }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  void *data() const {
    return env.gpu ? allocated : const_cast<T *>(host.data());
  }
  void upload(const std::vector<T> &data) {
    rms_require(data.size() == host.size(), "upload cardinality");
    host = data;
#ifdef INFINIOPS_TEST_CUDA
    if (env.gpu) {
      checked(cudaMemcpyAsync(allocated, host.data(), host.size() * sizeof(T),
                              cudaMemcpyHostToDevice,
                              static_cast<cudaStream_t>(env.stream)),
              "upload");
      env.sync();
    }
#endif
  }
  std::vector<T> download() const {
    env.sync();
    auto values = host;
#ifdef INFINIOPS_TEST_CUDA
    if (env.gpu) {
      checked(cudaMemcpyAsync(values.data(), allocated, host.size() * sizeof(T),
                              cudaMemcpyDeviceToHost,
                              static_cast<cudaStream_t>(env.stream)),
              "download");
      env.sync();
    }
#endif
    return values;
  }
  Tensor view(const RmsNormLayout &layout) const {
    return Tensor(static_cast<T *>(data()) + layout.offset, layout.shape,
                  Type<T>::dtype, env.device, layout.strides);
  }
  Tensor weight(std::size_t width) const {
    return Tensor(data(), {width}, Type<T>::dtype, env.device);
  }
};
struct Suite {
  std::set<std::string> names, observations;
  std::string dump;
  template <class F> void run(const std::string &name, F function) {
    rms_require(names.insert(name).second, "duplicate case " + name);
    try {
      function();
      std::cout << "PASS " << name << '\n';
    } catch (const std::exception &e) {
      throw std::runtime_error(name + ": " + e.what());
    }
  }
  template <class T>
  void record(const std::string &name, const std::vector<T> &values) {
    rms_require(observations.insert(name).second, "duplicate observation");
    if (dump.empty())
      return;
    std::string filename = name;
    std::replace(filename.begin(), filename.end(), '/', '_');
    filename += ".bin";
    std::ofstream file(dump + "/" + filename, std::ios::binary);
    rms_require(static_cast<bool>(file), "cannot open dump " + filename);
    file.write(reinterpret_cast<const char *>(values.data()),
               values.size() * sizeof(T));
    file.close();
    rms_require(static_cast<bool>(file), "cannot write dump " + filename);
    std::cout << "OBSERVATION " << filename
              << " bytes=" << values.size() * sizeof(T) << '\n';
  }
};
struct Fixture {
  std::string name;
  RmsNormLayout input, output;
  float eps = .25f;
  bool alias = false, zero = false;
};
std::vector<Fixture> fixtures() {
  std::vector<Fixture> result;
  auto contiguous = [&](const char *name, Tensor::Shape shape, float eps = .25f,
                        bool zero = false) {
    RmsNormLayout layout{shape, rms_contiguous(shape), 2};
    result.push_back({name, layout, layout, eps, false, zero});
  };
  contiguous("two_dimensional", {2, 3});
  contiguous("epsilon_zero", {2, 5}, 0.f);
  contiguous("zero_input", {2, 3}, 1e-5f, true);
  contiguous("single_feature", {3, 1});
  contiguous("width64", {2, 64}, 1e-6f);
  contiguous("width128", {2, 128}, 1e-5f);
  contiguous("width2048", {2, 2048});
  contiguous("three_dimensional", {2, 3, 7});
  result.push_back(
      {"padded_rows", {{2, 2, 5}, {19, 7, 1}, 2}, {{2, 2, 5}, {23, 9, 1}, 3}});
  result.push_back({"transposed_rows",
                    {{2, 3, 5}, {7, 19, 1}, 2},
                    {{2, 3, 5}, {9, 23, 1}, 3}});
  result.push_back({"exact_input_alias",
                    {{2, 2, 7}, {20, 9, 1}, 2},
                    {{2, 2, 7}, {20, 9, 1}, 2},
                    .25f,
                    true});
  contiguous("empty_batch", {0, 7});
  return result;
}
template <class T>
std::vector<T> input_data(const Fixture &fixture, int variant = 0) {
  std::vector<T> data(rms_storage_size(fixture.input), rms_number<T>(-37));
  std::size_t ordinal = 0;
  for (auto row : rms_row_offsets(fixture.input))
    for (std::size_t col = 0; col < fixture.input.shape.back(); ++col) {
      const int signed_value =
          static_cast<int>((ordinal * 7 + variant) % 29) - 14;
      data[row + col] = rms_number<T>(fixture.zero ? 0 : signed_value / 8.0L);
      ++ordinal;
    }
  return data;
}
template <class W> std::vector<W> weight_data(std::size_t width) {
  std::vector<W> data(width + 3, rms_number<W>(-39));
  for (std::size_t i = 0; i < width; ++i)
    data[i] = rms_number<W>((static_cast<int>(i % 9) - 4) / 4.0L);
  return data;
}
template <class T> std::vector<T> initial_data(const Fixture &fixture) {
  std::vector<T> data(rms_storage_size(fixture.output), rms_number<T>(-43));
  for (auto row : rms_row_offsets(fixture.output))
    for (std::size_t col = 0; col < fixture.output.shape.back(); ++col)
      data[row + col] = rms_number<T>(std::numeric_limits<float>::quiet_NaN());
  return data;
}
template <class T, class W> void pair_cases(Environment &env, Suite &suite) {
  const auto cfg = RmsNorm::DefaultConfig(env.device.type());
  rms_require(cfg.implementation_index() == 0, "RMS original slot changed");
  const auto handle = env.handle();
  const std::string prefix =
      std::string(Type<T>::name) + "_weight_" + Type<W>::name;
  for (const auto &fixture : fixtures()) {
    const std::string name = prefix + "/" + fixture.name;
    suite.run(name, [&] {
      const auto input = input_data<T>(fixture);
      const auto weight = weight_data<W>(fixture.input.shape.back());
      const auto initial = fixture.alias ? input : initial_data<T>(fixture);
      Buffer<T> x(env, input), output(env, initial);
      Buffer<W> w(env, weight);
      auto out =
          fixture.alias ? x.view(fixture.output) : output.view(fixture.output);
      const auto in = x.view(fixture.input),
                 weights = w.weight(fixture.input.shape.back());
      rms_require(RmsNorm::CanMake(cfg, in, weights, fixture.eps, out) &&
                      RmsNorm::CanMake(cfg, in, weights, out),
                  "original legal case cannot prepare");
      auto reset = [&] {
        x.upload(input);
        w.upload(weight);
        output.upload(initial);
      };
      auto check = [&](float eps, const std::string &mode) {
        const auto expected = rms_reference(input, weight, initial,
                                            fixture.input, fixture.output, eps);
        const auto actual = fixture.alias ? x.download() : output.download();
        rms_check_output(actual, expected, fixture.output, mode);
        if (!fixture.alias)
          rms_exact(x.download(), input, "read-only input");
        rms_exact(w.download(), weight, "read-only weight");
        suite.record(name + "/" + mode, actual);
      };
      reset();
      RmsNorm::Call(handle, cfg, in, weights, fixture.eps, out);
      check(fixture.eps, "call_full");
      reset();
      RmsNorm::Call(handle, cfg, in, weights, out);
      check(1e-6f, "call_short");
      for (bool prepare_full : {false, true}) {
        auto plan = prepare_full
                        ? RmsNorm::Make(cfg, in, weights, fixture.eps, out)
                        : RmsNorm::Make(cfg, in, weights, out);
        rms_require(plan->workspace_size_in_bytes() == 0,
                    "RMS original zero-workspace protocol changed");
        reset();
        (*plan)(handle, in, weights, .5f, out);
        check(.5f, prepare_full ? "full_to_full_live_eps"
                                : "short_to_full_live_eps");
        reset();
        const Operator<RmsNorm> &constant = *plan;
        constant(in, weights, out);
        check(prepare_full ? fixture.eps : 1e-6f,
              prepare_full ? "full_to_short_ctor_eps"
                           : "short_to_short_default_eps");
      }
    });
  }
  suite.run(prefix + "/destroy_prepare_views_and_address_rebind", [&] {
    const Fixture f{
        "rebind", {{2, 2, 5}, {19, 7, 1}, 2}, {{2, 2, 5}, {23, 9, 1}, 3}};
    const auto first = input_data<T>(f), second = input_data<T>(f, 5);
    const auto weights = weight_data<W>(5), initial = initial_data<T>(f);
    auto oldx = std::make_unique<Buffer<T>>(env, first);
    auto oldw = std::make_unique<Buffer<W>>(env, weights);
    auto oldout = std::make_unique<Buffer<T>>(env, initial);
    auto plan = RmsNorm::Make(cfg, oldx->view(f.input), oldw->weight(5), .25f,
                              oldout->view(f.output));
    Buffer<T> x(env, second), out(env, initial);
    Buffer<W> w(env, weights);
    rms_require(x.data() != oldx->data() && w.data() != oldw->data() &&
                    out.data() != oldout->data(),
                "rebind storage accidentally identical");
    oldx.reset();
    oldw.reset();
    oldout.reset();
    std::vector<Tensor::Shape> disturb(100, Tensor::Shape(12, 99));
    (*plan)(handle, x.view(f.input), w.weight(5), .5f, out.view(f.output));
    auto expected =
        rms_reference(second, weights, initial, f.input, f.output, .5f);
    rms_check_output(out.download(), expected, f.output, "live rebound data");
    rms_exact(x.download(), second, "rebound input");
    rms_exact(w.download(), weights, "rebound weight");
    suite.record(prefix + "/address_rebind", out.download());
  });
}
struct CloneState {
  int clones = 0, allocations = 0;
};
struct TestHandle final : Handle {
  std::shared_ptr<CloneState> state = std::make_shared<CloneState>();
  std::shared_ptr<int> owner = std::make_shared<int>(7);
  std::unique_ptr<Handle> Clone() const override {
    ++state->clones;
    return std::make_unique<TestHandle>(*this);
  }
  WorkspaceLease acquire_workspace(std::size_t) const override {
    ++state->allocations;
    throw std::runtime_error("RMS zero-workspace path called allocator");
  }
};
void resource_case(Environment &env, Suite &suite) {
  suite.run("resources_handle_lifetime_and_stream", [&] {
    const auto cfg = RmsNorm::DefaultConfig(env.device.type());
    const Fixture f{"resource", {{2, 3}, {3, 1}, 2}, {{2, 3}, {3, 1}, 2}};
    const auto input = input_data<float>(f), weights = weight_data<float>(3),
               initial = initial_data<float>(f);
    Buffer<float> x(env, input), w(env, weights), out(env, initial);
    auto plan = RmsNorm::Make(cfg, x.view(f.input), w.weight(3), .25f,
                              out.view(f.output));
    std::weak_ptr<int> owner;
    std::shared_ptr<CloneState> state;
    {
      TestHandle h;
      owner = h.owner;
      state = h.state;
      h.set_stream(env.stream);
      h.set_workspace(out.data());
      h.set_workspace_size_in_bytes(0);
      (*plan)(static_cast<const Handle &>(h), x.view(f.input), w.weight(3),
              .25f, out.view(f.output));
      env.sync();
    }
    rms_require(!owner.expired() && owner.use_count() == 1 &&
                    state->clones == 1 && state->allocations == 0,
                "RMS prepared Handle clone/lifetime changed");
    plan->set_stream(env.other_stream);
    const Operator<RmsNorm> &constant = *plan;
    constant(x.view(f.input), w.weight(3), out.view(f.output));
    env.sync(env.other_stream);
    rms_check_output(
        out.download(),
        rms_reference(input, weights, initial, f.input, f.output, .25f),
        f.output, "constant after stream rebinding");
    suite.record("resources_stream_rebind", out.download());
    plan.reset();
    rms_require(owner.expired(), "RMS plan destruction leaked Handle owner");
  });
  suite.run("prepared_graph_or_cpu_replay", [&] {
    const auto cfg = RmsNorm::DefaultConfig(env.device.type());
    const Fixture f{"capture", {{2, 3}, {3, 1}, 2}, {{2, 3}, {3, 1}, 2}};
    const auto first = input_data<float>(f), second = input_data<float>(f, 4),
               weights = weight_data<float>(3),
               initial = initial_data<float>(f);
    Buffer<float> x(env, first), w(env, weights), out(env, initial);
    auto plan = RmsNorm::Make(cfg, x.view(f.input), w.weight(3), .25f,
                              out.view(f.output));
    plan->set_stream(env.stream);
#ifdef INFINIOPS_TEST_CUDA
    if (env.gpu) {
      rms_require(plan->capture_safe(),
                  "original RMS capture capability changed");
      cudaGraph_t graph{};
      cudaGraphExec_t executable{};
      checked(cudaStreamBeginCapture(static_cast<cudaStream_t>(env.stream),
                                     cudaStreamCaptureModeThreadLocal),
              "begin capture");
      (*plan)(x.view(f.input), w.weight(3), out.view(f.output));
      checked(
          cudaStreamEndCapture(static_cast<cudaStream_t>(env.stream), &graph),
          "end capture");
      std::size_t nodes = 0;
      checked(cudaGraphGetNodes(graph, nullptr, &nodes), "graph nodes");
      rms_require(nodes == 1,
                  "prepared RMS did not capture exactly one kernel");
      checked(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
              "instantiate graph");
      for (int iteration = 0; iteration != 2; ++iteration) {
        const auto &input = iteration ? second : first;
        x.upload(input);
        out.upload(initial);
        checked(
            cudaGraphLaunch(executable, static_cast<cudaStream_t>(env.stream)),
            "graph replay");
        rms_check_output(
            out.download(),
            rms_reference(input, weights, initial, f.input, f.output, .25f),
            f.output, "graph live input");
        suite.record("graph_replay_" + std::to_string(iteration),
                     out.download());
      }
      cudaGraphExecDestroy(executable);
      cudaGraphDestroy(graph);
      return;
    }
#endif
    for (int iteration = 0; iteration != 2; ++iteration) {
      const auto &input = iteration ? second : first;
      x.upload(input);
      out.upload(initial);
      (*plan)(x.view(f.input), w.weight(3), out.view(f.output));
      rms_check_output(
          out.download(),
          rms_reference(input, weights, initial, f.input, f.output, .25f),
          f.output, "CPU prepared replay");
      suite.record("cpu_replay_" + std::to_string(iteration), out.download());
    }
  });
}
void checker_negative_cases(Suite &suite) {
  suite.run("public_checker_negative_controls", [&] {
    const RmsNormCase fixture{{1, -1}, {1, 2}, {17, 19}, {1, -2}, {1, 2},
                              {2},     {1, 2}, {},       {},      {}};
    int rejected = 0;
    for (int mode = 0; mode != 4; ++mode) {
      try {
        run_rms_norm_cpu_case(
            fixture, 0.f, [mode](Tensor in, Tensor, float, Tensor out) {
              auto *data = static_cast<float *>(out.data());
              if (mode == 0)
                return; // No computation must fail the NaN-poison check.
              data[0] = mode == 1 ? 0.f : 1.f;
              data[1] = -2.f;
              if (mode == 2)
                static_cast<float *>(in.data())[0] = 9.f;
              if (mode == 3)
                data[0] = std::numeric_limits<float>::infinity();
            });
      } catch (const std::runtime_error &) {
        ++rejected;
      }
    }
    rms_require(rejected == 4, "public checker accepted a negative control");
    run_rms_norm_cpu_case(fixture, 0.f, [](Tensor, Tensor, float, Tensor out) {
      auto *data = static_cast<float *>(out.data());
      data[0] = 1.f;
      data[1] = -2.f;
    });
  });
}
} // namespace

int main(int argc, char **argv) {
  try {
    rms_require(
        argc >= 2 && argc <= 4 &&
            (std::string(argv[1]) == "cpu" || std::string(argv[1]) == "gpu"),
        "usage: matrix cpu|gpu [logical_device=0] [existing_dump_dir]");
    const bool gpu = std::string(argv[1]) == "gpu";
    Environment env(gpu, argc > 2 ? std::stoi(argv[2]) : 0);
    Suite suite;
    if (argc > 3)
      suite.dump = argv[3];
    pair_cases<float, float>(env, suite);
    pair_cases<Half, Half>(env, suite);
    pair_cases<BFloat, BFloat>(env, suite);
    if (gpu) {
      pair_cases<float, Half>(env, suite);
      pair_cases<float, BFloat>(env, suite);
      pair_cases<Half, float>(env, suite);
      pair_cases<Half, BFloat>(env, suite);
      pair_cases<BFloat, float>(env, suite);
      pair_cases<BFloat, Half>(env, suite);
    } else {
      pair_cases<double, double>(env, suite);
    }
    resource_case(env, suite);
    checker_negative_cases(suite);
    const std::size_t expected_cases = (gpu ? 9 : 4) * 13 + 3;
    const std::size_t expected_observations = (gpu ? 9 : 4) * 73 + 3;
    rms_require(suite.names.size() == expected_cases &&
                    suite.observations.size() == expected_observations,
                "fixed matrix case/observation count changed");
    std::cout << "{\"status\":\"PASS\",\"device\":\"" << argv[1]
              << "\",\"cases\":" << suite.names.size()
              << ",\"observations\":" << suite.observations.size()
              << ",\"dtype_pairs\":" << (gpu ? 9 : 4)
              << ",\"performance_qualified\":false,\"full_domain_qualified\":"
                 "false}\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
  }
}
