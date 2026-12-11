// Same-source public API performance screen. No private kernel/core headers.
// Modern APIs are compiled only for the candidate; legacy binaries use exactly
// the same source/flags. This is not a release qualification benchmark.
#include <cuda_runtime_api.h>
#include <infini/ops.h>
#if INFINIOPS_BENCH_MODERN
#include <infini/ops/functional.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infini::ops;
namespace {
using Clock = std::chrono::steady_clock;
double ns(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::nano>(b - a).count();
}
void check(cudaError_t result, const char *where) {
  if (result != cudaSuccess)
    throw std::runtime_error(std::string(where) + ": " +
                             cudaGetErrorString(result));
}
struct Storage {
  void *data = nullptr;
  explicit Storage(std::size_t bytes) {
    check(cudaMalloc(&data, bytes), "allocate");
  }
  ~Storage() {
    if (data)
      cudaFree(data);
  }
  Storage(const Storage &) = delete;
};
struct Stream {
  cudaStream_t value = nullptr;
  Stream() {
    check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), "stream");
  }
  ~Stream() {
    if (value)
      cudaStreamDestroy(value);
  }
};
struct Options {
  bool gpu = false;
  bool smoke = false;
};
struct Fixture {
  std::size_t rows, width;
  const char *name;
  std::size_t cpu_count;
};

template <class Invoke, class Sync, class Verify, class Reset>
void measure(const Fixture &f, const char *device, const char *path,
             const char *completion, std::size_t count, std::size_t warmup,
             bool each, Invoke invoke, Sync sync, Verify verify, Reset reset) {
  sync();
  reset();
  const auto warm_start = Clock::now();
  for (std::size_t i = 0; i < warmup; ++i) {
    invoke();
    if (each)
      sync();
  }
  sync();
  const auto warmed = Clock::now();
  verify();
  reset();
  const auto start = Clock::now();
  for (std::size_t i = 0; i < count; ++i) {
    invoke();
    if (each)
      sync();
  }
  const auto submitted = Clock::now();
  sync();
  const auto completed = Clock::now();
  const auto checksum = verify();
  std::cout << "{\"kind\":\"measurement\",\"device\":\"" << device
            << "\",\"fixture\":\"" << f.name << "\",\"path\":\"" << path
            << "\",\"completion\":\"" << completion
            << "\",\"iterations\":" << count
            << ",\"warmup_iterations\":" << warmup
            << ",\"warmup_ns\":" << ns(warm_start, warmed)
            << ",\"host_loop_ns_per_op\":" << ns(start, submitted) / count
            << ",\"completed_ns_per_op\":" << ns(start, completed) / count
            << ",\"checksum\":" << checksum << ",\"output_verified\":true}\n";
}

// New native instances on every iteration, with process/runtime caches warm.
// Keep all instances alive until the clock stops: destruction is not hidden in
// "prepare". Reserved vector insertion is common to both API paths. Execute
// every retained plan afterwards to check that the prepared objects are usable.
template <class Factory, class Invoke, class Sync, class Verify, class Reset>
void measure_prepare(const Fixture &f, const char *device, std::size_t count,
                     Factory factory, Invoke invoke, Sync sync, Verify verify,
                     Reset reset) {
  sync();
  reset();
  const auto warm_start = Clock::now();
  for (std::size_t i = 0; i < 16; ++i) {
    auto plan = factory();
    invoke(plan);
  }
  sync();
  const auto warmed = Clock::now();
  verify();
  using Plan = decltype(factory());
  std::vector<Plan> plans;
  plans.reserve(count);
  const auto start = Clock::now();
  for (std::size_t i = 0; i < count; ++i)
    plans.push_back(factory());
  const auto prepared = Clock::now();
  reset();
  for (auto &plan : plans)
    invoke(plan);
  sync();
  const auto checksum = verify();
  const auto destroy_start = Clock::now();
  plans.clear();
  const auto destroyed = Clock::now();
  std::cout << "{\"kind\":\"measurement\",\"device\":\"" << device
            << "\",\"fixture\":\"" << f.name
            << "\",\"path\":\"prepare\",\"completion\":\"host_prepare\","
               "\"iterations\":"
            << count << ",\"warmup_iterations\":16,\"warmup_ns\":"
            << ns(warm_start, warmed)
            << ",\"host_loop_ns_per_op\":" << ns(start, prepared) / count
            << ",\"completed_ns_per_op\":" << ns(start, prepared) / count
            << ",\"destroy_ns_per_op\":" << ns(destroy_start, destroyed) / count
            << ",\"checksum\":" << checksum << ",\"output_verified\":true}\n";
}

void bench(const Fixture &f, const Options &options) {
  const auto begin = Clock::now();
  constexpr float eps = .25f;
  const auto elements = f.rows * f.width;
  std::vector<float> input(elements), weight(f.width), output(elements, -999);
  std::vector<long double> expected(elements);
  for (std::size_t i = 0; i < elements; ++i)
    input[i] = (int((i * 7) % 29) - 14) / 8.f;
  for (std::size_t i = 0; i < f.width; ++i)
    weight[i] = (int(i % 9) - 4) / 4.f;
  for (std::size_t row = 0; row < f.rows; ++row) {
    long double ss = 0;
    for (std::size_t col = 0; col < f.width; ++col) {
      const long double x = input[row * f.width + col];
      ss += x * x;
    }
    const long double denom = std::sqrt(ss / f.width + eps);
    for (std::size_t col = 0; col < f.width; ++col)
      expected[row * f.width + col] =
          input[row * f.width + col] / denom * weight[col];
  }
  std::unique_ptr<Storage> gi, gw, go;
  std::unique_ptr<Stream> stream;
  if (options.gpu) {
    check(cudaSetDevice(0), "logical device");
    stream = std::make_unique<Stream>();
    gi = std::make_unique<Storage>(elements * sizeof(float));
    gw = std::make_unique<Storage>(f.width * sizeof(float));
    go = std::make_unique<Storage>(elements * sizeof(float));
    check(cudaMemcpyAsync(gi->data, input.data(), elements * sizeof(float),
                          cudaMemcpyHostToDevice, stream->value),
          "input upload");
    check(cudaMemcpyAsync(gw->data, weight.data(), f.width * sizeof(float),
                          cudaMemcpyHostToDevice, stream->value),
          "weight upload");
    check(cudaStreamSynchronize(stream->value), "upload sync");
  }
  const Device device(options.gpu ? Device::Type::kNvidia : Device::Type::kCpu,
                      0);
  const Tensor a(options.gpu ? gi->data : input.data(), {f.rows, f.width},
                 DataType::kFloat32, device);
  const Tensor w(options.gpu ? gw->data : weight.data(), {f.width},
                 DataType::kFloat32, device);
  const Tensor out(options.gpu ? go->data : output.data(), {f.rows, f.width},
                   DataType::kFloat32, device);
  auto sync = [&] {
    if (options.gpu)
      check(cudaStreamSynchronize(stream->value), "sync");
  };
  auto reset = [&] {
    std::fill(output.begin(), output.end(), -999.f);
    if (options.gpu) {
      check(cudaMemcpyAsync(go->data, output.data(), elements * sizeof(float),
                            cudaMemcpyHostToDevice, stream->value),
            "poison output");
      sync();
    }
  };
  auto verify = [&] {
    if (options.gpu) {
      check(cudaMemcpyAsync(output.data(), go->data, elements * sizeof(float),
                            cudaMemcpyDeviceToHost, stream->value),
            "output download");
      sync();
    }
    double checksum = 0;
    for (std::size_t i = 0; i < elements; ++i) {
      // The predeclared f32 public RMS tolerance, never calibrated on
      // candidate.
      if (!std::isfinite(output[i]) ||
          std::abs(output[i] - expected[i]) >
              1e-4L + 1e-4L * std::abs(expected[i]))
        throw std::runtime_error("RMS independent oracle mismatch at " +
                                 std::to_string(i));
      checksum += output[i] * double(i + 1);
    }
    return checksum;
  };
  const char *name = options.gpu ? "gpu" : "cpu";
  const auto initialized = Clock::now();
#if INFINIOPS_BENCH_MODERN
  Context context(device);
  if (options.gpu)
    context.stream = stream->value;
  const contracts::RmsNorm::Attrs attrs{eps};
  const contracts::RmsNorm::Args args{a, w, out};
  auto factory = [&] {
    return functional::prepare_rms_norm(context, a, w, out, attrs);
  };
  auto plan = factory();
  if (plan.workspace_size_in_bytes() != 0)
    throw std::runtime_error("unexpected RMS workspace");
  auto call = [&] { functional::rms_norm(context, a, w, out, attrs); };
  auto invoke = [&](auto &p) { p.run(context, args); };
  const char *call_name = "functional";
#else
  Config config;
  config.set_implementation_index(0);
  Handle handle;
  if (options.gpu)
    handle.set_stream(stream->value);
  if (!RmsNorm::CanMake(config, a, w, eps, out))
    throw std::runtime_error("RMS fixture unsupported");
  auto factory = [&] { return RmsNorm::Make(config, a, w, eps, out); };
  auto plan = factory();
  if (!plan || plan->workspace_size_in_bytes() != 0)
    throw std::runtime_error("unexpected RMS workspace");
  auto call = [&] { RmsNorm::Call(handle, config, a, w, eps, out); };
  auto invoke = [&](auto &p) { (*p)(handle, a, w, eps, out); };
  const char *call_name = "call";
#endif
  const auto prepared = Clock::now();
  std::cout << "{\"kind\":\"initialization\",\"device\":\"" << name
            << "\",\"fixture\":\"" << f.name
            << "\",\"allocation_views_oracle_ns\":" << ns(begin, initialized)
            << ",\"first_query_prepare_ns\":" << ns(initialized, prepared)
            << ",\"workspace_bytes\":0";
#if INFINIOPS_BENCH_MODERN
  std::cout << ",\"provider_id\":\"" << plan.provider_id() << "\"";
#else
  std::cout << ",\"legacy_slot\":0";
#endif
  std::cout << "}\n";
  const auto instance = [&] { invoke(plan); };
  const auto warm = options.smoke ? 2 : options.gpu ? 200 : 200;
  if (options.gpu) {
    const auto batch = options.smoke ? 3 : 4000;
    const auto each = options.smoke ? 3 : 1000;
    measure(f, name, call_name, "batch", batch, warm, false, call, sync, verify,
            reset);
    measure(f, name, "prepared", "batch", batch, warm, false, instance, sync,
            verify, reset);
    measure(f, name, call_name, "per_call_sync", each, warm, true, call, sync,
            verify, reset);
    measure(f, name, "prepared", "per_call_sync", each, warm, true, instance,
            sync, verify, reset);
  } else {
    const auto count = options.smoke ? 3 : f.cpu_count;
    measure(f, name, call_name, "cpu_complete", count, warm, false, call, sync,
            verify, reset);
    measure(f, name, "prepared", "cpu_complete", count, warm, false, instance,
            sync, verify, reset);
  }
  measure_prepare(f, name, options.smoke ? 3 : 256, factory, invoke, sync,
                  verify, reset);
}
} // namespace
int main(int argc, char **argv) {
  try {
    Options options;
    for (int i = 1; i < argc; i += 2) {
      if (i + 1 == argc)
        throw std::invalid_argument("missing option value");
      const std::string key(argv[i]), value(argv[i + 1]);
      if (key == "--device" && (value == "cpu" || value == "gpu"))
        options.gpu = value == "gpu";
      else if (key == "--smoke" && (value == "0" || value == "1"))
        options.smoke = value == "1";
      else
        throw std::invalid_argument("unknown option or value");
    }
    const char *threads = std::getenv("OMP_NUM_THREADS");
    if (!threads || std::string(threads) != "1")
      throw std::invalid_argument("OMP_NUM_THREADS=1 required");
    std::cout << std::setprecision(17);
    bench({1, 64, "1x64", 50000}, options);
    bench({4, 4096, "4x4096", 512}, options);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
