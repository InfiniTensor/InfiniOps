// Same-source legacy public-API microbenchmark. This is a performance screen,
// never model qualification. Config, TensorView and Handle construction are
// outside every timed hot loop; outputs are checked after every measurement.
#include <cuda_runtime_api.h>
#include <infini/ops.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infini::ops;
namespace {
using Clock = std::chrono::steady_clock;
double ns(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::nano>(end - begin).count();
}
void check(cudaError_t value, const char *operation) {
  if (value != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(value));
}
struct GpuMemory {
  void *data{};
  explicit GpuMemory(std::size_t bytes) {
    check(cudaMalloc(&data, bytes), "cudaMalloc");
  }
  ~GpuMemory() {
    if (data)
      cudaFree(data);
  }
  GpuMemory(const GpuMemory &) = delete;
};
struct GpuStream {
  cudaStream_t value{};
  GpuStream() {
    check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking),
          "create stream");
  }
  ~GpuStream() {
    if (value)
      cudaStreamDestroy(value);
  }
};
struct Options {
  std::string device = "all";
  std::size_t cpu_iterations = 50000;
  std::size_t gpu_batch_iterations = 4000;
  std::size_t gpu_sync_iterations = 1000;
  std::size_t cpu_warmup = 2000;
  std::size_t gpu_warmup = 200;
};

template <class Invoke, class Sync, class Verify>
void measure(const char *device, const char *path, const char *completion,
             std::size_t count, std::size_t warmup, bool each, Invoke invoke,
             Sync sync, Verify verify) {
  sync();
  const auto warm_begin = Clock::now();
  for (std::size_t i = 0; i < warmup; ++i) {
    invoke();
    if (each)
      sync();
  }
  sync();
  const auto warm_end = Clock::now();
  verify();
  const auto begin = Clock::now();
  for (std::size_t i = 0; i < count; ++i) {
    invoke();
    if (each)
      sync();
  }
  const auto submitted = Clock::now();
  sync();
  const auto complete = Clock::now();
  const double checksum = verify();
  std::cout << "{\"kind\":\"measurement\",\"device\":\"" << device
            << "\",\"path\":\"" << path << "\",\"completion\":\"" << completion
            << "\",\"elements\":64,\"iterations\":" << count
            << ",\"warmup_iterations\":" << warmup
            << ",\"warmup_ns\":" << ns(warm_begin, warm_end)
            << ",\"host_loop_ns\":" << ns(begin, submitted)
            << ",\"completed_ns\":" << ns(begin, complete)
            << ",\"host_loop_ns_per_op\":" << ns(begin, submitted) / count
            << ",\"completed_ns_per_op\":" << ns(begin, complete) / count
            << ",\"checksum\":" << checksum << ",\"output_verified\":true}\n";
}

void bench(const Options &options, bool gpu) {
  const auto initialize_begin = Clock::now();
  constexpr std::size_t count = 64;
  const double alpha = .5;
  std::vector<float> a(count), b(count), output(count, -999), expected(count);
  for (std::size_t i = 0; i < count; ++i) {
    a[i] = (int(i % 17) - 8) * .125f;
    b[i] = (int((i * 3) % 13) - 6) * .0625f;
    expected[i] = a[i] + .5f * b[i];
  }
  std::unique_ptr<GpuMemory> ga, gb, go;
  std::unique_ptr<GpuStream> stream;
  if (gpu) {
    check(cudaSetDevice(0), "set device");
    stream = std::make_unique<GpuStream>();
    ga = std::make_unique<GpuMemory>(count * sizeof(float));
    gb = std::make_unique<GpuMemory>(count * sizeof(float));
    go = std::make_unique<GpuMemory>(count * sizeof(float));
    check(cudaMemcpyAsync(ga->data, a.data(), count * sizeof(float),
                          cudaMemcpyHostToDevice, stream->value),
          "upload a");
    check(cudaMemcpyAsync(gb->data, b.data(), count * sizeof(float),
                          cudaMemcpyHostToDevice, stream->value),
          "upload b");
    check(cudaStreamSynchronize(stream->value), "upload synchronize");
  }
  const Device device(gpu ? Device::Type::kNvidia : Device::Type::kCpu, 0);
  const Tensor av(gpu ? ga->data : a.data(), {count}, DataType::kFloat32,
                  device);
  const Tensor bv(gpu ? gb->data : b.data(), {count}, DataType::kFloat32,
                  device);
  const Tensor ov(gpu ? go->data : output.data(), {count}, DataType::kFloat32,
                  device);
  Config config;
  config.set_implementation_index(0);
  Handle handle;
  if (gpu)
    handle.set_stream(stream->value);
  const auto initialized = Clock::now();
  const bool supported = Add::CanMake(config, av, bv, alpha, ov);
  const auto queried = Clock::now();
  if (!supported)
    throw std::runtime_error("Add64 baseline fixture unsupported");
  auto plan = Add::Make(config, av, bv, alpha, ov);
  const auto prepared = Clock::now();
  if (!plan || plan->workspace_size_in_bytes() != 0)
    throw std::runtime_error("expected a zero-workspace Add64 plan");
  auto sync = [&] {
    if (gpu)
      check(cudaStreamSynchronize(stream->value), "benchmark synchronize");
  };
  auto verify = [&] {
    if (gpu) {
      check(cudaMemcpyAsync(output.data(), go->data, count * sizeof(float),
                            cudaMemcpyDeviceToHost, stream->value),
            "download output");
      sync();
    }
    double checksum = 0;
    for (std::size_t i = 0; i < count; ++i) {
      if (!std::isfinite(output[i]) || output[i] != expected[i])
        throw std::runtime_error("Add64 output mismatch at " +
                                 std::to_string(i));
      checksum += output[i] * double(i + 1);
    }
    return checksum;
  };
  const char *name = gpu ? "gpu" : "cpu";
  std::cout << "{\"kind\":\"initialization\",\"device\":\"" << name
            << "\",\"allocation_and_views_ns\":"
            << ns(initialize_begin, initialized)
            << ",\"can_make_ns\":" << ns(initialized, queried)
            << ",\"prepare_ns\":" << ns(queried, prepared)
            << ",\"workspace_bytes\":0}\n";
  const auto call = [&] { Add::Call(handle, config, av, bv, alpha, ov); };
  const auto instance = [&] { (*plan)(handle, av, bv, alpha, ov); };
  if (gpu) {
    measure(name, "call", "batch", options.gpu_batch_iterations,
            options.gpu_warmup, false, call, sync, verify);
    measure(name, "prepared", "batch", options.gpu_batch_iterations,
            options.gpu_warmup, false, instance, sync, verify);
    measure(name, "call", "per_call_sync", options.gpu_sync_iterations,
            options.gpu_warmup, true, call, sync, verify);
    measure(name, "prepared", "per_call_sync", options.gpu_sync_iterations,
            options.gpu_warmup, true, instance, sync, verify);
  } else {
    measure(name, "call", "cpu_complete", options.cpu_iterations,
            options.cpu_warmup, false, call, sync, verify);
    measure(name, "prepared", "cpu_complete", options.cpu_iterations,
            options.cpu_warmup, false, instance, sync, verify);
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    Options options;
    for (int i = 1; i < argc; i += 2) {
      if (i + 1 >= argc)
        throw std::invalid_argument("missing option value");
      const std::string option(argv[i]), value(argv[i + 1]);
      if (option == "--device")
        options.device = value;
      else {
        const auto count = std::stoull(value);
        if (!count)
          throw std::invalid_argument("iterations must be positive");
        if (option == "--cpu-iterations")
          options.cpu_iterations = count;
        else if (option == "--gpu-batch-iterations")
          options.gpu_batch_iterations = count;
        else if (option == "--gpu-sync-iterations")
          options.gpu_sync_iterations = count;
        else if (option == "--cpu-warmup")
          options.cpu_warmup = count;
        else if (option == "--gpu-warmup")
          options.gpu_warmup = count;
        else
          throw std::invalid_argument("unknown option");
      }
    }
    if (options.device != "all" && options.device != "cpu" &&
        options.device != "gpu")
      throw std::invalid_argument("device must be all, cpu or gpu");
    const char *threads = std::getenv("OMP_NUM_THREADS");
    if (!threads || std::string(threads) != "1")
      throw std::invalid_argument("benchmark requires OMP_NUM_THREADS=1");
    std::cout << std::setprecision(17);
    if (options.device != "gpu")
      bench(options, false);
    if (options.device != "cpu")
      bench(options, true);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
