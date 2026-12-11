#pragma once
// Installed public API only. Compile this identical source against either SDK.
// This is deterministic numerical coverage, NOT performance/full-LM
// qualification. CUDA, InfiniRT and InfiniOps are the only required development
// dependencies.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <infini/ops.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace lm_nvidia_test {
using namespace infini::ops;
inline void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}
inline void cuda_check(cudaError_t status, const char *operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
}
struct Stream {
  cudaStream_t value{};
  Stream() {
    cuda_check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking),
               "stream create");
  }
  ~Stream() {
    if (value)
      cudaStreamDestroy(value);
  }
  Stream(const Stream &) = delete;
  Stream &operator=(const Stream &) = delete;
  void sync() const {
    cuda_check(cudaGetLastError(), "kernel launch");
    cuda_check(cudaStreamSynchronize(value), "stream synchronize");
  }
};
struct Storage {
  void *data{};
  std::size_t bytes{};
  explicit Storage(std::size_t size) : bytes(size) {
    if (bytes)
      cuda_check(cudaMalloc(&data, bytes), "cudaMalloc");
  }
  ~Storage() {
    if (data)
      cudaFree(data);
  }
  Storage(const Storage &) = delete;
  Storage &operator=(const Storage &) = delete;
};
template <class T> constexpr DataType dtype();
template <> constexpr DataType dtype<float>() { return DataType::kFloat32; }
template <> constexpr DataType dtype<double>() { return DataType::kFloat64; }
template <> constexpr DataType dtype<int8_t>() { return DataType::kInt8; }
template <> constexpr DataType dtype<int32_t>() { return DataType::kInt32; }
template <> constexpr DataType dtype<int64_t>() { return DataType::kInt64; }
template <> constexpr DataType dtype<__half>() { return DataType::kFloat16; }
template <> constexpr DataType dtype<__nv_bfloat16>() {
  return DataType::kBFloat16;
}

template <class T>
constexpr bool reduced_float =
    std::is_same_v<T, __half> || std::is_same_v<T, __nv_bfloat16>;
template <class T>
std::vector<T> host_values(const std::vector<float> &values) {
  std::vector<T> result;
  result.reserve(values.size());
  for (float value : values)
    result.push_back(static_cast<T>(value));
  return result;
}
template <class T> double numeric_value(T value) {
  if constexpr (reduced_float<T>)
    return static_cast<double>(static_cast<float>(value));
  else
    return static_cast<double>(value);
}

template <class T> struct Buffer {
  Storage storage;
  std::size_t count;
  Stream &stream;
  Buffer(Stream &s, std::size_t n)
      : storage(n * sizeof(T)), count(n), stream(s) {
    poison();
  }
  Buffer(Stream &s, const std::vector<T> &host) : Buffer(s, host.size()) {
    upload(host);
  }
  template <class U = T, std::enable_if_t<reduced_float<U>, int> = 0>
  Buffer(Stream &s, const std::vector<float> &host)
      : Buffer(s, host_values<T>(host)) {}
  void upload(const std::vector<T> &host) {
    require(host.size() == count, "upload size mismatch");
    cuda_check(cudaMemcpyAsync(storage.data, host.data(), storage.bytes,
                               cudaMemcpyHostToDevice, stream.value),
               "upload");
    // The caller may have supplied a temporary vector; retain it until DMA
    // ends.
    stream.sync();
  }
  void poison() {
    // float all-ones is NaN; integer outputs start at -1. Never zero-oracle.
    cuda_check(cudaMemsetAsync(storage.data, 0xff, storage.bytes, stream.value),
               "poison");
  }
  std::vector<T> download() const {
    std::vector<T> host(count);
    cuda_check(cudaMemcpyAsync(host.data(), storage.data, storage.bytes,
                               cudaMemcpyDeviceToHost, stream.value),
               "download");
    stream.sync();
    return host;
  }
  void upload_floats(const std::vector<float> &host) {
    upload(host_values<T>(host));
  }
  std::vector<float> download_floats() const {
    std::vector<float> values;
    for (const auto value : download())
      values.push_back(static_cast<float>(value));
    return values;
  }
  Tensor view(Tensor::Shape shape) const {
    std::size_t elements = 1;
    for (auto value : shape)
      elements *= value;
    require(elements == count, "fixture shape/storage mismatch");
    return Tensor(storage.data, std::move(shape), dtype<T>(),
                  Device(Device::Type::kNvidia, 0));
  }
  Tensor strided(Tensor::Shape shape, Tensor::Strides strides) const {
    require(shape.size() == strides.size(), "fixture stride rank mismatch");
    std::size_t last = 0;
    for (std::size_t i = 0; i < shape.size(); ++i) {
      require(strides[i] >= 0, "fixture negative stride not supported");
      if (shape[i])
        last += (shape[i] - 1) * static_cast<std::size_t>(strides[i]);
    }
    require(last < count, "fixture view exceeds allocation");
    return Tensor(storage.data, std::move(shape), dtype<T>(),
                  Device(Device::Type::kNvidia, 0), std::move(strides));
  }
};

template <class Actual, class Expected>
void compare(const std::vector<Actual> &actual,
             const std::vector<Expected> &expected, const std::string &label,
             double atol = 2e-5, double rtol = 2e-5) {
  require(actual.size() == expected.size(), label + ": output size mismatch");
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double a = numeric_value(actual[i]), e = numeric_value(expected[i]);
    bool equal;
    if constexpr (std::is_integral_v<Actual> && std::is_integral_v<Expected>)
      equal = actual[i] == expected[i];
    else
      equal = std::isfinite(a) && std::isfinite(e) &&
              std::abs(a - e) <= atol + rtol * std::abs(e);
    if (!equal)
      throw std::runtime_error(label + ": element " + std::to_string(i) +
                               " actual=" + std::to_string(a) +
                               " expected=" + std::to_string(e));
  }
}
template <class T, class U>
void expect(const Buffer<T> &actual, const std::vector<U> &expected,
            const char *label, double atol = 2e-5, double rtol = 2e-5) {
  compare(actual.download(), expected, label, atol, rtol);
}
template <class Key> Config configuration() {
  return Key::DefaultConfig(Device::Type::kNvidia);
}

// The callbacks may check that capture did not execute, and then check replay
// results. Resources captured by enqueue remain owned by the caller.
template <class Enqueue, class BeforeReplay, class AfterReplay>
void capture_and_replay(Stream &stream, Enqueue enqueue, BeforeReplay before,
                        AfterReplay after) {
  stream.sync();
  cudaGraph_t graph{};
  cudaGraphExec_t executable{};
  cuda_check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal), "begin fixture capture");
  try {
    enqueue();
    cuda_check(cudaStreamEndCapture(stream.value, &graph), "end fixture capture");
  } catch (...) {
    cudaGraph_t abandoned{};
    cudaStreamEndCapture(stream.value, &abandoned);
    if (abandoned) cudaGraphDestroy(abandoned);
    throw;
  }
  try {
    before();
    cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0), "instantiate fixture graph");
    cuda_check(cudaGraphLaunch(executable, stream.value), "replay fixture graph");
    after();
  } catch (...) {
    if (executable) cudaGraphExecDestroy(executable);
    cudaGraphDestroy(graph);
    throw;
  }
  cuda_check(cudaGraphExecDestroy(executable), "destroy fixture executable");
  cuda_check(cudaGraphDestroy(graph), "destroy fixture graph");
}

// Each variant must independently survive poison/reset and its host oracle.
// No successful variant can conceal a failure in the other invocation path.
template <class Key, class Reset, class Verify, class... Args>
void both_with_config(Stream &stream, const Config &config, Reset reset,
                      Verify verify, const Args &...args) {
  require(Key::CanMake(config, args...), "CanMake rejected required fixture");
  auto plan = Key::Make(config, args...);
  require(bool(plan), "Make returned null");
  Storage scratch(plan->workspace_size_in_bytes());
  Handle handle;
  handle.set_stream(stream.value);
  handle.set_workspace(scratch.data);
  handle.set_workspace_size_in_bytes(scratch.bytes);
  reset();
  Key::Call(handle, config, args...);
  stream.sync();
  verify();
  reset();
  (*plan)(handle, args...);
  stream.sync();
  verify();
}
template <class Key, class Reset, class Verify, class... Args>
void both(Stream &stream, Reset reset, Verify verify, const Args &...args) {
  both_with_config<Key>(stream, configuration<Key>(), reset, verify, args...);
}

struct Suite {
  Stream stream;
  std::set<std::string> passed, failed;
  template <class Function> void run(const char *name, Function body) {
    require(!passed.count(name) && !failed.count(name),
            "duplicate case registration");
    std::cout << "RUN " << name << std::endl;
    try {
      body();
      stream.sync();
      passed.insert(name);
      std::cout << "PASS " << name << std::endl;
    } catch (const std::exception &error) {
      failed.insert(name);
      std::cerr << "FAIL " << name << ": " << error.what() << std::endl;
      // Continue to produce per-operator evidence. A poisoned CUDA context will
      // cause later cases to fail too, never silently reset/switch providers.
      cudaGetLastError();
    }
  }
};

} // namespace lm_nvidia_test
