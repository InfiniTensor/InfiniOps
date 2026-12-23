#pragma once

#include <cuda_runtime.h>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace hygon_pilot {

inline void check(cudaError_t result) {
  if (result != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(result));
}

inline int parse_ordinal(const char *text) {
  std::size_t end = 0;
  const int ordinal = std::stoi(text, &end);
  if (ordinal < 0 || text[end] != '\0')
    throw std::runtime_error("invalid device ordinal");
  return ordinal;
}

inline std::string select_device(int ordinal, const std::string &expected_bdf) {
  char bus[32]{};
  check(cudaDeviceGetPCIBusId(bus, sizeof(bus), ordinal));
  if (expected_bdf != bus)
    throw std::runtime_error("physical DCU differs from admitted PCI BDF");
  check(cudaSetDevice(ordinal));
  return bus;
}

struct Stream {
  cudaStream_t value{};
  Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(value); }
  Stream(const Stream &) = delete;
  Stream &operator=(const Stream &) = delete;
};

struct Graph {
  cudaGraph_t value{};
  cudaGraphExec_t executable{};
  Graph() = default;
  Graph(const Graph &) = delete;
  Graph &operator=(const Graph &) = delete;

  template <class Invoke>
  void capture(const Stream &stream, const Invoke &execute) {
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeRelaxed));
    try {
      execute();
    } catch (...) {
      cudaStreamEndCapture(stream.value, &value);
      throw;
    }
    check(cudaStreamEndCapture(stream.value, &value));
  }

  void instantiate() { check(cudaGraphInstantiate(&executable, value, nullptr, nullptr, 0)); }
  void replay(const Stream &stream) const {
    check(cudaGraphLaunch(executable, stream.value));
    check(cudaStreamSynchronize(stream.value));
  }

  // The standalone graph probe verifies destroy status on its success path.
  void close() {
    check(cudaGraphExecDestroy(std::exchange(executable, nullptr)));
    check(cudaGraphDestroy(std::exchange(value, nullptr)));
  }
  ~Graph() {
    if (executable)
      cudaGraphExecDestroy(executable);
    if (value)
      cudaGraphDestroy(value);
  }
};

template <class T> struct DeviceBuffer {
  void *value{};
  const std::size_t count;

  explicit DeviceBuffer(const std::vector<T> &data) : count(data.size()) {
    if (!count)
      throw std::runtime_error("fixture needs retained guard storage");
    check(cudaMalloc(&value, count * sizeof(T)));
    try {
      put(data);
    } catch (...) {
      cudaFree(value);
      throw;
    }
  }
  ~DeviceBuffer() { cudaFree(value); }
  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;

  void put(const std::vector<T> &data) const {
    if (data.size() != count)
      throw std::runtime_error("buffer size");
    check(cudaMemcpy(value, data.data(), count * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> get() const {
    std::vector<T> data(count);
    check(cudaMemcpy(data.data(), value, count * sizeof(T), cudaMemcpyDeviceToHost));
    return data;
  }
};
using Buffer = DeviceBuffer<float>;

inline void record(const std::string &path, const std::vector<float> &values) {
  std::ofstream file(path, std::ios::binary);
  file.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
  if (!file)
    throw std::runtime_error("failed to write " + path);
}

} // namespace hygon_pilot
