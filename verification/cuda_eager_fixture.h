#pragma once

#include <cuda_runtime_api.h>

#include <memory>
#include <stdexcept>
#include <vector>

namespace infini::ops::verification::cuda_fixture {

inline void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

inline void checked(cudaError_t result) {
  if (result != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(result));
}

struct Stream {
  cudaStream_t handle = nullptr;
  Stream() { checked(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(handle); }
  Stream(const Stream &) = delete;
  Stream &operator=(const Stream &) = delete;
};

struct Buffer {
  std::size_t count;
  std::unique_ptr<void, decltype(&cudaFree)> data{nullptr, cudaFree};
  explicit Buffer(const std::vector<float> &values) : count(values.size()) {
    require(count != 0, "public case must reserve guard storage");
    void *buffer = nullptr;
    checked(cudaMalloc(&buffer, bytes()));
    data.reset(buffer);
    reset(values);
  }
  std::size_t bytes() const { return count * sizeof(float); }
  void reset(const std::vector<float> &values) {
    require(values.size() == count, "different CUDA fixture storage size");
    checked(cudaMemcpy(data.get(), values.data(), bytes(), cudaMemcpyHostToDevice));
  }
  std::vector<float> read() const {
    std::vector<float> values(count);
    checked(cudaMemcpy(values.data(), data.get(), bytes(), cudaMemcpyDeviceToHost));
    return values;
  }
};

} // namespace infini::ops::verification::cuda_fixture
