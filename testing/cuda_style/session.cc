// Compile separately against CUDA, MACA or DTK, never several runtimes at once.
#include <infini/ops/testing/cuda_style_session.h>
#include <cuda_runtime_api.h>
#ifndef INFINIOPS_TEST_DEVICE_ENUM
#error "A CUDA-style test package must specify its device enum"
#endif
#ifndef INFINIOPS_TEST_SESSION_FACTORY
#error "A CUDA-style test package must specify its factory symbol"
#endif
namespace infini::ops::testing {
namespace {
void check(cudaError_t result) {
  if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}
class CudaStyleSession final : public Session {
public:
  explicit CudaStyleSession(int index) : index_(index) {
    check(cudaGetDevice(&previous_));
    try { check(cudaSetDevice(index_)); check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking)); }
    catch (...) { cudaSetDevice(previous_); throw; }
  }
  ~CudaStyleSession() override {
    if (cudaSetDevice(index_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess ||
        cudaStreamDestroy(stream_) != cudaSuccess || cudaSetDevice(previous_) != cudaSuccess) std::terminate();
  }
  Device device() const override { return Device(Device::Type::INFINIOPS_TEST_DEVICE_ENUM, index_); }
  void *stream() const override { return stream_; }
  std::shared_ptr<void> allocate(std::size_t bytes) override {
    check(cudaSetDevice(index_));
    void *pointer = nullptr; check(cudaMalloc(&pointer, bytes ? bytes : 1));
    return {pointer, [index = index_](void *p) {
      if (cudaSetDevice(index) != cudaSuccess || cudaFree(p) != cudaSuccess) std::terminate();
    }};
  }
  void upload(void *dst, const void *src, std::size_t bytes) override {
    check(cudaSetDevice(index_));
    check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream_));
  }
  void download(void *dst, const void *src, std::size_t bytes) override {
    check(cudaSetDevice(index_));
    check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream_));
  }
  void synchronize() override { check(cudaSetDevice(index_)); check(cudaStreamSynchronize(stream_)); }
private:
  int index_, previous_ = 0;
  cudaStream_t stream_ = nullptr;
};
}
std::unique_ptr<Session> INFINIOPS_TEST_SESSION_FACTORY(int index) {
  return std::make_unique<CudaStyleSession>(index);
}
}
