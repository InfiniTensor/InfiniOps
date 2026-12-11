#pragma once
// Test transport only. Numerical data and checking are the public suite's.
#include <infini/ops/runtime.h>
#include <infini/ops/testing/rms_norm_suite.h>
#ifdef INFINIOPS_TEST_CUDA
#include <cuda_runtime_api.h>
#endif
#include <fstream>
#include <iostream>
#include <set>
#include <string>
namespace rms_norm_matrix {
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

} // namespace rms_norm_matrix
