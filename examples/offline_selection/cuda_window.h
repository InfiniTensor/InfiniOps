#pragma once
#include <cuda_runtime_api.h>
#include <infini/ops/experimental/session.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace sample {
using namespace infini::ops;
using namespace experimental::tuning;

inline void require(bool ok, const std::string &why) {
  if (!ok)
    throw std::runtime_error(why);
}
inline void check(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}
inline cudaStream_t stream(const Context &ctx) { return static_cast<cudaStream_t>(ctx.stream); }
inline void drain(const Context &ctx) noexcept {
  if (cudaStreamSynchronize(stream(ctx)) != cudaSuccess)
    std::terminate();
}

struct Worker {
  Context ctx{Device(Device::Type::kNvidia, 0)};
  Worker() {
    check(cudaSetDevice(ctx.device.index()));
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    ctx.stream = s;
  }
  Worker(const Worker &) = delete;
  ~Worker() {
    drain(ctx);
    cudaStreamDestroy(stream(ctx));
  }
  std::string family() const {
    cudaDeviceProp p{};
    check(cudaGetDeviceProperties(&p, ctx.device.index()));
    return std::string(p.name) + "/" + std::to_string(p.multiProcessorCount) +
           "/" + std::to_string(p.totalGlobalMem);
  }
  DeviceTarget target() const {
    cudaDeviceProp props{};
    int driver, runtime;
    check(cudaDriverGetVersion(&driver));
    check(cudaRuntimeGetVersion(&runtime));
    check(cudaGetDeviceProperties(&props, ctx.device.index()));
    std::ostringstream uuid;
    for (unsigned char c : props.uuid.bytes)
      uuid << std::hex << std::setw(2) << std::setfill('0') << int(c);
    return {ctx.device, std::to_string(driver) + "/" + std::to_string(runtime),
            "sm_" + std::to_string(props.major) + std::to_string(props.minor),
            uuid.str(), 1, {}};
  }
};

struct Graph {
  cudaGraph_t graph{};
  cudaGraphExec_t executable{};
  Graph() = default;
  Graph(const Graph &) = delete;
  ~Graph() {
    if (executable) cudaGraphExecDestroy(executable);
    if (graph) cudaGraphDestroy(graph);
  }
  template<class F> void record(const Context &ctx, F f) {
    check(cudaStreamBeginCapture(stream(ctx), cudaStreamCaptureModeThreadLocal));
    try {
      f();
    } catch (...) {
      cudaStreamEndCapture(stream(ctx), &graph);
      throw;
    }
    check(cudaStreamEndCapture(stream(ctx), &graph));
    size_t nodes{};
    check(cudaGraphGetNodes(graph, nullptr, &nodes));
    require(nodes > 0, "empty graph");
    check(cudaGraphInstantiate(&executable, graph, 0));
  }
  void launch(const Context &ctx) { check(cudaGraphLaunch(executable, stream(ctx))); }
};

template<class T = float> struct Buffer {
  const Context &ctx;
  std::vector<T> host;
  T *ptr{};
  Buffer(const Context &c, size_t size) : ctx(c), host(size) {
    check(cudaMalloc(&ptr, (size + 65) * sizeof(T)));
  }
  Buffer(const Buffer &) = delete;
  ~Buffer() {
    drain(ctx);
    cudaFree(ptr);
  }
  Tensor view(std::vector<size_t> shape) const {
    return Tensor(ptr + 64, shape, std::is_same_v<T,float> ? DataType::kFloat32 : DataType::kInt32, ctx.device);
  }
  void upload() {
    std::vector<T> all(host.size()+2, T(37));
    std::copy(host.begin(), host.end(), all.begin()+1);
    check(cudaMemcpyAsync(ptr + 63, all.data(), all.size()*sizeof(T), cudaMemcpyHostToDevice, stream(ctx)));
    check(cudaStreamSynchronize(stream(ctx)));
  }
  void expect(const std::vector<T> &ref, double abs_tol = 0, double rel_tol = 0) const {
    require(host.size() == ref.size(), "bad reference length");
    std::vector<T> all(host.size()+2);
    check(cudaMemcpyAsync(all.data(), ptr + 63, all.size()*sizeof(T), cudaMemcpyDeviceToHost, stream(ctx)));
    check(cudaStreamSynchronize(stream(ctx)));
    require(all.front()==37 && all.back()==37, "write beyond tensor");
    for (size_t i = 0; i < ref.size(); ++i)
      if (!(std::abs(double(all[i+1]) - ref[i]) <= abs_tol + rel_tol * std::abs(double(ref[i]))))
        throw std::runtime_error("mismatch at " + std::to_string(i) + " actual=" +
                                 std::to_string(all[i+1]) + " expected=" + std::to_string(ref[i]));
  }
};
} // namespace sample
