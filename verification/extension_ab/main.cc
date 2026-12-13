// Installed SDK only. Run each arm in a separate process on the same idle GPU.
#include <infini/ops/functional.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace infini::ops;
void check(cudaError_t rc) {
  if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
struct Buffer {
  float *ptr{};
  Buffer(size_t size, float value) {
    std::vector<float> data(size, value);
    check(cudaMalloc(reinterpret_cast<void **>(&ptr), size * sizeof(float)));
    check(cudaMemcpy(ptr, data.data(), size * sizeof(float), cudaMemcpyHostToDevice));
  }
  ~Buffer() { cudaFree(ptr); }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  void verify(size_t size, float expected) const {
    std::vector<float> data(size);
    check(cudaMemcpy(data.data(), ptr, size * sizeof(float), cudaMemcpyDeviceToHost));
    for (auto x : data)
      if (!std::isfinite(x) || std::abs(x - expected) > 2e-5f)
        throw std::runtime_error("incorrect result");
  }
};

template <class F>
void measure(size_t rows, const char *name, cudaStream_t stream, F invoke) {
  constexpr int count = 1000;
  for (int i = 0; i < 100; ++i) invoke();
  check(cudaStreamSynchronize(stream));
  std::vector<double> samples;
  for (int round = 0; round < 9; ++round) {
    auto t = std::chrono::steady_clock::now();
    for (int i = 0; i < count; ++i) invoke();
    check(cudaStreamSynchronize(stream));
    samples.push_back(std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - t).count() / count);
  }
  std::sort(samples.begin(), samples.end());
  std::cout << rows << " " << name << " " << samples[4] << "\n";
}

void run(size_t rows, cudaStream_t stream) {
  const Device dev(Device::Type::kNvidia, 0);
  Context ctx(dev);
  ctx.stream = stream;
  constexpr size_t cols = 4096;
  const size_t n = rows * cols;
  Buffer a(n, 1), b(n, 2), y(n, 0), w(cols, 2), z(n, 0);
  auto view = [&](Buffer &buffer) {
    return Tensor(buffer.ptr, {rows, cols}, DataType::kFloat32, dev);
  };
  auto av = view(a), bv = view(b), yv = view(y), zv = view(z);
  Tensor weight(w.ptr, {cols}, DataType::kFloat32, dev);
  contracts::AddV2::Args add_args{av, bv, yv};
  contracts::RmsNorm::Args norm_args{yv, weight, zv};
  auto prepare = [&] { return functional::prepare_add_v2(ctx, av, bv, yv); };
  auto add = prepare();
  auto norm = functional::prepare_rms_norm(ctx, yv, weight, zv);
  if (add.provider_id() != "nvidia.cuda.add_v2" || norm.provider_id() != "nvidia.cuda.rms_norm"
      || !add.capture_safe() || !norm.capture_safe())
    throw std::runtime_error("unexpected route or capture capability");
  measure(rows, "prepare_destroy", stream, [&] { auto plan = prepare(); });
  measure(rows, "add_eager", stream, [&] { functional::add_v2(ctx, av, bv, yv); });
  y.verify(n, 3);
  measure(rows, "add_plan", stream, [&] { add.call(ctx, add_args); });
  measure(rows, "rms_plan", stream, [&] { norm.call(ctx, norm_args); });
  auto both = [&] { add.call(ctx, add_args); norm.call(ctx, norm_args); };
  measure(rows, "pair_plan", stream, both);
  y.verify(n, 3);
  z.verify(n, 2);
  cudaGraph_t graph{};
  cudaGraphExec_t exec{};
  check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  both();
  check(cudaStreamEndCapture(stream, &graph));
  check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  check(cudaMemsetAsync(y.ptr, 0, n * sizeof(float), stream));
  check(cudaMemsetAsync(z.ptr, 0, n * sizeof(float), stream));
  measure(rows, "pair_graph", stream, [&] { check(cudaGraphLaunch(exec, stream)); });
  y.verify(n, 3);
  z.verify(n, 2);
  check(cudaGraphExecDestroy(exec));
  check(cudaGraphDestroy(graph));
}
} // namespace

int main() try {
  cudaStream_t stream{};
  check(cudaSetDevice(0));
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  run(1, stream);
  run(128, stream);
  check(cudaStreamDestroy(stream));
  std::ifstream maps("/proc/self/maps");
  for (std::string line; std::getline(maps, line);)
    if (line.find("libinfiniops.so") != std::string::npos ||
        line.find("libinfinirt.so") != std::string::npos)
      std::cerr << line.substr(line.find('/')) << "\n";
} catch (const std::exception &e) {
  std::cerr << e.what() << "\n";
  return 1;
}
