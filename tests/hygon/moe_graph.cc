// Standalone, fresh-process check for WITH_HYGON_TRITON_MOE.
// c++ -std=c++17 -I$CUDA_HOME/include
// -I$INFINI_ROOT/include
//   tests/hygon/moe_graph.cc -L$INFINI_ROOT/lib -L$CUDA_HOME/lib64 -linfiniops
//   -linfinirt -lcudart
#include <base/hygon_moe_policy.h>
#include <cuda_runtime_api.h>
#include <infini/ops.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

using namespace infini::ops;

void check(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}

void test(size_t tile, cudaStream_t stream) {
  const Device dev{Device::Type::kHygon, 0};
  // One expert, one route per token. More than four routes forces grouped GEMM.
  constexpr size_t h = 64, d = 32, n = 13;
  std::vector<void*> allocations;
  auto allocate = [&](size_t bytes) {
    void* ptr;
    check(cudaMalloc(&ptr, bytes));
    allocations.push_back(ptr);
    return ptr;
  };
  auto make = [&](Tensor::Shape shape, DataType dtype, const auto& data) {
    const auto bytes = data.size() * sizeof(data[0]);
    void* p = allocate(bytes);
    check(cudaMemcpy(p, data.data(), bytes, cudaMemcpyHostToDevice));
    return Tensor{p, shape, dtype, dev};
  };
  constexpr auto bf = DataType::kBFloat16;
  constexpr auto i32 = DataType::kInt32;
  std::vector<uint16_t> x(n * h, 0x3f80);  // BF16 1
  auto input = make({n, h}, bf, x), output = make({n, h}, bf, x);
  auto gate = make({1, 2 * d, h}, bf, std::vector<uint16_t>(2 * d * h, 0x3c80));
  auto down = make({1, h, d}, bf, std::vector<uint16_t>(h * d, 0x3d00));
  auto ids = make({n, 1}, i32, std::vector<int>(n));
  auto weights = make({n, 1}, DataType::kFloat32, std::vector<float>(n, 1));
  std::vector<int> rows(n + tile - 1, n);
  for (size_t i = 0; i < n; ++i) rows[i] = i;
  auto sorted = make({rows.size()}, i32, rows);
  auto experts = make({2}, i32, std::vector<int>{0, -1});
  auto count = make({1}, i32, std::vector<int>{int(tile)});
  const std::optional<Tensor> none;
  auto op = MoeFusedDense::Make(Config{}, output, input, gate, down, weights,
                                ids, sorted, experts, count, tile, none, none);
  Handle handle;
  handle.set_stream(stream);
  handle.set_workspace_size_in_bytes(op->workspace_size_in_bytes());
  handle.set_workspace(allocate(op->workspace_size_in_bytes()));
  auto run = [&] {
    (*op)(handle, output, input, gate, down, weights, ids, sorted, experts,
          count, tile, none, none);
  };
  if (op->capture_safe()) throw std::runtime_error("cold module");
  run();
  check(cudaStreamSynchronize(stream));
  if (!op->capture_safe()) throw std::runtime_error("warm module");
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  run();
  check(cudaStreamEndCapture(stream, &graph));
  check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  std::vector<uint16_t> expected(n * h), actual(n * h);
  for (auto value : {0, 0x3f80}) {
    std::fill(x.begin(), x.end(), value);
    check(
        cudaMemcpy(input.data(), x.data(), n * h * 2, cudaMemcpyHostToDevice));
    run();
    check(cudaStreamSynchronize(stream));
    check(cudaMemcpy(expected.data(), output.data(), n * h * 2,
                     cudaMemcpyDeviceToHost));
    check(cudaMemsetAsync(output.data(), 0xff, n * h * 2, stream));
    check(cudaGraphLaunch(exec, stream));
    check(cudaStreamSynchronize(stream));
    check(cudaMemcpy(actual.data(), output.data(), n * h * 2,
                     cudaMemcpyDeviceToHost));
    if (actual != expected || (actual.front() == 0) != (value == 0))
      throw std::runtime_error("replay mismatch");
  }
  check(cudaGraphExecDestroy(exec));
  check(cudaGraphDestroy(graph));
  op.reset();
  for (auto p : allocations) check(cudaFree(p));
}

int main() {
  if (!hygon_moe::HasGroupedCapture()) return 77;
  cudaStream_t stream;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  for (size_t tile : {16, 32, 64}) test(tile, stream);
  check(cudaStreamDestroy(stream));
}
