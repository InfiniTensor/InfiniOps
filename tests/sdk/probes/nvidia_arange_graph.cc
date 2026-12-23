#include <infini/ops/contracts/arange.h>
#include <infini/ops/provider_sdk.h>
#include "../../devices/cuda_device_fixture.h"
#include <array>
#include <cstdint>
#include <memory>
#include <string>

using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Op = contracts::Arange;

template <class T>
void verify(DataType dtype, Op::Attrs attrs, std::array<T, 4> expected) {
  const auto &registry = sdk::global_registry();
  Context ctx(Device(Device::Type::kNvidia, 0));
  Stream stream;
  void *storage = nullptr;
  checked(cudaMalloc(&storage, 2 * sizeof(expected)));
  std::unique_ptr<void, decltype(&cudaFree)> owner(storage, cudaFree);
  Op::Args first{Tensor(storage, {4}, dtype, ctx.device)};
  auto *rebound = static_cast<T *>(storage) + 4;
  Op::Args second{Tensor(rebound, {4}, dtype, ctx.device)};
  const auto check = [&](const Op::Args &args) {
    std::array<T, 4> actual{};
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    checked(cudaMemcpy(actual.data(), args.out.data(), sizeof(actual), cudaMemcpyDeviceToHost));
    require(actual == expected, "incorrect progression");
  };
  const auto id = std::string("nvidia.cuda.arange:") + Op::hash;
  for (const auto &policy : {Policy{}, Policy{id}}) {
    ctx.stream = nullptr;
    auto plan = registry.prepare<Op>(ctx, first, attrs, policy);
    require(plan.provider_id() == id && plan.capture_safe(), "expected capturable Arange");
    for (cudaStream_t s : {cudaStream_t{}, cudaStreamLegacy, cudaStreamPerThread}) {
      ctx.stream = s;
      checked(cudaMemsetAsync(storage, 0, sizeof(expected), s));
      plan.run(ctx, first);
      check(first);
    }
    ctx.stream = stream.handle;
    plan.run(ctx, second);
    check(second);
    Graph graph;
    capture_kernel_graph(graph, stream.handle, 1, [&] { plan.run(ctx, second); });
    for (int i = 0; i < 2; ++i) {
      checked(cudaMemsetAsync(rebound, 0, sizeof(expected), stream.handle));
      checked(cudaGraphLaunch(graph.executable, stream.handle));
      check(second);
    }
  }
}

int main() {
  checked(cudaSetDevice(0));
  verify<std::int64_t>(DataType::kInt64, {1, 9, 2}, {1, 3, 5, 7});
  verify<std::int32_t>(DataType::kInt32, {9, 1, -2}, {9, 7, 5, 3});
}
