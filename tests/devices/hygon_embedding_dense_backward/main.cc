#include "../cuda_eager_fixture.h"
#include <infini/ops/contracts/embedding_dense_backward.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <strings.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Backward = contracts::EmbeddingDenseBackward;

void verify(Context ctx, Stream &second, std::size_t n) {
  constexpr std::size_t width = 513, vocab = 6;
  std::vector<float> grad(n * width + 8), initial(vocab * width + 8, -13.f);
  std::vector<std::int32_t> ids(n + 8, -1);
  Buffer input(grad), output(initial);
  void *raw = nullptr;
  checked(cudaMalloc(&raw, ids.size() * sizeof(ids[0])));
  std::unique_ptr<void, decltype(&cudaFree)> index(raw, cudaFree);
  auto args = [&](unsigned offset) -> Backward::Args {
    return {Tensor(static_cast<float *>(input.data.get()) + offset, {n, width}, DataType::kFloat32, ctx.device),
            Tensor(static_cast<std::int32_t *>(raw) + offset, {n}, DataType::kInt32, ctx.device),
            Tensor(static_cast<float *>(output.data.get()) + offset, {vocab, width}, DataType::kFloat32, ctx.device)};
  };
  auto plan = sdk::global_registry().prepare<Backward>(ctx, args(4), {0, false});
  require(plan.provider_id() == std::string("hygon.dtk.embedding_dense_backward:") + Backward::hash,
          "expected DTK dense backward provider");
  for (unsigned off : {4, 1}) {
    if (off == 1) ctx.stream = second.handle;
    auto expected = initial;
    std::fill_n(expected.begin() + off, vocab * width, 0.f);
    // Row 5 first appears outside the 512-position prefix. Cancellation
    // across chunk boundaries distinguishes a left fold from a tree sum.
    const float values[] = {0x1p24f, 1.f, -0x1p24f, 3.f};
    unsigned hits[vocab]{};
    for (std::size_t i = 0; i < n; ++i) {
      const int id = i >= 513 && i % 3 == 0 ? 5 : i % 7 == 0 ? 0 : 1 + (i + off) % 3;
      ids[off + i] = id;
      for (std::size_t j = 0; j < width; ++j) {
        float x = values[(hits[id] + j) % 4];
        grad[off + i * width + j] = x;
        if (id) expected[off + id * width + j] += x;
      }
      ++hits[id];
    }
    input.reset(grad);
    output.reset(initial);
    checked(cudaMemcpy(raw, ids.data(), ids.size() * sizeof(ids[0]), cudaMemcpyHostToDevice));
    plan.run(ctx, args(off));
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    const auto result = output.read();
    require(!std::memcmp(result.data(), expected.data(), output.bytes()), "ordered sum or guard mismatch");
    require(input.read() == grad, "gradient modified");
    auto copy = ids;
    checked(cudaMemcpy(copy.data(), raw, ids.size() * sizeof(ids[0]), cudaMemcpyDeviceToHost));
    require(copy == ids, "indices modified");
  }
}
} // namespace

int main() try {
  const char *expected = std::getenv("INFINIOPS_TEST_HYGON_PCI");
  require(expected && *expected, "set INFINIOPS_TEST_HYGON_PCI to the allocated PCI address");
  int count = 0;
  checked(cudaGetDeviceCount(&count));
  require(count == 1, "isolate one Hygon device");
  char pci[64]{};
  checked(cudaDeviceGetPCIBusId(pci, sizeof(pci), 0));
  require(!strcasecmp(expected, pci), "PCI mismatch");
  std::cout << "visible=1 logical0=" << pci << std::endl;
  checked(cudaSetDevice(0));
  Stream first, second;
  Context ctx(Device(Device::Type::kHygon, 0));
  ctx.stream = first.handle;
  Buffer scratch({0.f});
  ctx.workspace = scratch.data.get();
  ctx.workspace_size_in_bytes = scratch.bytes();
  for (auto n : {127, 128, 129, 513, 4095, 4096})
    verify(ctx, second, n);
  std::cout << "PASS ordered embedding gradients and stream rebinding" << std::endl;
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
