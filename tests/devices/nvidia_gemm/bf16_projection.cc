#include <infini/ops/contracts/gemm.h>

#include "../cuda_eager_fixture.h"

#include <cstdint>
#include <iostream>
#include <memory>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::Gemm;

// LoRA weight gradient: a transposed activation and a narrow row-major
// operand. An odd reduction extent and a BF16 offset exercise both layouts.
void check_bf16_projection(Context context) {
  constexpr int m = 4096, k = 403, n = 8;
  constexpr std::uint16_t one = 0x3f80, minus_one = 0xbf80;
  using Storage = std::vector<std::uint16_t>;
  Storage lhs(m * k + 1), rhs(k * n + 1), result(m * n);
  // Each output selects exactly one signed element, so no tolerance is needed.
  for (int i = 0; i < m; ++i)
    lhs[1 + (i % k) * m + i] = one;
  for (int t = 0; t < k; ++t)
    for (int j = 0; j < n; ++j)
      rhs[1 + t * n + j] = (t + j) % 3 ? one : minus_one;

  const auto upload = [](const Storage &values) {
    void *ptr = nullptr;
    const auto bytes = values.size() * sizeof(std::uint16_t);
    checked(cudaMalloc(&ptr, bytes));
    std::unique_ptr<void, decltype(&cudaFree)> owner(ptr, cudaFree);
    checked(cudaMemcpy(ptr, values.data(), bytes, cudaMemcpyHostToDevice));
    return owner;
  };
  auto x = upload(lhs), w = upload(rhs), out = upload(result);
  constexpr auto dtype = DataType::kBFloat16;
  Tensor a(static_cast<std::uint16_t *>(x.get()) + 1, {m, k}, dtype, context.device, {1, m});
  Tensor b(static_cast<std::uint16_t *>(w.get()) + 1, {k, n}, dtype, context.device, {n, 1});
  Tensor y(out.get(), {m, n}, dtype, context.device, {n, 1});
  const Policy policy{"nvidia.cublas.gemm"};
  Contract::Attrs attrs;
  attrs.allow_split_k = false;
  require(!sdk::global_registry().can_prepare<Contract>(context, {a, b, y}, attrs, policy),
          "GEMM accepted an unsupported split-K restriction");
  attrs.allow_split_k = true;
  Stream other;
  auto plan = functional::prepare_gemm(context, a, b, y, attrs, policy);
  auto first = static_cast<cudaStream_t>(context.stream);
  for (auto stream : {first, first, other.handle, first}) {
    context.stream = stream;
    const auto bytes = result.size() * sizeof(std::uint16_t);
    checked(cudaMemsetAsync(out.get(), 0, bytes, stream));
    plan.run(context, {a, b, y});
    checked(cudaMemcpyAsync(result.data(), out.get(), bytes, cudaMemcpyDeviceToHost, stream));
    checked(cudaStreamSynchronize(stream));
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j)
        require(result[i * n + j] == rhs[1 + (i % k) * n + j], "wrong BF16 projection gradient");
  }
}
} // namespace

int main() {
  try {
    using namespace infini::ops;
    using namespace infini::ops::verification::cuda_fixture;
    checked(cudaSetDevice(0));
    int major = 0;
    checked(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
    if (major < 8) {
      std::cout << "BF16 projection requires SM80 or later\n";
      return 77;
    }
    Context context{Device(Device::Type::kNvidia, 0)};
    Stream stream;
    context.stream = stream.handle;
    check_bf16_projection(context);
    std::cout << "NVIDIA_GEMM_BF16_PROJECTION_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
