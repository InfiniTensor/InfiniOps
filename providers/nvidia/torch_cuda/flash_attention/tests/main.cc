#include <infini/ops/contracts/flash_attn_varlen_func.h>
#include "../../../../../tests/devices/cuda_device_fixture.h"
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using F = contracts::FlashAttnVarlenFunc;
constexpr auto dense = "nvidia.torch_cuda.flash_attn_dense";
constexpr auto packed = "nvidia.torch_cuda.flash_attn_varlen_func";
constexpr std::size_t n = 257, h = 2, d = 72;
constexpr auto bf = DataType::kBFloat16;
const Device device(Device::Type::kNvidia, 0);

struct Storage {
  static constexpr auto count = n * h * d;
  Buffer buffer{std::vector<float>(count / 2 + 1)};
  explicit Storage(std::uint16_t value) {
    std::vector<std::uint16_t> words(count + 2, value);
    words[count] = words[count + 1] = 0xabcd;
    checked(cudaMemcpy(buffer.data.get(), words.data(), buffer.bytes(), cudaMemcpyHostToDevice));
  }
  Tensor view() const { return {buffer.data.get(), {n, h, d}, bf, device}; }
  void verify(std::uint16_t expected) const {
    std::vector<std::uint16_t> words(count + 2);
    checked(cudaMemcpy(words.data(), buffer.data.get(), buffer.bytes(), cudaMemcpyDeviceToHost));
    require(words[count] == 0xabcd && words[count + 1] == 0xabcd, "tail guard");
    require(std::all_of(words.begin(), words.begin() + count,
                        [=](auto value) { return value == expected; }), "incorrect BF16 attention");
  }
};

void exercise() {
  const auto &r = sdk::global_registry();
  Stream first, second;
  Context ctx(device);
  ctx.stream = first.handle;
  Storage q(0), k(0), v(0x3f80), next(0x4000), out(0), dest(0);
  Buffer prefix({0.f, 0.f, 0.f}), logs(std::vector<float>(h * n + 1, -1.f));
  auto set = [&](std::int32_t cut) {
    const std::int32_t offsets[] = {0, cut, n};
    checked(cudaMemcpy(prefix.data.get(), offsets, sizeof(offsets), cudaMemcpyHostToDevice));
  };
  set(n);
  Tensor cu(prefix.data.get(), {2}, DataType::kInt32, device);
  const F::Attrs at{n, n, std::nullopt, false, {-1, -1}};
  F::Args a{q.view(), k.view(), v.view(), cu, cu, out.view()};
  checked(cudaDeviceSynchronize());
  auto plan = r.prepare<F>(ctx, a, at, {dense});
  require(plan.provider_id() == dense, "dense ID");
  plan.run(ctx, a);
  checked(cudaStreamSynchronize(first.handle));
  out.verify(0x3f80);
  const auto ambient = c10::cuda::getStreamFromExternal(first.handle, 0);
  const c10::cuda::CUDAStreamGuard guard(ambient);
  ctx.stream = second.handle;
  auto b = a;
  b.v.data() = next.buffer.data.get();
  b.out.data() = dest.buffer.data.get();
  plan.run(ctx, b);
  checked(cudaStreamSynchronize(second.handle));
  require(c10::cuda::getCurrentCUDAStream() == ambient, "lost ambient stream");
  dest.verify(0x4000);
  out.verify(0x3f80);
  auto missing = b;
  missing.q.data() = nullptr;
  require(!plan.run_if_supported(ctx, missing, at), "null Q");
  auto alias = b;
  alias.out.data() = b.q.data();
  require(!plan.run_if_supported(ctx, alias, at), "aliased out");
  auto misaligned = b;
  misaligned.q.data() = static_cast<char *>(b.q.data()) + 2;
  require(!plan.run_if_supported(ctx, misaligned, at), "unaligned rebind");
  Tensor strided(a.q.data(), {n, h, d}, bf, device, {d, n * d, 1});
  F::Args wrong{strided, a.k, a.v, cu, cu, a.out};
  require(!r.can_prepare<F>(ctx, wrong, at, {packed}), "noncontiguous input");
  auto window = at;
  window.window_size = {4, 0};
  require(!r.can_prepare<F>(ctx, a, window, {dense}), "window");
  Graph graph;
  capture_graph(graph, second.handle, [&] {
    require(!plan.run_if_supported(ctx, b, at), "capturing stream");
  });
  CUcontext other{};
  require(cuCtxCreate(&other, 0, 0) == CUDA_SUCCESS, "secondary context");
  require(!plan.run_if_supported(ctx, b, at), "mismatched stream context");
  ctx.stream = nullptr;
  require(!r.can_prepare<F>(ctx, b, at, {packed}), "secondary context");
  require(cuCtxDestroy(other) == CUDA_SUCCESS, "destroy secondary context");
  ctx.stream = second.handle;
  dest.verify(0x4000);
  Tensor cuts(prefix.data.get(), {3}, DataType::kInt32, device);
  F::Args segments{q.view(), k.view(), next.view(), cuts, cuts, out.view()};
  segments.softmax_lse.emplace(logs.data.get(), Tensor::Shape{h, n}, DataType::kFloat32, device);
  require(!r.can_prepare<F>(ctx, segments, at, {dense}), "packed inference as dense");
  const auto automatic = r.can_prepare<F>(ctx, segments, at);
  if (automatic)
    require(r.prepare<F>(ctx, segments, at).provider_id() != packed, "implicit training route");
  auto train = r.prepare<F>(ctx, segments, at, {packed});
  require(train.provider_id() == packed, "packed ID");
  for (int cut : {1, 129}) {
    set(cut);
    checked(cudaDeviceSynchronize());
    train.run(ctx, segments);
    checked(cudaStreamSynchronize(second.handle));
    out.verify(0x4000);
    const auto values = logs.read();
    for (std::size_t i = 0; i < n * h; ++i) {
      const auto length = i % n < std::size_t(cut) ? cut : n - cut;
      require(std::abs(values[i] - std::log(float(length))) <= 1e-6f, "segmented LSE");
    }
    require(values.back() == -1.f, "LSE guard");
  }
  auto misaligned_lse = segments;
  misaligned_lse.softmax_lse->data() = static_cast<char *>(logs.data.get()) + 2;
  require(!train.run_if_supported(ctx, misaligned_lse, at), "unaligned LSE");
  // Rebind only the key prefix. The first 129 queries now have no keys.
  Buffer empty({0.f, 0.f, 0.f});
  const std::int32_t offsets[] = {0, 0, n};
  checked(cudaMemcpy(empty.data.get(), offsets, sizeof(offsets), cudaMemcpyHostToDevice));
  segments.cu_seqlens_k.data() = empty.data.get();
  checked(cudaDeviceSynchronize());
  train.run(ctx, segments);
  checked(cudaStreamSynchronize(second.handle));
  const auto values = logs.read();
  std::vector<std::uint16_t> words(Storage::count + 2);
  checked(cudaMemcpy(words.data(), out.buffer.data.get(), out.buffer.bytes(), cudaMemcpyDeviceToHost));
  for (std::size_t i = 0; i < n * h; ++i) {
    const bool masked = i % n < 129;
    require(masked ? values[i] == std::numeric_limits<float>::infinity()
                   : std::abs(values[i] - std::log(float(n))) <= 1e-6f, "empty KV LSE");
    for (std::size_t j = 0; j < d; ++j)
      require(words[i * d + j] == (i / h < 129 ? 0 : 0x4000), "empty KV output");
  }
  require(words[Storage::count] == 0xabcd && values.back() == -1.f, "empty KV tail");
  std::cout << "PASS " << plan.provider_id() << " " << train.provider_id() << '\n';
}
} // namespace

int main() try {
  int count = 0;
  checked(cudaGetDeviceCount(&count));
  require(count == 1, "expose one GPU");
  checked(cudaSetDevice(0));
  exercise();
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
