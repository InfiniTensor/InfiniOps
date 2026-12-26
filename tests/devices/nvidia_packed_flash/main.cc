// Installed native SDK with --with-flash-backward, BF16 bin 96.
// The non-tile-aligned uniform case has an analytic VJP for all three inputs.
#include <infini/ops/contracts/flash_attn_varlen_backward.h>
#include <infini/ops/contracts/flash_attn_varlen_func.h>

#include "../cuda_eager_fixture.h"
#include <cuda.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using F = contracts::FlashAttnVarlenFunc;
using B = contracts::FlashAttnVarlenBackward;
constexpr std::size_t rows = 129, heads = 2, width = 72;
const Device device(Device::Type::kNvidia, 0);

template<class Call> void rejects(Call call) {
  try {
    call();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("invalid live binding accepted");
}

struct Packed {
  static constexpr auto count = rows * heads * width;
  static constexpr std::uint16_t guard = 0xbeef;
  Buffer storage{std::vector<float>(count / 2 + 1)};
  explicit Packed(std::uint16_t value = guard) {
    std::vector<std::uint16_t> bits(count + 2, value);
    bits[count] = bits[count + 1] = guard;
    checked(cudaMemcpy(storage.data.get(), bits.data(), storage.bytes(), cudaMemcpyHostToDevice));
  }
  Tensor view() const { return {storage.data.get(), {rows, heads, width}, DataType::kBFloat16, device}; }
  void check(std::uint16_t expected) const {
    std::vector<std::uint16_t> bits(count + 2);
    checked(cudaMemcpy(bits.data(), storage.data.get(), storage.bytes(), cudaMemcpyDeviceToHost));
    require(bits[count] == guard && bits[count + 1] == guard, "overwrote packed row tail");
    require(std::all_of(bits.begin(), bits.begin() + count, [=](auto x) { return x == expected; }),
            "incorrect BF16 uniform attention or VJP");
  }
};

// A valid stream in a different context on the same device must never be used.
struct ForeignStream {
  CUcontext context{};
  CUstream stream{};
  ForeignStream() {
    CUdevice id;
    require(cuDeviceGet(&id, 0) == CUDA_SUCCESS, "missing device");
#if CUDA_VERSION >= 13000
    require(cuCtxCreate(&context, nullptr, 0, id) == CUDA_SUCCESS, "create foreign context");
#else
    require(cuCtxCreate(&context, 0, id) == CUDA_SUCCESS, "create foreign context");
#endif
    CUcontext popped;
    require(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS &&
            cuCtxPopCurrent(&popped) == CUDA_SUCCESS && popped == context, "create foreign stream");
  }
  ~ForeignStream() { cuCtxDestroy(context); }
};

void exercise() {
  const auto &registry = sdk::global_registry();
  Stream first, second;
  Context ctx(device);
  ctx.stream = first.handle;
  constexpr std::uint16_t one = 0x3f80, two = 0x4000;
  Packed q(0), k(0), v(one), replacement(two), out, next, grad(one), dq, dk, dv;
  Buffer prefix({0.f, 0.f});
  const std::int32_t offsets[] = {0, rows};
  checked(cudaMemcpy(prefix.data.get(), offsets, sizeof(offsets), cudaMemcpyHostToDevice));
  Tensor cu(prefix.data.get(), {2}, DataType::kInt32, device);
  Buffer logs(std::vector<float>(heads * rows + 1, -17.f));
  Tensor lse(logs.data.get(), {heads, rows}, DataType::kFloat32, device);
  F::Args a{q.view(), k.view(), v.view(), cu, cu, out.view()};
  const F::Attrs attrs{rows, rows, std::nullopt, false, {-1, -1}};
  auto inference = registry.prepare<F>(ctx, a, attrs);
  require(inference.provider_id() == "nvidia.flashattention.flash_attn_varlen_func", "forward routing");
  const auto bytes = inference.workspace_size_in_bytes();
  require(bytes >= heads * rows * sizeof(float) && bytes < heads * rows * sizeof(float) + 256,
          "expected just aligned LSE scratch");
  Buffer scratch(std::vector<float>(bytes / 4, 0.f));
  ctx.workspace_size_in_bytes = bytes;
  ctx.workspace = q.storage.data.get();
  rejects([&] { inference.run(ctx, a); });
  ctx.workspace = scratch.data.get();
  --ctx.workspace_size_in_bytes;
  rejects([&] { inference.run(ctx, a); });
  ++ctx.workspace_size_in_bytes;
  auto missing = a;
  missing.q.data() = nullptr;
  rejects([&] { inference.run(ctx, missing); });
  auto alias = a;
  alias.out.data() = a.q.data();
  rejects([&] { inference.run(ctx, alias); });
  checked(cudaDeviceSynchronize());
  inference.run(ctx, a);
  checked(cudaStreamSynchronize(first.handle));
  out.check(one);
  ctx.stream = second.handle;
  auto rebound = a;
  rebound.v.data() = replacement.storage.data.get();
  rebound.out.data() = next.storage.data.get();
  inference.run(ctx, rebound);
  checked(cudaStreamSynchronize(second.handle));
  next.check(two);
  out.check(one);
  ctx.workspace = nullptr;
  ctx.workspace_size_in_bytes = 0;
  a.softmax_lse.emplace(lse);
  auto forward = registry.prepare<F>(ctx, a, attrs);
  require(!forward.workspace_size_in_bytes(), "saved LSE must not be allocated twice");
  auto invalid = a;
  invalid.softmax_lse->data() = static_cast<char *>(logs.data.get()) + 2;
  require(!registry.can_prepare<F>(ctx, invalid, attrs), "unaligned LSE accepted");
  forward.run(ctx, a);
  checked(cudaStreamSynchronize(second.handle));
  const auto values = logs.read();
  require(values.back() == -17.f, "LSE tail overwritten");
  for (std::size_t i = 0; i < heads * rows; ++i)
    require(std::abs(values[i] - std::log(float(rows))) <= 1e-6f, "bad LSE");
  B::Args b{a.q, a.k, a.v, cu, cu, a.out, lse, grad.view(), dq.view(), dk.view(), dv.view()};
  const B::Attrs at{rows, rows, std::nullopt, false, {-1, -1}};
  auto backward = registry.prepare<B>(ctx, b, at);
  require(backward.provider_id() == "nvidia.flashattention.flash_attn_varlen_backward", "VJP routing");
  const auto budget = backward.workspace_size_in_bytes();
  require(budget > 0 && budget <= (rows + 128) * heads * 97 * 4 + 512, "unexpected VJP scratch");
  Buffer temp(std::vector<float>(budget / 4, 0.f));
  ctx.workspace_size_in_bytes = budget;
  ctx.workspace = q.storage.data.get();
  rejects([&] { backward.run(ctx, b); });
  ctx.workspace = temp.data.get();
  ForeignStream foreign;
  ctx.stream = foreign.stream;
  rejects([&] { forward.run(ctx, a); });
  rejects([&] { backward.run(ctx, b); });
  ctx.stream = first.handle;
  checked(cudaDeviceSynchronize());
  backward.run(ctx, b);
  checked(cudaStreamSynchronize(first.handle));
  dq.check(0);
  dk.check(0);
  dv.check(one);
  q.check(0);
  k.check(0);
  v.check(one);
  grad.check(one);
  out.check(one);
  // Two equal weights give exact BF16 midpoints on both sides of a tie.
  // Put NaN and infinities in separate V lanes of the same two-token segment.
  std::vector<std::uint16_t> bits(Packed::count, one);
  bits[1] = one + 1;
  bits[2] = 0x7fc0;
  bits[3] = 0x7f80;
  bits[4] = 0xff80;
  bits[heads * width] = one + 1;
  bits[heads * width + 1] = one + 2;
  Buffer starts(std::vector<float>(3));
  Buffer keys(std::vector<float>(3));
  const std::int32_t split[] = {0, 2, rows};
  checked(cudaMemcpy(starts.data.get(), split, sizeof(split), cudaMemcpyHostToDevice));
  checked(cudaMemcpy(keys.data.get(), split, sizeof(split), cudaMemcpyHostToDevice));
  checked(cudaMemcpy(v.storage.data.get(), bits.data(), bits.size() * sizeof(bits.front()), cudaMemcpyHostToDevice));
  F::Args segmented{a.q, a.k, a.v, Tensor(starts.data.get(), {3}, DataType::kInt32, device),
                    Tensor(keys.data.get(), {3}, DataType::kInt32, device), a.out};
  segmented.softmax_lse.emplace(lse);
  auto segments = registry.prepare<F>(ctx, segmented, attrs);
  checked(cudaDeviceSynchronize());
  segments.run(ctx, segmented);
  checked(cudaStreamSynchronize(first.handle));
  checked(cudaMemcpy(bits.data(), out.storage.data.get(), bits.size() * sizeof(bits.front()), cudaMemcpyDeviceToHost));
  for (std::size_t row = 0; row < 2; ++row) {
    const auto offset = row * heads * width;
    require(bits[offset] == one && bits[offset + 1] == one + 2, "BF16 ties must round to even");
    require((bits[offset + 2] & 0x7fff) > 0x7f80 &&
            bits[offset + 3] == 0x7f80 && bits[offset + 4] == 0xff80, "nonfinite V lanes changed");
  }
  require(std::all_of(bits.begin() + 2 * heads * width, bits.end(), [=](auto x) { return x == one; }),
          "nonfinite input leaked across sequences");

  // Replay with a nonempty Q and empty K, followed by an empty Q.
  const std::int32_t left[] = {0, rows, rows}, right[] = {0, 0, rows};
  checked(cudaMemcpy(starts.data.get(), left, sizeof(left), cudaMemcpyHostToDevice));
  checked(cudaMemcpy(keys.data.get(), right, sizeof(right), cudaMemcpyHostToDevice));
  checked(cudaDeviceSynchronize());
  segments.run(ctx, segmented);
  checked(cudaStreamSynchronize(first.handle));
  out.check(0);
  const auto empty = logs.read();
  require(empty.back() == -17.f && std::all_of(empty.begin(), empty.end() - 1,
          [](float x) { return std::isinf(x) && x > 0; }), "empty rows require positive infinity LSE");
  std::cout << inference.provider_id() << " " << backward.provider_id() << " PASS\n";
}
} // namespace

int main() {
  try {
    checked(cudaSetDevice(0));
    exercise();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
