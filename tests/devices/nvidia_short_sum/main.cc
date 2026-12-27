#include <infini/ops/contracts/sum.h>
#include "../cuda_device_fixture.h"

#include <cstdint>
#include <iostream>
#include <vector>

using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;

namespace {
void exercise(Context &ctx, Context &rebound, std::size_t n, std::int64_t stride) {
  const auto step = static_cast<std::size_t>(stride);
  std::vector<float> data(3 + n * step, -37.f);
  for (std::size_t i = 0; i < n; ++i) data[1 + step * i] = 1.f;
  float expected = static_cast<float>(n);
  if (n >= 3 && n <= 256 && stride) {
    data[1] = 0x1p24f;
    data[1 + step * (n - 1)] = -0x1p24f;
    expected -= 2.f;
  }
  const std::vector<float> initial{-17.f, -19.f, -23.f};
  Buffer a(data), b(data), y(initial), z(initial);
  auto ptr = [](const Buffer &buf) { return static_cast<float *>(buf.data.get()) + 1; };
  auto input = [&](const Buffer &buf) {
    return Tensor(ptr(buf), {1, n, 1}, DataType::kFloat32, ctx.device, {0, stride, 1});
  };
  auto output = [&](const Buffer &buf) {
    return Tensor(ptr(buf), {1, 1}, DataType::kFloat32, ctx.device);
  };
  auto x = input(a), u = input(b), dst = output(y), v = output(z);
  auto plan = functional::prepare_sum(ctx, x, dst, {std::vector<std::int64_t>{1}, false});
  require(plan.capture_safe() && !plan.workspace_size_in_bytes(), "unexpected workspace or capture");
  verify_single_kernel_graph(static_cast<cudaStream_t>(rebound.stream), z, initial,
                             {-17.f, expected, -23.f}, [&] { plan.run(rebound, {u, v}); });
  require(a.read() == data && b.read() == data && y.read() == initial, "unexpected write");
}
} // namespace

int main() {
  checked(cudaSetDevice(0));
  Stream first, second;
  Context ctx{Device(Device::Type::kNvidia, 0)}, other{ctx.device};
  ctx.stream = first.handle;
  other.stream = second.handle;
  for (auto n : {1, 2, 3, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257})
    for (auto stride : {0, 1, 3, 17}) exercise(ctx, other, n, stride);
  std::cout << "PASS NVIDIA short scalar sum, graph replay and rebinding\n";
}
