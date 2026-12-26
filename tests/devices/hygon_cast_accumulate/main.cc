#include "../cuda_eager_fixture.h"
#include <infini/ops/contracts/cast_accumulate.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <strings.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Acc = contracts::CastAccumulate;
using Word = std::uint16_t;
using D = DataType;

float decode(Word bits, D type) {
  if (type == D::kBFloat16) {
    const std::uint32_t raw = std::uint32_t(bits) << 16;
    float result;
    std::memcpy(&result, &raw, sizeof(raw));
    return result;
  }
  const int sign = bits & 0x8000 ? -1 : 1;
  const int exponent = bits >> 10 & 31;
  const int fraction = bits & 1023;
  if (exponent == 31)
    return fraction ? std::numeric_limits<float>::quiet_NaN()
                    : sign * std::numeric_limits<float>::infinity();
  return sign * std::ldexp(float(fraction + (exponent ? 1024 : 0)), exponent ? exponent - 25 : -24);
}

void verify(Context ctx, Stream &second, D type, std::size_t n,
            std::ptrdiff_t sx = 1, std::ptrdiff_t sy = 1) {
  const auto nx = n * sx + 16, ny = n * sy + 16;
  void *ptr = nullptr;
  checked(cudaMalloc(&ptr, nx * sizeof(Word)));
  std::unique_ptr<void, decltype(&cudaFree)> source(ptr, cudaFree);
  std::vector<float> initial(ny, 13.0f);
  Buffer destination(initial);
  auto args = [&](unsigned offset) -> Acc::Args {
    return {Tensor(static_cast<Word *>(source.get()) + offset, {n}, type, ctx.device, {sx}),
            Tensor(static_cast<float *>(destination.data.get()) + offset, {n}, D::kFloat32, ctx.device, {sy})};
  };
  auto &registry = sdk::global_registry();
  auto plan = registry.prepare<Acc>(ctx, args(4), {});
  require(plan.provider_id() == "hygon_dtk.hygon.arithmetic.cast_accumulate.strided", "wrong provider");
  require(plan.workspace_size_in_bytes() == 0, "unexpected workspace");

  for (unsigned offset : {4, 1}) {
    if (offset == 1) ctx.stream = second.handle;
    std::vector<Word> input(nx, 0xa55a);
    std::fill(initial.begin(), initial.end(), 13.0f);
    auto expected = initial;
    for (std::size_t i = 0; i < n; ++i) {
      const auto x = i * sx + offset, y = i * sy + offset;
      // Sweep every source encoding against signed zero, cancellation and
      // an odd FP32 mantissa, then exercise overflow and subnormals.
      input[x] = Word(i + (offset == 1 ? 97 : 0));
      const float value = decode(input[x], type);
      constexpr float limit = std::numeric_limits<float>::max();
      const float addends[] = {-0.0f, -value, 0x1.000002p0f, limit, -limit,
                               std::numeric_limits<float>::denorm_min()};
      initial[y] = addends[(i >> 16) % 6];
      expected[y] = float(double(initial[y]) + double(value));
    }
    checked(cudaMemcpy(source.get(), input.data(), nx * sizeof(Word), cudaMemcpyHostToDevice));
    destination.reset(initial);
    plan.run(ctx, args(offset));
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    std::vector<Word> readback(nx);
    checked(cudaMemcpy(readback.data(), source.get(), nx * sizeof(Word), cudaMemcpyDeviceToHost));
    require(input == readback, "modified source");
    const auto actual = destination.read();
    for (std::size_t j = 0; j < ny; ++j) {
      if (std::isnan(expected[j]) && std::isnan(actual[j])) continue;
      if (std::memcmp(&expected[j], &actual[j], sizeof(float)) != 0)
        throw std::runtime_error("FP64 reference or guard mismatch at " + std::to_string(j));
    }
  }
  std::cout << "PASS " << plan.provider_id() << " bf16=" << (type == D::kBFloat16)
            << " n=" << n << " strides=" << sx << "," << sy << std::endl;
}

// Exercise both-NaN additions against the existing strided path. A
// classification-only comparison cannot detect a swapped payload.
void nan_payload(const Context &ctx, D type) {
  constexpr std::size_t n = 65536;
  std::vector<Word> input(n);
  for (std::size_t i = 0; i < n; ++i) input[i] = Word(i);
  void *ptr = nullptr;
  checked(cudaMalloc(&ptr, n * sizeof(Word)));
  std::unique_ptr<void, decltype(&cudaFree)> source(ptr, cudaFree);
  checked(cudaMemcpy(ptr, input.data(), n * sizeof(Word), cudaMemcpyHostToDevice));
  const Tensor x(ptr, {n}, type, ctx.device);
  const std::uint32_t payload = 0x7fc12345;
  float nan;
  std::memcpy(&nan, &payload, sizeof(nan));
  Buffer dense(std::vector<float>(n, nan)), strided(std::vector<float>(2 * n, nan));
  auto run = [&](Buffer &out, std::ptrdiff_t stride) {
    Acc::Args args{x, Tensor(out.data.get(), {n}, D::kFloat32, ctx.device, {stride})};
    sdk::global_registry().prepare<Acc>(ctx, args, {}).run(ctx, args);
  };
  run(dense, 1);
  run(strided, 2);
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
  const auto a = dense.read(), b = strided.read();
  for (std::size_t i = 0; i < n; ++i)
    require(std::isnan(a[i]) && std::memcmp(&a[i], &b[2 * i], sizeof(float)) == 0,
            "NaN payload changed");
  std::cout << "PASS NaN payload bf16=" << (type == D::kBFloat16) << std::endl;
}

void invalid(const Context &ctx) {
  Buffer storage(std::vector<float>(128, 17.0f));
  const auto original = storage.read();
  auto *p = static_cast<float *>(storage.data.get());
  const Tensor x(p, {8}, D::kBFloat16, ctx.device);
  const Tensor y(p + 32, {8}, D::kFloat32, ctx.device);
  auto &registry = sdk::global_registry();
  auto plan = registry.prepare<Acc>(ctx, {x, y}, {});
  auto reject = [&](const Tensor &src, const Tensor &dst) {
    require(!registry.can_prepare<Acc>(ctx, {src, dst}, {}), "invalid preparation");
    require(!plan.run_if_supported(ctx, {src, dst}, {}), "invalid rebinding");
  };
  for (int offset : {30, 32, 38})
    reject(Tensor(p + offset, {8}, D::kBFloat16, ctx.device), y);
  reject(Tensor(p, {2, 4}, D::kBFloat16, ctx.device), y);
  reject(Tensor(p, {8}, D::kFloat32, ctx.device), y);
  reject(x, Tensor(p + 32, {8}, D::kFloat16, ctx.device));
  reject(x, Tensor(p + 32, {8}, D::kFloat32, ctx.device, {0}));
  reject(Tensor(reinterpret_cast<char *>(p) + 1, {8}, D::kFloat16, ctx.device), y);
  reject(x, Tensor(reinterpret_cast<char *>(p + 32) + 2, {8}, D::kFloat32, ctx.device));
  require(!plan.run_if_supported(ctx, {Tensor(nullptr, {8}, D::kBFloat16, ctx.device), y}, {}),
          "null execution");
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
  require(original == storage.read(), "negative case wrote output");
  std::cout << "PASS invalid views and rebinding" << std::endl;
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
  invalid(ctx);
  for (D type : {D::kBFloat16, D::kFloat16}) {
    nan_payload(ctx, type);
    for (auto n : {0, 1, 3, 4, 5, 255, 256, 257, 1023, 1024, 1025, 393217, 1048577})
      verify(ctx, second, type, n);
    verify(ctx, second, type, 4097, 2, 1);
    verify(ctx, second, type, 4097, 1, 3);
    verify(ctx, second, type, 4097, 2, 3);
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
