#include <infini/ops/contracts/silu_and_mul_staged.h>
#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <strings.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Op = contracts::SiluAndMulStaged;
using Bits = std::uint16_t;
constexpr auto bf16 = DataType::kBFloat16;
static_assert(Op::version == 2);

auto allocate(std::size_t count) {
  void *p = nullptr;
  checked(cudaMalloc(&p, count * sizeof(Bits)));
  return std::unique_ptr<Bits, decltype(&cudaFree)>(static_cast<Bits *>(p), cudaFree);
}

void exercise(const Context &first, const Context &second, std::size_t rows, std::size_t width) {
  const auto n = rows * width;
  std::vector<Bits> input(3 * n + 32), output(n + 32), expected(n);
  auto x = allocate(input.size()), y = allocate(output.size());
  auto args = [&](unsigned a, unsigned b) {
    return Op::Args{Tensor(x.get() + a, {rows, 2 * width}, bf16, first.device),
                    Tensor(y.get() + b, {rows, width}, bf16, first.device)};
  };
  auto &registry = sdk::global_registry();
  auto plan = registry.prepare<Op>(first, args(8, 8), {});
  if (n) {
    require(plan.provider_id() == "hygon.dtk.silu_and_mul_staged.v2", "wrong provider");
    require(plan.workspace_size_in_bytes() == 0, "unexpected scratch");
  }
  auto other = registry.prepare<Op>(second, args(8, 8), {});
  auto run = [&](unsigned a, unsigned b, bool reference, bool alternate) {
    std::fill(input.begin(), input.end(), 0xa5a5);
    for (std::size_t i = 0; i < n; ++i) {
      const auto j = a + i + (i / width) * width;
      // The first 65536 gates cover every BF16 bit pattern, including sNaNs.
      input[j] = Bits(i);
      input[j + width] = Bits(i * 40503u + 1);
      if (i >= 65536 || n <= 65536) {
        input[j] = 0x3f00; // 0.5
        input[j + width] = 0x3fc0; // 1.5
      }
    }
    checked(cudaMemcpy(x.get(), input.data(), input.size() * sizeof(Bits), cudaMemcpyHostToDevice));
    checked(cudaMemset(y.get(), reference ? 0x55 : 0xcc, output.size() * sizeof(Bits)));
    const auto &ctx = alternate ? second : first;
    (alternate ? other : plan).run(ctx, args(a, b));
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    checked(cudaMemcpy(output.data(), y.get(), output.size() * sizeof(Bits), cudaMemcpyDeviceToHost));
    std::vector<Bits> after(input.size());
    checked(cudaMemcpy(after.data(), x.get(), after.size() * sizeof(Bits), cudaMemcpyDeviceToHost));
    require(after == input, "input or guard modified");
    for (std::size_t i = 0; i < output.size(); ++i) {
      if (i < b || i >= b + n) {
        require(output[i] == (reference ? 0x5555 : 0xcccc), "output guard modified");
        continue;
      }
      // BF16(SiLU(0.5)) = 0.310546875. Rounding only once gives 0.466796875.
      if (i - b >= 65536 || n <= 65536)
        require(output[i] == 0x3eee, "missing intermediate SiLU rounding");
      if (reference) expected[i - b] = output[i];
      else require(output[i] == expected[i - b], "BF16 bits changed on rebind");
    }
  };
  run(9, 9, true, false);
  run(8, 8, false, false);
  run(9, 8, false, false);
  run(8, 9, false, false);
  run(16, 16, false, true);
  run(16, 16, false, false);
  if (!n) return;
  for (auto offset : {std::size_t(0), n, 2 * n - 1}) {
    Tensor alias(x.get() + 8 + offset, {rows, width}, bf16, first.device);
    require(!plan.run_if_supported(first, {args(8, 8).input, alias}, {}), "accepted alias");
  }
  auto bad = args(8, 8);
  const auto odd = reinterpret_cast<char *>(x.get()) + 1;
  Tensor misaligned(odd, {rows, 2 * width}, bf16, first.device);
  require(!plan.run_if_supported(first, {misaligned, bad.out}, {}), "accepted byte offset");
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: hygon_silu_and_mul_staged PCI_BDF");
    int count = 0;
    char bus[64]{};
    checked(cudaGetDeviceCount(&count));
    require(count == 1, "isolate one device");
    checked(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0));
    require(strcasecmp(bus, argv[1]) == 0, "unexpected PCI device");
    checked(cudaSetDevice(0));
    Stream a, b;
    Context first(Device(Device::Type::kHygon, 0)), second(first.device);
    first.stream = a.handle;
    second.stream = b.handle;
    exercise(first, second, 0, 10240);
    exercise(first, second, 3, 0);
    for (unsigned width : {511, 512, 10239, 10240, 10241})
      exercise(first, second, 9, width);
    exercise(first, second, 323, 10240);
    std::cout << "PASS staged SiLU BF16 " << bus << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
