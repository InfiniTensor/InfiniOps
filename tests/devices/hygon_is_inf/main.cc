#include "../cuda_eager_fixture.h"
#include <infini/ops/contracts/is_inf.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <strings.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Op = contracts::IsInf;
using Word = std::uint32_t;

void check(Context ctx, std::size_t n) {
  constexpr Word patterns[] = {
      0x7f800000, 0x7f800001, 0xff800000, 0xffc12345,
      0x80000000, 0, 0x7f7fffff, 0xff7fffff,
      1, 0x807fffff, 0x00800000, 0x7fc00000, 0xff800001};
  Buffer x(std::vector<float>(n + 12)), y(std::vector<float>((n + 15) / 4));
  auto *words = static_cast<Word *>(x.data.get());
  auto *bytes = static_cast<unsigned char *>(y.data.get());
  auto args = [&](unsigned shift, unsigned offset) {
    return Op::Args{Tensor(words + shift, {n, 1}, DataType::kFloat32, ctx.device),
                    Tensor(bytes + offset, {n, 1}, DataType::kBool, ctx.device)};
  };
  auto plan = sdk::global_registry().prepare<Op>(ctx, args(4, 4), {});
  require(plan.provider_id() == "hygon.dtk.is_inf", "IsInf provider");
  const auto first = static_cast<cudaStream_t>(ctx.stream);
  Stream second;
  std::vector<Word> input(x.count), after(x.count);
  std::vector<unsigned char> reference(y.bytes()), output(y.bytes());

  // Change the alignment of each buffer independently and return to aligned bindings.
  constexpr unsigned offsets[][2] = {{4, 4}, {5, 4}, {6, 4}, {7, 4},
                                     {4, 5}, {4, 6}, {4, 7}, {5, 7}, {8, 8}};
  unsigned step = 0;
  for (const auto &offset : offsets) {
    const auto stream = step % 2 ? second.handle : first;
    ctx.stream = stream;
    const auto a = args(offset[0], offset[1]);
    std::fill(input.begin(), input.end(), 0xdeadbeefu);
    std::fill(reference.begin(), reference.end(), 0xa5);
    for (std::size_t i = 0; i < n; ++i) {
      const Word bits = i + 1 == n ? 0xff800000u : patterns[(i + step) % 13];
      input[i + offset[0]] = bits;
      reference[i + offset[1]] = bits == 0x7f800000u || bits == 0xff800000u;
    }
    checked(cudaMemcpy(x.data.get(), input.data(), x.bytes(), cudaMemcpyHostToDevice));
    checked(cudaMemsetAsync(y.data.get(), 0xa5, y.bytes(), stream));
    plan.run(ctx, a);
    checked(cudaStreamSynchronize(stream));
    checked(cudaMemcpy(output.data(), bytes, y.bytes(), cudaMemcpyDeviceToHost));
    checked(cudaMemcpy(after.data(), words, x.bytes(), cudaMemcpyDeviceToHost));
    require(input == after, "IsInf modified input or guard");
    require(output == reference, "IsInf bool bytes or guard mismatch");
    ++step;
  }
  for (auto start : {words + 4, words + 4 + n - 1}) {
    Tensor alias(start, {n, 1}, DataType::kBool, ctx.device);
    require(!plan.run_if_supported(ctx, {args(4, 4).input, alias}, {}), "accepted overlap");
  }
}
} // namespace

int main(int argc, char **argv) {
  require(argc == 2, "usage: hygon_is_inf pci-bdf");
  int count = 0;
  char bus[64] = {};
  checked(cudaGetDeviceCount(&count));
  require(count == 1, "expected one visible Hygon device");
  checked(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0));
  require(strcasecmp(bus, argv[1]) == 0, "unexpected PCI device");
  checked(cudaSetDevice(0));
  Stream stream;
  Context ctx(Device(Device::Type::kHygon, 0));
  ctx.stream = stream.handle;
  for (auto n : {1, 3, 4, 5, 65536, 1048572, 1048575, 1048576, 1048577,
                 1048578, 1048579, 1048580, 8388612})
    check(ctx, n);
  std::cout << "PASS Hygon IsInf byte guards, tails, rebinding and overlap\n";
}
