#include "../cuda_eager_fixture.h"
#include <infini/ops/contracts/masked_fill_scalar.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <strings.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Fill = contracts::MaskedFillScalar;
using Word = std::uint32_t;

void check_rows(Context ctx, std::size_t width) {
  constexpr std::size_t rows = 257;
  constexpr Word values[] = {0x7fa12345, 0xffc54321, 0x80000000, 0x00000000,
                             0x7f800000, 0xff800000, 0x00000001, 0x7f7fffff};
  const auto n = rows * width;
  std::vector<Word> original(n + 8), result(n + 8);
  for (std::size_t i = 0; i < original.size(); ++i)
    original[i] = i % 9 == 8 ? Word(i) : values[i % 8];
  std::vector<unsigned char> flags(rows);
  Buffer x(std::vector<float>(n + 8)), y(std::vector<float>(n + 8));
  Buffer mask(std::vector<float>(rows + 1));
  Stream second;
  const auto first = static_cast<cudaStream_t>(ctx.stream);
  auto view = [&](const Buffer &b, unsigned offset) {
    return Tensor(static_cast<Word *>(b.data.get()) + offset, {rows, width},
                  DataType::kFloat32, ctx.device);
  };
  auto args = [&](bool inplace, unsigned offset, unsigned shift) {
    Tensor m(static_cast<unsigned char *>(mask.data.get()) + shift,
             {rows, 1}, DataType::kBool, ctx.device);
    return Fill::Args{view(x, offset), m, view(inplace ? x : y, offset)};
  };
  auto plan = sdk::global_registry().prepare<Fill>(ctx, args(true, 4, 0), {0.0});
  require(plan.provider_id() == std::string("hygon.dtk.masked_fill_scalar:") + Fill::hash,
          "unexpected MaskedFillScalar provider");

  // Reuse a single plan across exact, disjoint and non-vector-aligned bindings.
  for (unsigned step = 0; step < 5; ++step) {
    const bool inplace = step != 1;
    const unsigned offset = step == 2 ? 5 : 4;
    for (std::size_t r = 0; r < rows; ++r)
      flags[r] = step == 0 ? 0 : step == 3 ? 1 : (r % 3 == 1);
    const auto a = args(inplace, offset, step % 2);
    const auto stream = step % 2 ? second.handle : first;
    ctx.stream = stream;
    checked(cudaMemcpy(x.data.get(), original.data(), x.bytes(), cudaMemcpyHostToDevice));
    checked(cudaMemsetAsync(y.data.get(), 0xa5, y.bytes(), stream));
    checked(cudaMemcpy(static_cast<unsigned char *>(mask.data.get()) + step % 2,
                       flags.data(), flags.size(), cudaMemcpyHostToDevice));
    plan.run(ctx, a);
    checked(cudaStreamSynchronize(stream));
    checked(cudaMemcpy(result.data(), (inplace ? x : y).data.get(), x.bytes(), cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < original.size(); ++i) {
      const bool inside = i >= offset && i < offset + n;
      const Word expected = inside ? (flags[(i - offset) / width] ? 0u : original[i])
                                   : (inplace ? original[i] : 0xa5a5a5a5u);
      require(result[i] == expected, "incorrect row bits or overwritten guard");
    }
    if (!inplace) {
      checked(cudaMemcpy(result.data(), x.data.get(), x.bytes(), cudaMemcpyDeviceToHost));
      require(result == original, "modified disjoint input");
    }
  }
  require(!plan.run_if_supported(ctx, {view(x, 4), args(true, 4, 0).mask, view(x, 5)}, {0.0}),
          "accepted partially overlapping output");
}

void check_attention(Context ctx, std::size_t width, bool shared, bool square) {
  constexpr std::size_t batches = 2, heads = 3;
  constexpr Word bits[] = {0x7fa12345, 0xffc54321, 0x80000000, 0x00000000,
                           0x7f800000, 0xff800000, 0x00000001, 0x7f7fffff};
  const auto n = batches * heads * width * width;
  const auto planes = shared ? 1u : heads;
  const auto cols = square ? width : 1u;
  const auto count = batches * planes * width * cols;
  Buffer x(std::vector<float>(n + 12)), y(std::vector<float>(n + 12));
  Buffer mask(std::vector<float>((count + 8) / 4));
  std::vector<Word> original(n + 12), result(n + 12);
  std::vector<unsigned char> flags(mask.bytes()), after(mask.bytes());
  for (std::size_t i = 0; i < original.size(); ++i)
    original[i] = i % 3 ? bits[i % 8] : Word(i);
  auto view = [&](const Buffer &b, unsigned shift) {
    return Tensor(static_cast<Word *>(b.data.get()) + shift, {batches, heads, width, width},
                  DataType::kFloat32, ctx.device);
  };
  auto flag_view = [&](const Buffer &b, unsigned shift) {
    return Tensor(static_cast<unsigned char *>(b.data.get()) + shift,
                  {batches, planes, width, cols}, DataType::kBool, ctx.device);
  };
  auto plan = sdk::global_registry().prepare<Fill>(
      ctx, {view(x, 4), flag_view(mask, 0), view(y, 4)}, {-0.0});
  Stream second;
  const auto first = static_cast<cudaStream_t>(ctx.stream);
  for (unsigned step = 0; step < 7; ++step) {
    const bool alias = step == 4;
    const unsigned src = step == 2 ? 5 : 4, dst = step == 3 ? 5 : 4;
    const unsigned shift = step % 2;
    for (std::size_t i = 0; i < count; ++i)
      flags[shift + i] = step == 0 ? false : step == 1 ? i / cols == count / cols - 1
                                           : step == 5 || (i * 17 + 3) % 13 < 5;
    auto &output = alias ? x : y;
    const auto stream = shift ? second.handle : first;
    ctx.stream = stream;
    checked(cudaMemcpy(x.data.get(), original.data(), x.bytes(), cudaMemcpyHostToDevice));
    checked(cudaMemcpy(mask.data.get(), flags.data(), mask.bytes(), cudaMemcpyHostToDevice));
    checked(cudaMemsetAsync(y.data.get(), 0xa5, y.bytes(), stream));
    plan.run(ctx, {view(x, src), flag_view(mask, shift), view(output, dst)});
    checked(cudaStreamSynchronize(stream));
    checked(cudaMemcpy(result.data(), output.data.get(), output.bytes(), cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < result.size(); ++i) {
      Word expected = alias ? original[i] : 0xa5a5a5a5u;
      if (i >= dst && i < dst + n) {
        const auto j = i - dst;
        const auto plane = j / (width * width);
        const auto row = (shared ? plane / heads : plane) * width + j / width % width;
        expected = flags[shift + row * cols + j % cols] ? 0x80000000u : original[src + j];
      }
      require(result[i] == expected, "incorrect attention value or guard");
    }
    if (!alias) {
      checked(cudaMemcpy(result.data(), x.data.get(), x.bytes(), cudaMemcpyDeviceToHost));
      require(result == original, "modified attention input");
    }
    checked(cudaMemcpy(after.data(), mask.data.get(), mask.bytes(), cudaMemcpyDeviceToHost));
    require(after == flags, "modified mask or guard");
  }
  require(!plan.run_if_supported(ctx, {view(x, 4), flag_view(mask, 0), view(x, 8)}, {-0.0}),
          "accepted aligned partial overlap");
  require(!plan.run_if_supported(ctx, {view(x, 8), flag_view(mask, 0), view(x, 4)}, {-0.0}),
          "accepted reverse partial overlap");
  require(!plan.run_if_supported(ctx, {view(x, 4), flag_view(y, 17), view(y, 4)}, {-0.0}),
          "accepted mask overlapping output");
}
} // namespace

int main(int argc, char **argv) {
  require(argc == 2, "usage: hygon_masked_fill_rows pci-bdf");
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
  for (auto width : {1028u, 4095u, 4096u, 4097u}) check_rows(ctx, width);
  for (auto width : {256u, 257u, 260u}) {
    check_attention(ctx, width, false, false);
    check_attention(ctx, width, true, false);
    check_attention(ctx, width, true, true);
  }
  std::cout << "PASS Hygon MaskedFillScalar rows, rebinding, tails and overlap\n";
}
