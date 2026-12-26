#include <infini/ops/contracts/max_dim.h>
#include "../cuda_eager_fixture.h"

#include <cstdint>
#include <iostream>
#include <string>
#include <strings.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Op = contracts::MaxDim;
using Word = std::uint32_t;

auto allocate(std::size_t bytes) {
  void *ptr = nullptr;
  checked(cudaMalloc(&ptr, bytes));
  return std::unique_ptr<void, decltype(&cudaFree)>(ptr, cudaFree);
}

// Cross lane, group and block-stride boundaries. Expected values are the
// original words, including the first zero sign and the first NaN payload.
void check(const Context &ctx, std::size_t width) {
  const Word inf = 0x7f800000, ninf = 0xff800000;
  struct Row {
    std::size_t first;
    Word winner, later;
  };
  const Row cases[] = {
      {0, ninf, ninf}, {3, 0x80000000, 0}, {31, 0, 0x80000000},
      {63, 0x7f800123, 0xffc04567}, {255, 0xffc01234, 0x7f800089},
      {256, 0x00000001, 0}, {1023, 0x80000001, 0x80000002},
      {width - 2, 0x7f7fffff, 0x7f7fffff}, {width - 1, inf, inf},
  };
  constexpr std::size_t rows = sizeof(cases) / sizeof(Row);
  const auto n = rows * width;
  constexpr auto fp = DataType::kFloat32;
  auto x = allocate((n + 1) * sizeof(Word));
  auto v = allocate(rows * sizeof(Word));
  auto i = allocate(rows * sizeof(std::int64_t));
  auto args = [&](std::size_t offset) -> Op::Args {
    return {{static_cast<Word *>(x.get()) + offset, {rows, width}, fp, ctx.device},
            {v.get(), {rows, 1}, fp, ctx.device},
            {i.get(), {rows, 1}, DataType::kInt64, ctx.device}};
  };
  auto plan = sdk::global_registry().prepare<Op>(ctx, args(0), {1, true});
  require(plan.provider_id() == std::string("hygon.dtk.max_dim:") + Op::hash, "MaxDim provider");
  require(plan.workspace_size_in_bytes() == 0, "unexpected workspace");

  // Reuse one Plan on both 16-byte and only 4-byte aligned input addresses.
  auto stream = static_cast<cudaStream_t>(ctx.stream);
  for (unsigned offset : {0u, 1u}) {
    std::vector<Word> input(n + 1, ninf);
    for (std::size_t r = 0; r < rows; ++r) {
      auto *line = input.data() + offset + r * width;
      const auto &row = cases[r];
      if (r == 3 || r == 4) line[0] = inf;
      line[row.first] = row.winner;
      if (row.first + 1 < width) line[row.first + 1] = line[width - 1] = row.later;
    }
    checked(cudaMemcpyAsync(x.get(), input.data(), input.size() * sizeof(Word),
                            cudaMemcpyHostToDevice, stream));
    checked(cudaMemsetAsync(i.get(), 0xff, rows * sizeof(std::int64_t), stream));
    checked(cudaMemsetAsync(v.get(), 0xaa, rows * sizeof(Word), stream));
    plan.run(ctx, args(offset));
    checked(cudaStreamSynchronize(stream));
    Word values[rows];
    std::int64_t indices[rows];
    checked(cudaMemcpy(values, v.get(), sizeof(values), cudaMemcpyDeviceToHost));
    checked(cudaMemcpy(indices, i.get(), sizeof(indices), cudaMemcpyDeviceToHost));
    for (std::size_t r = 0; r < rows; ++r) {
      require(values[r] == cases[r].winner, "MaxDim value bits");
      require(indices[r] == static_cast<std::int64_t>(cases[r].first), "MaxDim first index");
    }
  }
}
} // namespace

int main(int argc, char **argv) try {
  require(argc == 2, "usage: hygon_max_dim PCI_BUS_ID");
  int count = 0;
  checked(cudaGetDeviceCount(&count));
  require(count == 1, "expected a single visible device");
  char bus[64]{};
  checked(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0));
  require(strcasecmp(bus, argv[1]) == 0, "unexpected PCI address");
  checked(cudaSetDevice(0));
  Stream stream;
  Context ctx(Device(Device::Type::kHygon, 0));
  ctx.stream = stream.handle;
  for (auto width : {4095, 4096, 4097}) check(ctx, width);
  std::cout << "HYGON_MAX_DIM_PASSED " << bus << '\n';
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
