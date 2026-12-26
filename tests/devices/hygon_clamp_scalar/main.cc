#include <infini/ops/contracts/clamp_scalar.h>
#include "../cuda_eager_fixture.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <strings.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Op = contracts::ClampScalar;
using Word = std::uint32_t;
constexpr auto fp = DataType::kFloat32;
constexpr double inf = std::numeric_limits<double>::infinity();

auto allocate(std::size_t bytes) {
  void *ptr = nullptr;
  checked(cudaMalloc(&ptr, bytes));
  return std::unique_ptr<void, decltype(&cudaFree)>(ptr, cudaFree);
}

// Compare in double after rounding the bounds. Preserve the original word
// on ties and unordered input, including signaling NaNs and negative zero.
Word reference(Word bits, Op::Attrs bounds) {
  if ((bits & 0x7fffffffU) > 0x7f800000U) return bits;
  float x;
  std::memcpy(&x, &bits, sizeof(x));
  const float lo = static_cast<float>(bounds.lower);
  const float hi = static_cast<float>(bounds.upper);
  if (double(x) < lo) x = lo;
  if (double(x) > hi) x = hi;
  std::memcpy(&bits, &x, sizeof(bits));
  return bits;
}

void check(const sdk::Registry &registry, const Context &ctx, const Context &other, std::size_t n, Op::Attrs bounds) {
  constexpr Word cases[] = {
      0, 0x80000000, 0x7f800000, 0xff800000, 0x7f7fffff, 0xff7fffff,
      1, 0x80000001, 0x007fffff, 0x807fffff, 0x00800000, 0x80800000,
      0x7f800123, 0xff800123, 0x7fc12345, 0xffc12345, 0xbf800000, 0x3f800000,
      0x3f800001, 0xbf800001, 0x3f7fffff, 0xbf7fffff, 0xc0000000, 0x40000000};
  const auto bytes = (n + 16) * sizeof(Word);
  auto src = allocate(bytes);
  auto dst = allocate(bytes);
  auto *x = static_cast<Word *>(src.get()) + 4;
  auto *y = static_cast<Word *>(dst.get()) + 4;
  auto bind = [&](Word *in, Word *out) -> Op::Args {
    return {{in, {n, 1}, fp, ctx.device}, {out, {n, 1}, fp, ctx.device}};
  };
  const auto args = bind(x, y);
  auto plan = registry.prepare<Op>(ctx, args, bounds);
  require(plan.provider_id() == "hygon.dtk.clamp_scalar", "unexpected provider");
  require(plan.workspace_size_in_bytes() == 0, "unexpected workspace");
  if (n > 1) {
    for (auto bad : {bind(x, x), bind(x, x + 1), bind(x + 1, x)}) {
      require(!registry.can_prepare<Op>(ctx, bad, bounds), "accepted alias");
      require(!plan.run_if_supported(other, bad, bounds), "submitted alias");
    }
    const auto device = ctx.device;
    const auto reject = [&](const Op::Args &bad) {
      require(!registry.can_prepare<Op>(ctx, bad, bounds), "accepted invalid binding");
      require(!registry.can_prepare<Op>(ctx, bad, bounds, Policy{plan.provider_id()}),
              "explicit selection accepted invalid binding");
      require(!plan.run_if_supported(other, bad, bounds), "rebound invalid storage");
    };
    reject({args.input, {y, {1, n}, fp, device}});
    reject({args.input, {y, {n, 1}, DataType::kInt32, device}});
    reject({args.input, {reinterpret_cast<char *>(y) + 1, {n, 1}, fp, device}});
    reject({{x, {n, 1}, fp, device, {2, 1}}, args.out});
    reject({args.input, {y, {n, 1}, fp, device, {2, 1}}});
    require(!plan.run_if_supported(other, bind(nullptr, y), bounds), "submitted null input");
    require(!plan.run_if_supported(other, bind(x, nullptr), bounds), "submitted null output");
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    require(!registry.can_prepare<Op>(ctx, args, {nan, 1}), "accepted NaN lower");
    require(!registry.can_prepare<Op>(ctx, args, {-1, nan}), "accepted NaN upper");
    Context missing(ctx.device);
    require(!plan.run_if_supported(missing, args, bounds), "accepted null stream");
    if (bounds.upper == 0)
      require(!plan.run_if_supported(ctx, args, {bounds.lower, -bounds.upper}),
              "ignored upper zero sign");
  }

  // Rebind the same plan to independently offset buffers and nonblocking
  // streams. Order host copies and the operation on the live stream.
  for (unsigned k : {0u, 1u, 2u, 3u, 4u, 5u}) {
    const auto &live = k % 2 ? other : ctx;
    auto stream = static_cast<cudaStream_t>(live.stream);
    constexpr unsigned src_offsets[] = {0, 1, 0, 2, 0, 4};
    constexpr unsigned dst_offsets[] = {0, 0, 3, 1, 0, 4};
    const auto a = src_offsets[k], b = dst_offsets[k];
    std::vector<Word> input(n + 16, 0xdeadbeef), expected(n + 16, 0xbad00bad);
    std::vector<Word> output(expected), actual(n + 16);
    for (std::size_t i = 0; i < n; ++i) {
      Word bits = cases[(i + k) % (sizeof(cases) / sizeof(Word))];
      input[4 + a + i] = bits;
      expected[4 + b + i] = reference(bits, bounds);
      output[4 + b + i] = ~expected[4 + b + i];
    }
    checked(cudaMemcpyAsync(src.get(), input.data(), bytes, cudaMemcpyHostToDevice, stream));
    checked(cudaMemcpyAsync(dst.get(), output.data(), bytes, cudaMemcpyHostToDevice, stream));
    plan.run(live, bind(x + a, y + b));
    checked(cudaMemcpyAsync(output.data(), dst.get(), bytes, cudaMemcpyDeviceToHost, stream));
    checked(cudaMemcpyAsync(actual.data(), src.get(), bytes, cudaMemcpyDeviceToHost, stream));
    checked(cudaStreamSynchronize(stream));
    require(actual == input, "input or guard changed");
    require(output == expected, "wrong output bits or guard");
  }
}
} // namespace

int main(int argc, char **argv) try {
  require(argc == 2, "usage: hygon_clamp_scalar PCI_BUS_ID");
  int count = 0;
  checked(cudaGetDeviceCount(&count));
  require(count == 1, "expected a single visible device");
  char bus[64]{};
  checked(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0));
  require(strcasecmp(bus, argv[1]) == 0, "unexpected PCI address");
  checked(cudaSetDevice(0));
  Stream first, second;
  Context ctx(Device(Device::Type::kHygon, 0)), other(ctx.device);
  ctx.stream = first.handle;
  other.stream = second.handle;
  const Op::Attrs bounds[] = {{-inf, 0.}, {-inf, -0.}, {-0., 0.}, {0., -0.},
                              {-inf, inf}, {2., -3.}, {-0.25, -0.25},
                              {-1. - 0x1p-24, 1. + 0x1p-24}, {-0x1p-149, 0x1p-149}};
  for (auto n : {0, 1, 3, 4, 255, 256, 257, 4095, 4096, 4097, 65535, 65536, 65537, 1048576})
    for (auto attr : bounds) check(sdk::global_registry(), ctx, other, n, attr);
  std::cout << "HYGON_CLAMP_SCALAR_PASSED " << bus << '\n';
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
