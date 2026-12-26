#include "../metax_device_fixture.h"
#include <infini/ops/contracts/masked_fill_scalar.h>
#include <infini/ops/local_providers.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>

namespace {
unsigned launches, blocks, threads;
bool inject_error;
mcError_t last_status;
} // namespace

extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **, size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args,
                                           size_t bytes, mcStream_t stream) {
  ++launches;
  blocks = grid.x;
  threads = block.x;
  if (inject_error) block.x = 0;
  last_status = __real_mcLaunchKernel(fn, grid, block, args, bytes, stream);
  return last_status;
}

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Op = contracts::MaskedFillScalar;
constexpr auto fp = DataType::kFloat32;
constexpr auto boolean = DataType::kBool;

enum class Mask { Rows, Shared, Heads, Columns };

void exercise(const sdk::Registry &registry, Context ctx, std::size_t heads, std::size_t rows,
              std::size_t width, Mask kind, double value) {
  const auto count = heads * rows * width;
  const Tensor::Shape shape{1, heads, rows, width};
  Tensor::Shape mask_shape{heads * rows, 1};
  if (kind == Mask::Shared) mask_shape = {1, 1, rows, 1};
  if (kind == Mask::Heads) mask_shape = {1, heads, 1, 1};
  if (kind == Mask::Columns) mask_shape = {width};
  std::size_t flags = 1;
  for (auto extent : mask_shape) flags *= extent;
  std::vector<float> mask_storage(flags / 4 + 2);
  auto *bits = reinterpret_cast<unsigned char *>(mask_storage.data()) + 1;
  for (std::size_t i = 0; i < flags; ++i) bits[i] = i % 5 < 2;
  const auto selected = [&](std::size_t i) {
    if (kind == Mask::Columns) return bits[i % width];
    if (kind == Mask::Heads) return bits[i / (width * rows)];
    if (kind == Mask::Shared) return bits[(i / width) % rows];
    return bits[i / width];
  };

  constexpr std::uint32_t special[] = {0x80000000, 0, 1, 0xff800000, 0x7f800000, 0x807fffff,
                                      0xff7fffff, 0x7f7fffff, 0x7f800001, 0xffc12345};
  std::vector<float> data(count + 8), initial(count + 8, -11.f);
  for (std::size_t i = 0; i < data.size(); ++i) {
    auto word = i % 11 < 10 ? special[i % 11] : std::uint32_t(i * 2654435761u);
    std::memcpy(&data[i], &word, sizeof(word));
  }
  Buffer mask(mask_storage), input(data), unused(initial);
  const Tensor m(static_cast<unsigned char *>(mask.storage.get()) + 1, mask_shape, boolean, ctx.device);
  auto view = [&](const Buffer &b, unsigned off) {
    const Tensor::Shape flat{heads * rows, width};
    return Tensor(static_cast<float *>(b.storage.get()) + off, kind == Mask::Rows ? flat : shape,
                  fp, ctx.device);
  };
  auto p = registry.prepare<Op>(ctx, {view(input, 0), m, view(unused, 0)}, {value});
  require(!p.workspace_size_in_bytes() &&
          p.provider_id() == std::string("metax.maca.masked_fill_scalar:") + Op::hash,
          "unexpected provider or workspace");
  Stream second;
  ctx.stream = second.value;
  // Alternate disjoint and exact aliases on one strict plan. Single-address
  // offsets force the generic kernel even when preparation used aligned data.
  struct Binding { unsigned src, dst; bool alias; };
  for (Binding binding : {Binding{4, 4, false}, {4, 4, true}, {1, 4, false}, {4, 1, false},
                          {1, 1, true}, {4, 4, false}}) {
    auto [src, dst, alias] = binding;
    Buffer result(alias ? data : initial);
    auto expected = alias ? data : initial;
    const auto fill = static_cast<float>(value);
    for (std::size_t i = 0; i < count; ++i) {
      const float *from = selected(i) ? &fill : &data[src + i];
      std::memcpy(&expected[dst + i], from, sizeof(float));
    }
    const auto before = launches;
    p.run(ctx, {view(alias ? result : input, src), m, view(result, dst)});
    check(mcStreamSynchronize(second.value));
    require(launches == before + (count != 0), "wrong launch count");
    const bool packed = width == 4096 && count >= 65536 && src == 4 && dst == 4 &&
                        (kind == Mask::Rows || kind == Mask::Shared);
    if (count) {
      require(threads == (packed ? (alias ? 64u : 512u) : 256u), "incorrect route");
      if (packed) require(blocks == std::min<std::size_t>(heads * rows, alias ? 8192 : 32768),
                          "wrong row grid");
    }
    require(result.matches(expected), "storage or guard mismatch");
  }
  require(input.matches(data) && mask.matches(mask_storage) && unused.matches(initial),
          "read-only operand or preparation output changed");
}

void bindings(const sdk::Registry &registry, Context ctx) {
  const Tensor::Shape shape{16, 4096};
  const std::vector<float> initial(16 * 4096 + 4, -3.f), flags(4, 0.f);
  Buffer a(initial), b(initial), mask(flags);
  auto views = [&](Buffer &x, Buffer &m, Buffer &y, unsigned offset) {
    return Op::Args{Tensor(x.storage.get(), shape, fp, ctx.device),
                    Tensor(m.storage.get(), {16, 1}, boolean, ctx.device),
                    Tensor(static_cast<float *>(y.storage.get()) + offset, shape, fp, ctx.device)};
  };
  auto args = views(a, mask, b, 0);
  auto p = registry.prepare<Op>(ctx, args, {});
  launches = 0;
  for (const auto &invalid : {views(a, mask, a, 1), views(a, b, b, 0)}) {
    require(!registry.can_prepare<Op>(ctx, invalid, {}) && !p.run_if_supported(ctx, invalid, {}),
            "accepted partial overlap or mask alias");
  }
  require(!p.run_if_supported(ctx, args, {-0.}), "accepted changed scalar sign");
  const Tensor wrong(mask.storage.get(), {16, 1}, DataType::kInt8, ctx.device);
  require(!registry.can_prepare<Op>(ctx, {args.input, wrong, args.out}, {}), "non-boolean mask");

  mcCtx_t original{}, foreign{}, popped{};
  mcDevice_t device{};
  check(mcCtxGetCurrent(&original));
  check(mcDeviceGet(&device, 0));
  check(mcCtxCreate(&foreign, 0, device));
  require(original && foreign && original != foreign, "second MACA context");
  {
    Stream stream;
    Context other = ctx;
    other.stream = stream.value;
    Buffer x(initial), y(initial), m(flags);
    auto fresh = views(x, m, y, 0);
    require(registry.can_prepare<Op>(other, fresh, {}) && !p.run_if_supported(other, fresh, {}),
            "plan escaped preparing context");
    other.stream = nullptr;
    require(!p.run_if_supported(other, fresh, {}), "accepted foreign default stream");
    check(mcCtxPopCurrent(&popped));
    require(popped == foreign, "context restoration");
    other.stream = stream.value;
    require(!p.run_if_supported(other, args, {}), "foreign stream");
    check(mcCtxPushCurrent(foreign));
  }
  check(mcCtxPopCurrent(&popped));
  check(mcCtxDestroy(foreign));
  require(launches == 0, "invalid binding submitted");

  // A failed submission is not a reason to try the generic kernel.
  for (unsigned offset : {0u, 1u}) {
    auto current = views(a, mask, b, offset);
    auto expect_failure = [&] {
      try {
        p.run_if_supported(ctx, current, {});
      } catch (const std::runtime_error &) {
        return;
      }
      throw std::runtime_error("launch error lost");
    };
    launches = 0;
    inject_error = true;
    expect_failure();
    inject_error = false;
    require(launches == 1 && last_status != mcSuccess, "failed launch was retried");
    expect_failure();
    require(launches == 1 && mcGetLastError() == last_status, "submitted with a pending error");
    p.run(ctx, current);
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    require(launches == 2 && last_status == mcSuccess, "launch recovery");
  }
  ctx.stream = nullptr;
  p.run(ctx, args);
  check(mcStreamSynchronize(nullptr));
  require(b.matches(initial), "default stream recovery");
}
} // namespace

int main(int argc, char **argv) try {
  int count = 0;
  check(mcGetDeviceCount(&count));
  require(count == 1, "isolate one MACA device");
  char pci[64]{};
  check(mcDeviceGetPCIBusId(pci, sizeof(pci), 0));
  std::cout << "visible=" << count << " PCI=" << pci << std::endl;
  if (argc == 2) require(std::strcmp(argv[1], pci) == 0, "wrong physical device");
  check(mcSetDevice(0));
  Context ctx(Device(Device::Type::kMetax, 0));
  infini::rt::set_runtime_device_type(ctx.device.type());
  Stream stream;
  ctx.stream = stream.value;
  sdk::Registry registry;
  sdk::register_local_providers(registry);
  registry.freeze();
  bindings(registry, ctx);
  std::cout << "PASS invalid bindings, contexts, launch errors and recovery\n";
  for (auto width : {64, 257, 4095, 4096, 4097})
    exercise(registry, ctx, 1, 17, width, Mask::Rows, -0.);
  for (auto rows : {0, 1, 15, 16, 8193})
    exercise(registry, ctx, 1, rows, 4096, Mask::Rows, 0.);
  for (auto kind : {Mask::Shared, Mask::Heads, Mask::Columns})
    exercise(registry, ctx, 3, 9, 4096, kind, -3.25);
  for (double value : {std::numeric_limits<double>::infinity(),
                       -std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN(),
                       double(std::numeric_limits<float>::denorm_min()), 1. / 3.})
    exercise(registry, ctx, 1, 33, 4096, Mask::Rows, value);
  std::cout << "PASS bitwise rows, exact alias, alignment rebinding, broadcast and fallback\n";
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
