#include "../metax_device_fixture.h"
#include <infini/ops/contracts/masked_fill_rows.h>
#include <infini/ops/local_providers.h>

#include <cstdint>
#include <iostream>
#include <limits>

namespace {
unsigned launches;
mcStream_t submitted;
} // namespace

extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **, size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args,
                                           size_t bytes, mcStream_t stream) {
  ++launches;
  submitted = stream;
  return __real_mcLaunchKernel(fn, grid, block, args, bytes, stream);
}

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Op = contracts::MaskedFillRows;

template<class T> class Storage {
  std::unique_ptr<void, decltype(&mcFree)> memory_{nullptr, mcFree};

public:
  explicit Storage(const std::vector<T> &values) {
    void *ptr{};
    check(mcMalloc(&ptr, values.size() * sizeof(T)));
    memory_.reset(ptr);
    check(mcMemcpy(ptr, values.data(), values.size() * sizeof(T), mcMemcpyHostToDevice));
  }
  T *data() const { return static_cast<T *>(memory_.get()); }
  void verify(const std::vector<T> &expected) const {
    std::vector<T> actual(expected.size());
    check(mcMemcpy(actual.data(), data(), actual.size() * sizeof(T), mcMemcpyDeviceToHost));
    require(actual == expected, "integer rows, source or guards changed");
  }
};

template<class T>
void exercise(const sdk::Registry &registry, Context ctx, mcStream_t other,
              std::size_t rows, std::size_t width, T fill) {
  constexpr auto dtype = sizeof(T) == 4 ? DataType::kInt32 : DataType::kInt64;
  const auto count = rows * width;
  std::vector<T> ids(count + 8), initial(count + 8, -43);
  for (std::size_t i = 0; i < ids.size(); ++i)
    ids[i] = i % 5 == 0 ? std::numeric_limits<T>::min() :
             i % 5 == 1 ? std::numeric_limits<T>::max() : T(i) - 37;
  std::vector<int8_t> flags(rows + 4, 0);
  for (std::size_t i = 0; i < flags.size(); ++i)
    flags[i] = static_cast<int8_t>(int(i % 256) - 128);
  flags[1] = flags[3] = 0;
  const Storage<T> input(ids), unused(initial);
  const Storage<int8_t> mask(flags);
  auto view = [&](T *p) { return Tensor(p, {rows, width}, dtype, ctx.device); };
  auto live = [&](unsigned off) {
    return Tensor(mask.data() + off, {rows, 1}, DataType::kInt8, ctx.device);
  };
  auto plan = registry.prepare<Op>(ctx, {view(input.data()), live(0), view(unused.data())}, {fill});
  require(!plan.workspace_size_in_bytes(), "unexpected workspace");
  const auto first = ctx.stream;
  struct Binding { unsigned src, dst, flag; bool alias; };
  for (Binding b : {Binding{4, 4, 0, false}, {1, 4, 1, false}, {4, 1, 2, false},
                    {1, 1, 1, true}, {4, 4, 2, true}, {4, 4, 1, false}}) {
    ctx.stream = b.flag == 1 ? other : first;
    auto expected = b.alias ? ids : initial;
    const Storage<T> result(expected);
    for (std::size_t i = 0; i < count; ++i)
      expected[b.dst + i] = flags[b.flag + i / width] ? ids[b.src + i] : fill;
    auto src = view((b.alias ? result : input).data() + b.src);
    launches = 0;
    plan.run(ctx, {src, live(b.flag), view(result.data() + b.dst)});
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    require(count ? launches && submitted == ctx.stream : !launches, "wrong launch stream or empty work");
    result.verify(expected);
  }
  input.verify(ids);
  mask.verify(flags);
  unused.verify(initial);
}

void invalid(const sdk::Registry &registry, const Context &ctx) {
  const std::vector<int32_t> data(16, -7);
  const Storage<int32_t> ids(data), out(data);
  const auto device = ctx.device;
  auto view = [&](void *p) { return Tensor(p, {3, 4}, DataType::kInt32, device); };
  const Tensor mask(ids.data() + 12, {3}, DataType::kInt8, device);
  const auto x = view(ids.data()), y = view(out.data());
  auto plan = registry.prepare<Op>(ctx, {x, mask, y}, {});
  launches = 0;
  for (const auto &bad : {Op::Args{x, mask, view(ids.data() + 1)},
                          Op::Args{x, Tensor(out.data(), {3}, DataType::kInt8, device), y},
                          Op::Args{x, mask, view(reinterpret_cast<char *>(out.data()) + 1)}}) {
    require(!registry.can_prepare<Op>(ctx, bad, {}), "invalid storage accepted");
    require(!plan.run_if_supported(ctx, bad, {}), "invalid storage accepted on rebind");
  }
  require(!registry.can_prepare<Op>(ctx, {x, mask, y}, {int64_t(INT32_MAX) + 1}),
          "out-of-range fill accepted");
  require(!registry.can_prepare<Op>(ctx, {x, Tensor(ids.data() + 12, {3}, DataType::kBool, device), y}, {}),
          "boolean mask accepted");
  require(!launches, "invalid binding submitted");
  ids.verify(data);
  out.verify(data);
}
} // namespace

int main(int argc, char **argv) try {
  int count{};
  check(mcGetDeviceCount(&count));
  require(count == 1, "isolate one MACA device");
  char pci[64]{};
  check(mcDeviceGetPCIBusId(pci, sizeof(pci), 0));
  if (argc == 2) require(std::strcmp(argv[1], pci) == 0, "wrong device");
  check(mcSetDevice(0));
  Context ctx(Device(Device::Type::kMetax, 0));
  infini::rt::set_runtime_device_type(ctx.device.type());
  Stream first, second;
  ctx.stream = first.value;
  sdk::Registry registry;
  sdk::register_local_providers(registry);
  registry.freeze();
  invalid(registry, ctx);
  for (auto width : {0, 1, 2, 3, 8, 255, 256, 257, 4095, 4096, 4097}) {
    exercise<int32_t>(registry, ctx, second.value, 259, width, INT32_MIN);
    exercise<int64_t>(registry, ctx, second.value, 259, width, INT64_MAX);
  }
  exercise<int32_t>(registry, ctx, second.value, 0, 4096, 0);
  exercise<int64_t>(registry, ctx, second.value, 17, 4096, 0);
  std::cout << "PASS PCI=" << pci << " signed IDs, live flags, guards, alias and stream rebinding\n";
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
