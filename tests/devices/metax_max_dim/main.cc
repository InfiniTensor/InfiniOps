#include <infini/ops/contracts/max_dim.h>
#include "../metax_device_fixture.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <type_traits>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using MaxDim = contracts::MaxDim;
using Word = std::uint32_t;
constexpr auto fp = DataType::kFloat32;
constexpr auto i64 = DataType::kInt64;

template<class T>
struct Storage {
  std::unique_ptr<void, decltype(&mcFree)> ptr{nullptr, mcFree};
  std::vector<T> host;

  explicit Storage(std::size_t n) : host(n + 2, T(79)) {
    void *p = nullptr;
    check(mcMalloc(&p, bytes()));
    ptr.reset(p);
  }

  std::size_t bytes() const { return host.size() * sizeof(T); }
  T *data() const { return static_cast<T *>(ptr.get()) + 1; }
  void upload() const { check(mcMemcpy(ptr.get(), host.data(), bytes(), mcMemcpyHostToDevice)); }

  void verify(const char *message) const {
    std::vector<T> actual(host.size());
    check(mcMemcpy(actual.data(), ptr.get(), bytes(), mcMemcpyDeviceToHost));
    require(actual == host, message);
  }
};

struct Pattern {
  Word background, first, tie;
};

// Hand-picked winners, including equal keys with different encodings.
// Adjacent winners straddle the lane boundary when the first column is 63.
constexpr Pattern patterns[] = {
    {0xff800000, 0xff800000, 0xff800000}, // all -Inf
    {0xff800000, 0xff7fffff, 0xff7fffff},
    {0xbf800000, 0x80000000, 0x00000000},
    {0xbf800000, 0x00000000, 0x80000000},
    {0x80000002, 0x80000001, 0x80000001},
    {0x00000000, 0x00000001, 0x00000001},
    {0x3f800000, 0x7f7fffff, 0x7f7fffff},
    {0x7f7fffff, 0x7f800000, 0x7f800000},
    {0x7f800000, 0x7fc01234, 0xff800001},
    {0xff800000, 0xffc05678, 0x7fc0abcd},
    {0x7f800000, 0x7f800001, 0xffc04321},
    {0x7f800000, 0xff800002, 0x7f800003},
};

void exercise(const Context &prepare, const Context &run, std::size_t width, bool keep) {
  const auto rows = width == 4096 ? width : std::size_t(67);
  Storage<Word> x(rows * width), y(rows), spare(rows);
  Storage<std::int64_t> indices(rows), unused(rows);
  const Tensor input(x.data(), {rows, width}, fp, run.device);
  const auto shape = keep ? Tensor::Shape{rows, 1} : Tensor::Shape{rows};
  const Tensor values(y.data(), shape, fp, run.device), positions(indices.data(), shape, i64, run.device);
  const Tensor other(spare.data(), shape, fp, run.device), dummy(unused.data(), shape, i64, run.device);
  const MaxDim::Attrs attrs{keep ? 1 : -1, keep};
  const auto &registry = sdk::global_registry();
  const auto id = std::string("metax.maca.max_dim:") + MaxDim::hash;
  spare.upload();
  unused.upload();
  auto plan = registry.prepare<MaxDim>(prepare, {input, other, dummy}, attrs, Policy{id});
  require(plan.provider_id() == id && !plan.workspace_size_in_bytes(), "unexpected MaxDim plan");
  require(!plan.run_if_supported(run, {input, Tensor(x.data(), shape, fp, run.device), positions}, attrs),
          "accepted aliased values");

  if (width == 4096 && keep) {
    mcCtx_t original{}, alternate{};
    check(mcCtxGetCurrent(&original));
    check(mcCtxCreate(&alternate, 0, run.device.index()));
    const auto cleanup = [original](mcCtx_t context) {
      mcCtxDestroy(context);
      mcCtxSetCurrent(original);
    };
    std::unique_ptr<std::remove_pointer_t<mcCtx_t>, decltype(cleanup)> owner(alternate, cleanup);
    Stream other_stream;
    Context foreign(run.device);
    for (int use_default : {0, 1}) {
      foreign.stream = use_default ? nullptr : other_stream.value;
      bool rejected = false;
      try {
        plan.validate_execution(foreign, {input, other, dummy});
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      require(rejected, "MaxDim accepted a different preparing context");
    }
  }

  for (const auto &p : patterns) {
    std::fill(y.host.begin(), y.host.end(), Word(79));
    std::fill(indices.host.begin(), indices.host.end(), -1);
    y.upload();
    indices.upload();
    for (std::size_t row = 0; row < rows; ++row) {
      auto *line = x.host.data() + 1 + row * width;
      std::fill_n(line, width, p.background);
      const auto first = p.first == p.background ? 0 : (width - 1 - row % width);
      line[first] = p.first;
      if (first + 1 < width) line[first + 1] = p.tie;
      if (first + 64 < width) line[first + 64] = p.tie;
      y.host[1 + row] = p.first;
      indices.host[1 + row] = first;
    }
    x.upload();
    plan.run(run, {input, values, positions});
    check(mcStreamSynchronize(static_cast<mcStream_t>(run.stream)));
    y.verify("value bits or guard");
    indices.verify("first index or guard");
    x.verify("input modified");
  }
  spare.verify("stale values binding");
  unused.verify("stale indices binding");
}

void boundaries(const Context &ctx) {
  const auto &registry = sdk::global_registry();
  const Tensor empty(nullptr, {0, 4096}, fp, ctx.device);
  const Tensor y(nullptr, {0, 1}, fp, ctx.device), i(nullptr, {0, 1}, i64, ctx.device);
  registry.prepare<MaxDim>(ctx, {empty, y, i}, {1, true}).run(ctx, {empty, y, i});
  Storage<Word> x(32), values(4);
  Storage<std::int64_t> indices(4);
  const Tensor a(x.data(), {4, 4}, fp, ctx.device);
  const Tensor b(values.data(), {4}, fp, ctx.device), c(indices.data(), {4}, i64, ctx.device);
  const Tensor padded(x.data(), {4, 4}, fp, ctx.device, {5, 1});
  const Tensor zero(x.data(), {4, 0}, fp, ctx.device);
  require(!registry.can_prepare<MaxDim>(ctx, {padded, b, c}, {}), "padded input accepted");
  require(!registry.can_prepare<MaxDim>(ctx, {a, b, c}, {0, false}), "non-final axis accepted");
  require(!registry.can_prepare<MaxDim>(ctx, {a, b, c}, {1, true}), "missing kept axis accepted");
  require(!registry.can_prepare<MaxDim>(ctx, {a, b, b}, {}), "invalid indices accepted");
  require(!registry.can_prepare<MaxDim>(ctx, {zero, b, c}, {}), "empty reduction accepted");
}
} // namespace

int main() try {
  int count = 0;
  check(mcGetDeviceCount(&count));
  require(count == 1, "expose exactly one MACA device");
  check(mcSetDevice(0));
  infini::rt::set_runtime_device_type(Device::Type::kMetax);
  Stream first, second;
  Context a(Device(Device::Type::kMetax, 0)), b(a.device);
  a.stream = first.value;
  b.stream = second.value;
  boundaries(a);
  for (unsigned width : {1, 63, 4095, 4096, 4097})
    exercise(a, b, width, true);
  exercise(a, b, 4096, false);
  std::cout << "PASS MetaX MaxDim first index and exact FP32 bits\n";
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
