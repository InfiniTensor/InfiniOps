#include "../metax_device_fixture.h"
#include <infini/ops/contracts/mul_scalar.h>
#include <infini/ops/local_providers.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Op = contracts::MulScalar;

unsigned submissions, context_queries;
dim3 grid;
unsigned threads;
mcStream_t submitted_stream;
bool fail_launch, stale_id;
} // namespace

extern "C" mcError_t __real_mcCtxGetId(mcCtx_t, unsigned long long *);
extern "C" mcError_t __wrap_mcCtxGetId(mcCtx_t ctx, unsigned long long *id) {
  ++context_queries;
  const auto status = __real_mcCtxGetId(ctx, id);
  if (status == mcSuccess && stale_id) ++*id;
  return status;
}

extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **, size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 g, dim3 b, void **args,
                                           size_t bytes, mcStream_t stream) {
  ++submissions;
  grid = g;
  threads = b.x;
  submitted_stream = stream;
  if (fail_launch) b.x = 0;
  return __real_mcLaunchKernel(fn, g, b, args, bytes, stream);
}

namespace {
// These products distinguish FP32 alpha from a factor rounded to storage.
// BF16: 1.125 * 0.1, FP16: 3 * 0.1. Check padding and both ends of odd rows.
void low_precision(const sdk::Registry &reg, const Context &ctx, DataType dtype, bool dense) {
  constexpr size_t heads = 4, rows = 17, width = 1025;
  const size_t pitch = dense ? width : width + 3;
  const bool bf = dtype == DataType::kBFloat16;
  std::vector<uint16_t> data(heads * rows * pitch + 2, 0xdead);
  auto expected = data;
  for (size_t r = 0; r < heads * rows; ++r) {
    const size_t start = 1 + r * pitch;
    std::fill_n(data.begin() + start, width, bf ? 0x3f90 : 0x4200);
    std::fill_n(expected.begin() + start, width, bf ? 0x3de6 : 0x34cd);
    data[start] = expected[start] = 0x8000;
  }
  void *ptr = nullptr;
  const auto bytes = data.size() * sizeof(uint16_t);
  check(mcMalloc(&ptr, bytes));
  std::unique_ptr<void, decltype(&mcFree)> buffer(ptr, mcFree);
  check(mcMemcpy(ptr, data.data(), bytes, mcMemcpyHostToDevice));
  Tensor t(static_cast<uint16_t *>(ptr) + 1, {1, heads, rows, width}, dtype, ctx.device,
           {long(heads * rows * pitch), long(rows * pitch), long(pitch), 1});
  submissions = context_queries = 0;
  reg.prepare<Op>(ctx, {t, t}, {0.1}).call(ctx, {t, t});
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  require(submissions == 1 && submitted_stream == ctx.stream &&
          grid.y == (dense ? 1 : heads) && grid.z == (dense ? 1 : rows), "low precision route");
  if (dense) require(!context_queries, "dense DOMAIN changed its binding checks");
  check(mcMemcpy(data.data(), ptr, bytes, mcMemcpyDeviceToHost));
  require(data == expected, "wrong factor rounding or tail");
  if (!dense) {
    // Input and factor can carry distinct NaN payloads. Keep the same
    // multiply implementation as Native for a NaN factor.
    data[2] = bf ? 0x7fc1 : 0x7e01;
    check(mcMemcpy(ptr, data.data(), bytes, mcMemcpyHostToDevice));
    submissions = 0;
    reg.prepare<Op>(ctx, {t, t}, {std::numeric_limits<double>::quiet_NaN()}).call(ctx, {t, t});
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    require(submissions == 1 && grid.y == 1 && grid.z == 1, "NaN factor left Native");
    check(mcMemcpy(data.data(), ptr, bytes, mcMemcpyDeviceToHost));
    for (size_t i = 0; i < data.size(); ++i) {
      const bool logical = i && i <= heads * rows * pitch && (i - 1) % pitch < width;
      if (logical) require((data[i] & 0x7fff) > (bf ? 0x7f80 : 0x7c00), "expected NaN");
      else require(data[i] == 0xdead, "NaN guard");
    }
  }
  std::cout << (bf ? "BF16" : "FP16") << (dense ? " dense" : " pitched")
            << " in-place scale and padding passed\n";
}

// The short dense control must use PRIMARY even with both DOMAIN providers
// registered. Switch only the output to interleaved heads to test eligibility.
enum class Layout { Dense, InterleavedOutput, BroadcastInput };
void routes(const sdk::Registry &reg, const Context &ctx, size_t rows, size_t width,
            Layout layout, bool expect_rows) {
  const bool dense = layout != Layout::InterleavedOutput;
  const bool broadcast = layout == Layout::BroadcastInput;
  constexpr size_t heads = 4;
  const size_t n = heads * rows * width;
  std::vector<float> data(n + 2), expected(n + 2, -55.f);
  for (size_t i = 0; i < data.size(); ++i) data[i] = (int(i % 251) - 125) * 0.03125f;
  Buffer x(data), y(expected);
  const auto view = [&](Buffer &buf, size_t head, size_t row) {
    return Tensor(static_cast<float *>(buf.storage.get()) + 1, {1, heads, rows, width},
                  DataType::kFloat32, ctx.device, {long(n), long(head), long(row), 1});
  };
  auto src = view(x, broadcast ? 0 : rows * width, width);
  auto dst = dense ? view(y, rows * width, width) : view(y, width, heads * width);
  const Op::Args args{src, dst};
  submissions = context_queries = 0;
  auto plan = reg.prepare<Op>(ctx, args, {-0.125});
  const bool primary = layout == Layout::Dense;
  require((plan.provider_id() == "metax.maca.mul_scalar") == primary, "wrong provider");
  require(!plan.workspace_size_in_bytes(), "unexpected workspace");
  const auto changed = dense ? view(y, width, heads * width) : view(y, rows * width, width);
  require(!plan.run_if_supported(ctx, {src, changed}, {-0.125}) && !submissions,
          "plan accepted a different output stride");
  plan.call(ctx, args);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  require(submissions == 1 && submitted_stream == ctx.stream && grid.y == (expect_rows ? heads : 1) &&
          grid.z == (expect_rows && !dense ? rows : 1), "unexpected dense or interleaved route");
  if (primary) {
    require(!context_queries && grid.x == (n + 255) / 256 && threads == 256, "dense PRIMARY control");
  }
  for (size_t h = 0; h < heads; ++h)
    for (size_t r = 0; r < rows; ++r)
      for (size_t c = 0; c < width; ++c) {
        const size_t input = ((broadcast ? 0 : h) * rows + r) * width + c;
        const size_t output = (dense ? h * rows + r : r * heads + h) * width + c;
        expected[1 + output] = data[1 + input] * -0.125f;
      }
  require(x.matches(data) && y.matches(expected), "interleaved storage or guard");
  std::cout << "rows=" << rows << " width=" << width << " broadcast=" << broadcast
            << " dense_out=" << dense << " grid=" << grid.x << "," << grid.y << "," << grid.z
            << " provider=" << plan.provider_id() << " passed\n";
}

template<size_t rows, size_t width> struct Matrix {
  static constexpr size_t heads = 8;
  size_t step, pitch, head;
  bool inplace;
  Matrix(size_t step, size_t padding, bool inplace)
      : step(step), pitch(width * step + padding), head(rows * pitch + 7), inplace(inplace) {}

  std::vector<float> input() const {
    std::vector<float> data(heads * head + 16, -51.f);
    for (size_t i = 0; i < data.size(); ++i)
      data[i] = (int(i % 253) - 126) * 0.03125f;
    data[1] = -0.f;
    data[1 + step] = std::numeric_limits<float>::max();
    data[1 + 2 * step] = -std::numeric_limits<float>::infinity();
    return data;
  }

  Op::Args args(Device device, Buffer &x, Buffer &y) const {
    const auto view = [&](Buffer &a, size_t h, size_t row, size_t col, unsigned offset) {
      return Tensor(static_cast<float *>(a.storage.get()) + offset, {1, heads, rows, width},
                    DataType::kFloat32, device, {long(heads * h), long(h), long(row), long(col)});
    };
    auto src = view(x, head, pitch, step, 1);
    return {src, inplace ? src : view(y, rows * width, width, 1, 3)};
  }

  void exercise(const sdk::Registry &reg, Context ctx) const {
    constexpr double alpha = -0.123456789;
    const auto raw = input();
    const std::vector<float> sentinel(raw.size(), -55.f);
    Buffer orig(raw), dest(sentinel);
    auto plan = reg.prepare<Op>(ctx, args(ctx.device, orig, dest), {alpha});
    require(!plan.workspace_size_in_bytes(), "unexpected workspace");
    const auto reject = [&](Context context, const Op::Args &a) {
      submissions = 0;
      require(!plan.run_if_supported(context, a, {alpha}) && !submissions, "unexpected launch");
    };
    auto initial = args(ctx.device, orig, dest);
    auto partial = Tensor(static_cast<float *>(orig.storage.get()) + 2, initial.input.shape(),
                          DataType::kFloat32, ctx.device, initial.input.strides());
    require(!reg.can_prepare<Op>(ctx, {initial.input, partial}, {alpha}), "partial alias");
    auto unaligned = Tensor(static_cast<char *>(dest.storage.get()) + 1, initial.out.shape(),
                            DataType::kFloat32, ctx.device, initial.out.strides());
    require(!reg.can_prepare<Op>(ctx, {initial.input, unaligned}, {alpha}), "misaligned output");
    reject(ctx, {initial.input, unaligned});
    require(!plan.run_if_supported(ctx, initial, {0.1}), "changed scalar");
    stale_id = true;
    reject(ctx, initial);
    stale_id = false;

    mcCtx_t owner{}, other{};
    check(mcCtxGetCurrent(&owner));
    check(mcCtxCreate(&other, 0, 0));
    {
      Stream second;
      auto foreign = ctx;
      foreign.stream = second.value;
      Buffer fresh(raw), fresh_out(sentinel);
      const auto local = args(ctx.device, fresh, fresh_out);
      require(bool(reg.can_prepare<Op>(foreign, local, {alpha})), "new plan in other context");
      reject(foreign, local);
      reject(ctx, local);
      check(mcCtxSetCurrent(owner));
      require(!reg.can_prepare<Op>(foreign, initial, {alpha}), "foreign stream prepare");
      reject(foreign, initial);
      check(mcCtxSetCurrent(other));
    }
    check(mcCtxDestroy(other));
    check(mcCtxSetCurrent(owner));

    Stream rebound;
    ctx.stream = rebound.value;
    Buffer x(raw), y(sentinel);
    auto live = args(ctx.device, x, y);
    Buffer &output = inplace ? x : y;
    auto expected = inplace ? raw : sentinel;
    const auto fails = [&]() {
      try {
        plan.call(ctx, live);
      } catch (const std::runtime_error &) {
        return true;
      }
      return false;
    };
    submissions = 0;
    fail_launch = true;
    require(fails() && submissions == 1 && mcPeekAtLastError() != mcSuccess, "lost launch failure");
    fail_launch = false;
    require(fails() && submissions == 1 && mcGetLastError() != mcSuccess, "resubmitted on stale error");
    check(mcStreamSynchronize(rebound.value));
    require(output.matches(expected), "write on failure");
    plan.call(ctx, live);
    check(mcStreamSynchronize(rebound.value));
    require(submissions == 2 && submitted_stream == rebound.value, "wrong stream or retry");
    if (width == 64) require(threads == 64, "unexpected short row block size");
    require(grid.y == (step == 1 ? heads : 1) && grid.z == (step == 1 && pitch != width ? rows : 1),
            "unexpected path");
    for (size_t h = 0; h < heads; ++h)
      for (size_t r = 0; r < rows; ++r)
        for (size_t c = 0; c < width; ++c) {
          const auto i = 1 + h * head + r * pitch + c * step;
          expected[inplace ? i : 3 + (h * rows + r) * width + c] = raw[i] * float(alpha);
        }
    require(output.matches(expected) && (inplace || x.matches(raw)), "value, gap or guard mismatch");
    require(orig.matches(raw) && dest.matches(sentinel), "plan retained old pointers");
    std::cout << "step=" << step << " pitch=" << pitch << " inplace=" << inplace
              << " context, launch error, recovery and bits passed\n";
  }
};
} // namespace

int main(int argc, char **argv) {
  int visible = 0;
  check(mcGetDeviceCount(&visible));
  require(visible == 1, "isolate one MetaX device");
  char pci[64]{};
  check(mcDeviceGetPCIBusId(pci, sizeof(pci), 0));
  require(argc == 2 && !std::strcmp(pci, argv[1]), "expected PCI bus ID");
  std::cout << "visible=1 PCI=" << pci << std::endl;
  check(mcSetDevice(0));
  infini::rt::set_runtime_device_type(Device::Type::kMetax);
  Stream stream;
  Context ctx(Device(Device::Type::kMetax, 0));
  ctx.stream = stream.value;
  sdk::Registry reg;
  sdk::register_local_providers(reg);
  reg.freeze();
  for (bool dense : {false, true}) {
    low_precision(reg, ctx, DataType::kBFloat16, dense);
    low_precision(reg, ctx, DataType::kFloat16, dense);
  }
  routes(reg, ctx, 396, 256, Layout::Dense, false);
  routes(reg, ctx, 396, 256, Layout::InterleavedOutput, true);
  routes(reg, ctx, 396, 256, Layout::BroadcastInput, true);
  routes(reg, ctx, 256, 64, Layout::InterleavedOutput, true);   // exactly 65536 elements
  routes(reg, ctx, 255, 64, Layout::InterleavedOutput, false);  // too small
  routes(reg, ctx, 261, 63, Layout::InterleavedOutput, false);  // too narrow
  for (bool inplace : {false, true}) {
    Matrix<129, 64>(1, 5, inplace).exercise(reg, ctx);
    Matrix<33, 257>(1, 0, inplace).exercise(reg, ctx);
    Matrix<33, 257>(1, 5, inplace).exercise(reg, ctx);
    Matrix<33, 257>(2, 0, inplace).exercise(reg, ctx);
  }
}
