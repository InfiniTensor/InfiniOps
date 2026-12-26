#include <infini/ops/contracts/copy.h>
#include <infini/ops/local_providers.h>
#include "../../metax_device_fixture.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Copy = contracts::Copy;
using Bits = std::uint16_t;

unsigned launches;
mcStream_t submitted;
} // namespace

extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **, size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args,
                                           size_t bytes, mcStream_t stream) {
  const auto result = __real_mcLaunchKernel(fn, grid, block, args, bytes, stream);
  if (result == mcSuccess) {
    ++launches;
    submitted = stream;
  }
  return result;
}

namespace {
struct Storage {
  std::vector<Bits> host;
  std::unique_ptr<void, decltype(&mcFree)> memory{nullptr, mcFree};
  explicit Storage(size_t n) : host(n + 64) {
    void *ptr = nullptr;
    check(mcMalloc(&ptr, host.size() * sizeof(Bits)));
    memory.reset(ptr);
  }
  Bits *data() const { return static_cast<Bits *>(memory.get()); }
  void upload() const {
    check(mcMemcpy(data(), host.data(), host.size() * sizeof(Bits), mcMemcpyHostToDevice));
  }
  void verify() const {
    std::vector<Bits> actual(host.size());
    check(mcMemcpy(actual.data(), data(), host.size() * sizeof(Bits), mcMemcpyDeviceToHost));
    require(host == actual, "payload, gap or guard mismatch");
  }
};

// A row is either one scalar (matrix transpose) or a contiguous vector
// (token/head permutation). Padding is outside the logical input view.
void exercise(const sdk::Registry &reg, const Context &a, const Context &b,
              size_t rows, size_t cols, size_t width, size_t gap = 0,
              DataType type = DataType::kBFloat16) {
  const auto pitch = rows * width + gap;
  const auto count = rows * cols * width;
  const auto shape = width == 1 ? Tensor::Shape{rows, cols}
                                : Tensor::Shape{1, rows, cols, width};
  const auto strides = width == 1 ? Tensor::Strides{1, Tensor::Stride(pitch)}
                                  : Tensor::Strides{Tensor::Stride(cols * pitch),
                                      Tensor::Stride(width), Tensor::Stride(pitch), 1};
  Storage x(cols * pitch), y(count);
  // The first 65536 values include all NaN payloads and signed zeros.
  for (size_t i = 0; i < x.host.size(); ++i) x.host[i] = Bits(i * 40503 + (i >> 16));
  x.upload();
  auto bind = [&](size_t src, Bits *dst) {
    return Copy::Args{Tensor(x.data() + src, shape, type, a.device, strides),
                      Tensor(dst, shape, type, a.device)};
  };
  auto plan = reg.prepare<Copy>(a, bind(8, y.data() + 8), {true});
  require(plan.workspace_size_in_bytes() == 0 && !plan.capture_safe(), "unexpected Copy plan");
  launches = 0;
  const auto input = bind(8, y.data()).input;
  auto alias = reg.prepare<Copy>(a, {input, input}, {});
  alias.run(a, {input, input});
  require(!plan.run_if_supported(b, bind(8, x.data() + 9), {true}), "accepted overlapping rebind");
  check(mcStreamSynchronize(static_cast<mcStream_t>(a.stream)));
  check(mcStreamSynchronize(static_cast<mcStream_t>(b.stream)));
  require(!launches, "alias submitted a kernel");

  constexpr size_t from[] = {8, 9, 8, 10, 16, 24};
  constexpr size_t to[] = {8, 8, 9, 14, 24, 16};
  for (int i = 0; i < 6; ++i) {
    const auto &ctx = i % 2 ? b : a;
    std::fill(y.host.begin(), y.host.end(), 0xa5a5);
    y.upload();
    launches = 0;
    plan.run(ctx, bind(from[i], y.data() + to[i]));
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    require(launches == 1 && submitted == ctx.stream, "wrong stream or submission count");
    for (size_t c = 0; c < cols; ++c)
      for (size_t r = 0; r < rows; ++r)
        std::copy_n(x.host.begin() + from[i] + c * pitch + r * width, width,
                    y.host.begin() + to[i] + (r * cols + c) * width);
    x.verify();
    y.verify();
  }
  std::cout << "PASS rows=" << rows << " cols=" << cols << " width=" << width
            << " gap=" << gap << " six bindings\n";
}
} // namespace

int main() try {
  int n = 0;
  check(mcGetDeviceCount(&n));
  require(n == 1, "expose one device");
  check(mcSetDevice(0));
  Context a(Device(Device::Type::kMetax, 0)), b(a.device);
  infini::rt::set_runtime_device_type(a.device.type());
  Stream first, second;
  a.stream = first.value;
  b.stream = second.value;
  sdk::Registry reg;
  sdk::register_local_providers(reg);
  reg.freeze();
  for (auto rows : {255, 256, 257, 576, 577, 578, 1025})
    exercise(reg, a, b, rows, 1024, 1);
  exercise(reg, a, b, 577, 4096, 1);
  exercise(reg, a, b, 577, 1025, 1);
  exercise(reg, a, b, 577, 1024, 1, 3);
  exercise(reg, a, b, 577, 1024, 1, 0, DataType::kFloat16);
  exercise(reg, a, b, 577, 16, 64);
  exercise(reg, a, b, 759, 32, 128);
  exercise(reg, a, b, 671, 32, 128, 8);
  exercise(reg, a, b, 4096, 16, 72);
  exercise(reg, a, b, 1024, 16, 128);
  exercise(reg, a, b, 759, 32, 127);
  exercise(reg, a, b, 759, 32, 128, 0, DataType::kFloat16);
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
