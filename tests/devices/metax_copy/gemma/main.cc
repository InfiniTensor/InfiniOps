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

void exercise(const sdk::Registry &reg, const Context &a, const Context &b,
              size_t length, size_t pitch, DataType type = DataType::kBFloat16) {
  // Pitch zero denotes the visual head permutation. Otherwise read an
  // eight-row column slice with a potentially alternating word alignment.
  const bool heads = pitch == 0;
  const size_t count = length * (heads ? 1152 : 8);
  const auto shape = heads ? Tensor::Shape{1, length, 16, 72} : Tensor::Shape{8, length};
  const auto strides = heads ? Tensor::Strides{Tensor::Stride(count), 72,
                                               Tensor::Stride(length * 72), 1}
                             : Tensor::Strides{Tensor::Stride(pitch), 1};
  Storage x(heads ? count : 8 * pitch), y(count);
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
    for (size_t j = 0; j < count; ++j) {
      const size_t index = heads ? (j / 72 % 16 * length + j / 1152) * 72 + j % 72
                                 : j / length * pitch + j % length;
      y.host[to[i] + j] = x.host[from[i] + index];
    }
    x.verify();
    y.verify();
  }
  std::cout << "PASS length=" << length << " pitch=" << pitch << " six bindings\n";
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
  for (auto t : {1023, 1024, 1025, 4096}) exercise(reg, a, b, t, 0);
  exercise(reg, a, b, 1024, 0, DataType::kFloat16);
  for (auto pitch : {262145, 262146, 262150, 262152}) exercise(reg, a, b, 165888, pitch);
  for (auto width : {130816, 131072, 131073, 619776}) exercise(reg, a, b, width, 786438);
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
