#include <infini/ops/contracts/copy.h>
#include <infini/ops/local_providers.h>
#include "../../metax_device_fixture.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Copy = contracts::Copy;

// Count only launches from the locally attached Copy provider. Cat can
// submit the very same row kernel in a full SDK.
unsigned calls;
dim3 grid, block;
mcStream_t submitted;
} // namespace

extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **, size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 g, dim3 b, void **args,
                                           size_t bytes, mcStream_t stream) {
  auto result = __real_mcLaunchKernel(fn, g, b, args, bytes, stream);
  if (result == mcSuccess) {
    ++calls;
    grid = g;
    block = b;
    submitted = stream;
  }
  return result;
}

namespace {
template <class Word> struct Storage {
  std::vector<Word> host;
  std::unique_ptr<void, decltype(&mcFree)> memory{nullptr, mcFree};

  explicit Storage(size_t count) : host(count + 64, Word(0xa5a5)) {
    void *ptr = nullptr;
    check(mcMalloc(&ptr, host.size() * sizeof(Word)));
    memory.reset(ptr);
  }

  Word *data() const { return static_cast<Word *>(memory.get()); }
  void upload() const {
    check(mcMemcpy(data(), host.data(), host.size() * sizeof(Word), mcMemcpyHostToDevice));
  }
  void verify() const {
    std::vector<Word> actual(host.size());
    check(mcMemcpy(actual.data(), data(), actual.size() * sizeof(Word), mcMemcpyDeviceToHost));
    require(actual == host, "changed payload, gap or guard");
  }
};

template <class Word>
void exercise(const sdk::Registry &reg, const Context &a, const Context &b, DataType dtype,
              size_t width, size_t pitch, size_t target, size_t pack, size_t stride = 1) {
  Storage<Word> x(8 * pitch), y(8 * target);
  // Every BF16 bit pattern, plus explicit signed zeros, subnormals, infinities
  // and NaN payloads for FP32. Vary high index bits to catch row swaps.
  constexpr std::uint32_t special[] =
      {0, 0x80000000, 1, 0x807fffff, 0x7f800000, 0xff800000, 0x7fc00001, 0x7f800001};
  for (size_t i = 0; i < x.host.size(); ++i)
    x.host[i] = sizeof(Word) == 4 && i % 257 < 8 ? Word(special[i % 257])
                                                : Word(i * 0x9e3779b9u + (i >> 16));
  x.upload();
  auto view = [&](Word *p, size_t row, size_t col) {
    return Tensor(p, {8, width}, dtype, a.device,
                  {static_cast<Tensor::Stride>(row), static_cast<Tensor::Stride>(col)});
  };
  auto bind = [&](size_t src, size_t dst) {
    return Copy::Args{view(x.data() + src, pitch, stride), view(y.data() + dst, target, 1)};
  };
  auto plan = reg.prepare<Copy>(a, bind(8, 8), {true});
  require(plan.provider_id() == std::string("pilot.metax.copy.0:") + Copy::hash &&
              !plan.workspace_size_in_bytes(), "unexpected long-row plan");
  for (size_t i = 0; i < 4; ++i) {
    const auto &ctx = i % 2 ? b : a;
    const size_t src = i == 1 ? 9 : i == 3 ? 16 : 8;
    const size_t dst = i == 2 ? 9 : i == 3 ? 24 : 8;
    std::fill(y.host.begin(), y.host.end(), Word(0xa5a5));
    y.upload();
    calls = 0;
    plan.run(ctx, bind(src, dst));
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    require(calls == 1 && submitted == ctx.stream, "wrong launch count or stream");
    const size_t lanes = i == 0 || i == 3 ? pack : 1;
    const size_t cols = stride == 1 ? width / lanes : width * 8;
    require(grid.y == (stride == 1 ? 8u : 1u) && block.y == 1 &&
                grid.x == (cols + block.x - 1) / block.x, "unexpected Copy packing");
    for (size_t r = 0; r < 8; ++r)
      for (size_t c = 0; c < width; ++c)
        y.host[dst + r * target + c] = x.host[src + r * pitch + c * stride];
    x.verify();
    y.verify();
  }

  if (pitch == target && stride == 1) {
    auto input = view(x.data() + 8, pitch, 1);
    auto shifted = view(x.data() + 9, pitch, 1);
    calls = 0;
    plan.run(b, {input, input});
    require(!plan.run_if_supported(a, {input, shifted}, {true}), "accepted partial overlap");
    check(mcStreamSynchronize(static_cast<mcStream_t>(b.stream)));
    require(!calls, "alias submitted a kernel");
    x.verify();
  }
  std::cout << "PASS bytes=" << sizeof(Word) << " width=" << width << " source=" << pitch
            << " target=" << target << " stride=" << stride << " pack=" << pack << '\n';
}
} // namespace

int main() try {
  int count = 0;
  check(mcGetDeviceCount(&count));
  require(count == 1, "expose one device");
  check(mcSetDevice(0));
  Context a(Device(Device::Type::kMetax, 0)), b(a.device);
  infini::rt::set_runtime_device_type(a.device.type());
  Stream first, second;
  a.stream = first.value;
  b.stream = second.value;
  sdk::Registry reg;
  sdk::register_local_providers(reg);
  reg.freeze();
  const auto bf = DataType::kBFloat16;
  exercise<std::uint16_t>(reg, a, b, bf, 131072, 262144, 131072, 8);
  exercise<std::uint16_t>(reg, a, b, bf, 131080, 131104, 131104, 8);
  exercise<std::uint16_t>(reg, a, b, bf, 131064, 262144, 131064, 1);
  exercise<std::uint16_t>(reg, a, b, bf, 131073, 262144, 131080, 1);
  exercise<std::uint16_t>(reg, a, b, bf, 131072, 262148, 131072, 4);
  exercise<std::uint16_t>(reg, a, b, bf, 131072, 262144, 131076, 1);
  exercise<std::uint16_t>(reg, a, b, bf, 131072, 262144, 131072, 1, 2);
  exercise<std::uint32_t>(reg, a, b, DataType::kFloat32, 131076, 131088, 131088, 4);
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
