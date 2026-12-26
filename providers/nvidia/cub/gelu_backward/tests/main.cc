#include <infini/ops/contracts/gelu_backward.h>
#include "../../../../../tests/devices/cuda_device_fixture.h"
#include <cuda.h>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <type_traits>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Op = contracts::GeluBackward;
using Word = std::uint16_t;
constexpr auto id = "nvidia.cub.gelu_backward";

struct Storage {
  std::vector<Word> values;
  std::unique_ptr<void, decltype(&cudaFree)> device{nullptr, cudaFree};
  explicit Storage(size_t n) : values(n + 16, 0x5a5a) {
    void *p = nullptr;
    checked(cudaMalloc(&p, bytes()));
    device.reset(p);
  }
  Word *at(size_t offset) const { return static_cast<Word *>(device.get()) + offset; }
  size_t bytes() const { return values.size() * sizeof(Word); }
  void upload(cudaStream_t stream) const {
    checked(cudaMemcpyAsync(at(0), values.data(), bytes(), cudaMemcpyHostToDevice, stream));
  }
  auto read() const {
    auto copy = values;
    checked(cudaMemcpy(copy.data(), at(0), bytes(), cudaMemcpyDeviceToHost));
    return copy;
  }
};

void check(const Context &a, const Context &b, DataType dtype, bool tanh, size_t n) {
  Storage x(n), g(n), out(n), ref(n);
  const auto &reg = sdk::global_registry();
  const Op::Attrs attrs{tanh};
  const auto view = [&](const Storage &s, size_t off) {
    return Tensor(s.at(off), {1, n}, dtype, a.device);
  };
  const Op::Args original{view(g, 0), view(x, 0), view(out, 0)};
  auto baseline = reg.prepare<Op>(a, original, attrs);
  auto candidate = reg.prepare<Op>(a, original, attrs, {id});
  require(baseline.provider_id() == std::string("nvidia.cuda.gelu_backward:") + Op::hash,
          "default changed");
  require(candidate.provider_id() == id && !candidate.workspace_size_in_bytes(), "wrong candidate");
  auto reject = [&](const Op::Args &args) {
    require(!reg.can_prepare<Op>(a, args, attrs, {id}), "invalid preparation");
    require(!candidate.run_if_supported(b, args, attrs), "invalid rebind");
  };
  const Tensor pitch(g.at(0), {1, n}, dtype, a.device, {0, 0});
  reject({pitch, view(x, 0), view(out, 0)});
  reject({view(g, 0), view(x, 0), view(x, 1)});
  reject({view(g, 0), view(x, 0), view(g, 0)});
  require(!candidate.run_if_supported(b, original, {!tanh}), "changed mode");
  auto wrong = b;
  wrong.device = Device(Device::Type::kNvidia, 1);
  require(!candidate.run_if_supported(wrong, original, attrs), "changed device");
  require(!reg.can_prepare<Op>(a, original, attrs, {"unknown"}), "pinned fallback");

  // Secondary context on the same ordinal. Only release this test's context.
  CUcontext secondary = nullptr;
  require(cuCtxCreate(&secondary, 0, 0) == CUDA_SUCCESS, "create test context");
  {
    const auto cleanup = [](CUcontext c) { cuCtxDestroy(c); };
    std::unique_ptr<std::remove_pointer_t<CUcontext>, decltype(cleanup)> own(secondary, cleanup);
    require(!reg.can_prepare<Op>(b, original, attrs, {id}), "foreign stream prepared");
    require(!candidate.run_if_supported(b, original, attrs), "foreign stream executed");
  }
  for (unsigned pass = 0; pass < 3; ++pass) {
    const Context &ctx = pass == 1 ? b : a;
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    const size_t off = pass == 1 ? 1 : 8;
    for (size_t i = 0; i < n; ++i) {
      x.values[i + off] = pass == 1 ? Word(0x3000 + i % 8192) : Word(i);
      g.values[i + off] = pass ? Word(i) : Word(0x3c00);
    }
    x.upload(stream); g.upload(stream); out.upload(stream); ref.upload(stream);
    const auto grad = pass == 2 ? view(x, off) : view(g, off);
    const Op::Args args{grad, view(x, off), view(out, off)};
    baseline.run(ctx, {grad, view(x, off), view(ref, off)});
    require(candidate.run_if_supported(ctx, args, attrs), "stream/address rebind");
    checked(cudaStreamSynchronize(stream));
    const auto expected = ref.read();
    auto actual = out.read();
    if (actual != expected) {
      const auto pos = std::mismatch(actual.begin(), actual.end(), expected.begin()).first - actual.begin();
      std::cerr << "n=" << n << " pass=" << pass << " position=" << pos
                << " actual=" << actual[pos] << " expected=" << expected[pos] << '\n';
      throw std::runtime_error("eager output bits differ from dev");
    }
    // Inspect a warmed submission on the rebound stream, without making a
    // general graph guarantee for CUB initialization or other toolkit builds.
    if (pass == 0) {
      Graph graph;
      capture_kernel_graph(graph, stream, 1, [&] { candidate.run(ctx, args); });
      checked(cudaMemsetAsync(out.at(off), 0, n * sizeof(Word), stream));
      checked(cudaGraphLaunch(graph.executable, stream));
      checked(cudaStreamSynchronize(stream));
    }
    require(out.read() == expected, "replay output bits differ from dev");
    require(x.read() == x.values && g.read() == g.values, "input modified");
    std::fill_n(actual.begin() + off, n, Word(0x5a5a));
    require(actual == out.values, "guard modified");
  }
  std::cout << "PASS " << candidate.provider_id() << " vs " << baseline.provider_id()
            << " dtype=" << int(dtype) << " tanh=" << tanh << " one_graph_kernel words=" << n * 3 << '\n';
}
} // namespace

int main() try {
  int count = 0;
  checked(cudaGetDeviceCount(&count));
  require(count == 1, "expose exactly one GPU");
  checked(cudaSetDevice(0));
  Stream first, second;
  Context a(Device(Device::Type::kNvidia, 0)), b(a.device);
  a.stream = first.handle;
  b.stream = second.handle;
  for (auto type : {DataType::kBFloat16, DataType::kFloat16})
    for (bool tanh : {false, true})
      for (size_t n : {65536, 65537}) check(a, b, type, tanh, n);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
