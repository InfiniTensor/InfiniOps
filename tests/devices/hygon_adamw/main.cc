// Installed modern ATen + DTK SDK. Exercise both sides of the 32-shard
// boundary and rebind the same plan to a different alignment and stream.
#include "../cuda_eager_fixture.h"
#include <infini/ops/contracts/multi_tensor_adamw_cast.h>
#include <infini/rt/device_guard.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <strings.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Adam = contracts::MultiTensorAdamwCast;
using D = DataType;
using Word = std::uint16_t;

template<class T>
struct Storage {
  std::vector<T> expected;
  std::unique_ptr<void, decltype(&cudaFree)> ptr{nullptr, cudaFree};
  explicit Storage(std::size_t n) : expected(n + 16, T(37)) {
    void *p = nullptr;
    checked(cudaMalloc(&p, bytes()));
    ptr.reset(p);
  }
  std::size_t bytes() const { return expected.size() * sizeof(T); }
  T *at(std::size_t i) { return static_cast<T *>(ptr.get()) + i; }
  void upload() { checked(cudaMemcpy(ptr.get(), expected.data(), bytes(), cudaMemcpyHostToDevice)); }
  void verify(const char *name) {
    std::vector<T> result(expected.size());
    checked(cudaMemcpy(result.data(), ptr.get(), bytes(), cudaMemcpyDeviceToHost));
    require(!std::memcmp(result.data(), expected.data(), bytes()), name);
  }
};

Word bf16(float x) {
  std::uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  return Word((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

void exercise(Context ctx, Stream &second, std::size_t tail) {
  constexpr std::size_t count = 33;
  const std::size_t n = 32 * 1028 + tail;
  Storage<Word> g(n), p(n);
  Storage<float> w(n), m(n), v(n);
  Storage<std::int64_t> step(count);
  auto bind = [&](std::size_t offset, int alias) {
    Adam::Args a;
    for (std::size_t j = 0; j < count; ++j) {
      const std::size_t len = j == 32 ? tail : 1028;
      const auto i = offset + j * 1028;
      a.grad.emplace_back(Tensor(g.at(i), {len}, D::kBFloat16, ctx.device));
      a.master.emplace_back(Tensor(w.at(i), {1, len}, D::kFloat32, ctx.device));
      a.m.emplace_back(Tensor(m.at(i), {len}, D::kFloat32, ctx.device));
      a.v.emplace_back(Tensor(v.at(i), {len}, D::kFloat32, ctx.device));
      a.step.emplace_back(Tensor(step.at(alias == 1 && j == 32 ? 0 : j), {}, D::kInt64, ctx.device));
      a.param.emplace_back(Tensor(alias == 2 && !j ? g.at(i + 1) : p.at(i), {len}, D::kBFloat16, ctx.device));
    }
    return a;
  };
  const Adam::Attrs attrs{0.5, 0., 0., 1., 0.25};
  const Policy policy{std::string("aten.") + Adam::key};
  auto plan = functional::prepare_multi_tensor_adamw_cast_args(ctx, bind(8, 0), attrs, policy);
  require(plan.provider_id() == std::string("aten.") + Adam::key, "unexpected provider");
  for (unsigned offset : {8, 1}) {
    if (offset == 1) ctx.stream = second.handle;
    for (std::size_t j = 0; j < count; ++j)
      step.expected[j] = j == 32 ? std::numeric_limits<std::int64_t>::max() - 1 : j;
    for (std::size_t i = offset; i < n + offset; ++i) {
      g.expected[i] = i % 3 == 0 ? 0 : i % 3 == 1 ? 0x3f80 : 0xbf80;
      w.expected[i] = float(int(i % 97) - 48) * 0.03125f + 0x1.000002p-2f;
      m.expected[i] = -1;
      v.expected[i] = 2;
      p.expected[i] = 0xdead;
    }
    g.upload();
    w.upload();
    m.upload();
    v.upload();
    step.upload();
    p.upload();
    auto verify = [&] {
      g.verify("gradient");
      w.verify("master");
      m.verify("first moment");
      v.verify("second moment");
      step.verify("independent steps");
      p.verify("rounded parameter");
    };
    // A conflict in the final entry must reject the whole operation
    // before even the first batch can update its counters or moments.
    for (int alias : {1, 2}) {
      require(!plan.run_if_supported(ctx, bind(offset, alias), attrs), "aliased rebind accepted");
      checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
      verify();
    }
    plan.run(ctx, bind(offset, 0));
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    for (std::size_t j = 0; j < count; ++j) ++step.expected[j];
    for (std::size_t i = offset; i < n + offset; ++i) {
      const float grad = i % 3 == 0 ? 0.f : i % 3 == 1 ? 1.f : -1.f;
      m.expected[i] = grad;
      v.expected[i] = grad * grad;
      // With both betas zero the correction is exactly one. The decay
      // must round before the update, including cancellation near 0.25.
      const volatile float decayed = w.expected[i] * 0.875f;
      w.expected[i] = decayed - grad * 0.25f;
      p.expected[i] = bf16(w.expected[i]);
    }
    verify();
    std::cout << "PASS " << plan.provider_id() << " tail=" << tail << " offset=" << offset << std::endl;
  }
}
} // namespace

int main() try {
  const char *expected = std::getenv("INFINIOPS_TEST_HYGON_PCI");
  require(expected && *expected, "set INFINIOPS_TEST_HYGON_PCI");
  int count = 0;
  checked(cudaGetDeviceCount(&count));
  require(count == 1, "isolate one Hygon device");
  char pci[64]{};
  checked(cudaDeviceGetPCIBusId(pci, sizeof(pci), 0));
  require(!strcasecmp(expected, pci), "PCI mismatch");
  infini::rt::DeviceGuard active(Device::Type::kHygon, 0, true);
  Stream first, second;
  Context ctx(Device(Device::Type::kHygon, 0));
  ctx.stream = first.handle;
  for (auto tail : {1, 4, 1023, 1024, 1025, 32772}) exercise(ctx, second, tail);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
