// Installed next SDK test. Run with one visible GPU and its expected PCI ID.
#include "../cuda_eager_fixture.h"
#include <infini/ops/contracts/multi_tensor_adamw_cast.h>
#include <cuda.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>
#include <strings.h>
#include <type_traits>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Adam = contracts::MultiTensorAdamwCast;
using D = DataType;
using Word = std::uint16_t;

template<class T>
struct BufferPair {
  std::vector<T> host;
  std::unique_ptr<void, decltype(&cudaFree)> device{nullptr, cudaFree};
  explicit BufferPair(std::size_t n) : host(n + 16, T(37)) {
    void *p{};
    checked(cudaMalloc(&p, bytes()));
    device.reset(p);
  }
  std::size_t bytes() const { return host.size() * sizeof(T); }
  T *at(std::size_t i) { return static_cast<T *>(device.get()) + i; }
  void upload() { checked(cudaMemcpy(at(0), host.data(), bytes(), cudaMemcpyHostToDevice)); }
  void verify(const char *what) {
    std::vector<T> actual(host.size());
    checked(cudaMemcpy(actual.data(), at(0), bytes(), cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < host.size(); ++i) {
      if (!std::memcmp(&actual[i], &host[i], sizeof(T))) continue;
      if constexpr (std::is_same_v<T, float>)
        if (std::isnan(actual[i]) && std::isnan(host[i])) continue;
      throw std::runtime_error(std::string(what) + " mismatch at " + std::to_string(i));
    }
  }
};

Word narrow(float x) {
  if (std::isnan(x)) return 0x7fff;
  std::uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  return Word((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

void exercise(Context ctx, Stream &second, CUstream foreign, std::size_t tail, Adam::Attrs c,
              std::optional<Word> first_writeback = std::nullopt) {
  constexpr std::size_t count = 65, length = 1024;
  std::size_t offsets[count + 1]{};
  for (std::size_t j = 0; j < count; ++j) {
    // Keep the first packet all-short in some cases. In others, mix
    // multi-block shards with independently aligned and misaligned tails.
    const auto size = j + 1 == count ? tail : tail > 16384 && j % 5 == 2 ? tail + j : length;
    offsets[j + 1] = offsets[j] + size;
  }
  const auto n = offsets[count];
  BufferPair<Word> g(n), p(n);
  BufferPair<float> w(n), m(n), v(n);
  BufferPair<std::int64_t> t(count);
  auto bind = [&](std::size_t offset) {
    Adam::Args a;
    for (std::size_t j = 0; j < count; ++j) {
      const auto len = offsets[j + 1] - offsets[j];
      const auto i = offset + offsets[j];
      a.grad.emplace_back(Tensor(g.at(i), {len}, D::kBFloat16, ctx.device));
      a.master.emplace_back(Tensor(w.at(i), {1, len}, D::kFloat32, ctx.device));
      a.m.emplace_back(Tensor(m.at(i), {len}, D::kFloat32, ctx.device));
      a.v.emplace_back(Tensor(v.at(i), {len}, D::kFloat32, ctx.device));
      a.step.emplace_back(Tensor(t.at(j), {}, D::kInt64, ctx.device));
      a.param.emplace_back(Tensor(p.at(i), {len}, D::kBFloat16, ctx.device));
    }
    return a;
  };
  auto plan = functional::prepare_multi_tensor_adamw_cast_args(ctx, bind(8), c);
  require(plan.provider_id() == "nvidia.cuda.multi_tensor_adamw_cast", "wrong provider");
  require(!plan.workspace_size_in_bytes(), "unexpected scratch");
  for (unsigned offset : {8, 1}) {
    if (offset == 1) ctx.stream = second.handle;
    for (std::size_t j = 0; j < count; ++j)
      t.host[j] = j + 1 == count ? std::numeric_limits<std::int64_t>::max() - 3 : j;
    for (std::size_t i = offset; i < offset + n; ++i) {
      g.host[i] = (i - offset) / length == 1 ? 0 : narrow((int(i % 17) - 8) * .03125f);
      w.host[i] = (int(i % 257) - 128) * .0625f;
      m.host[i] = float(int(i % 23) - 11) / 17.f;
      v.host[i] = float(i % 41) / 41.f;
      p.host[i] = 0xdead;
    }
    g.host[offset] = 0x7fc1;
    g.host[offset + 1] = 0xff80;
    w.host[offset + 2] = INFINITY;
    w.host[offset + 3] = 0x1.01p0f;
    w.host[offset + 4] = 0x1.03p0f;
    w.host[offset + 5] = -0.f;
    g.host[offset + 6] = 0x8000;
    m.host[offset + 6] = -1.f;
    if (first_writeback) {
      // At lr=1e-7 and the default betas, direct division gives master
      // 0xb1848020. Reciprocal multiplication gives 0xb1847ffe (BF16 0xb184).
      g.host[offset + 7] = 0xb898;
      w.host[offset + 7] = -0x1.bep-24f;
      m.host[offset + 7] = v.host[offset + 7] = 0.f;
    }
    g.upload();
    p.upload();
    w.upload();
    m.upload();
    v.upload();
    t.upload();
    // Nonblocking streams do not implicitly wait for the upload stream.
    checked(cudaDeviceSynchronize());
    auto verify = [&] {
      checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
      g.verify("read-only gradient");
      w.verify("master");
      m.verify("m");
      v.verify("v");
      t.verify("step");
      p.verify("BF16 parameter");
    };
    auto a = bind(offset);
    auto reject = [&](Adam::Args bad) {
      require(!plan.run_if_supported(ctx, bad, c), "invalid binding accepted");
    };
    auto bad = a;
    bad.step.pop_back();
    bad.step.push_back(a.step.front());
    reject(bad);
    bad = bind(offset);
    bad.m.pop_back();
    bad.m.push_back(a.v.back());
    reject(bad);
    bad = bind(offset);
    bad.grad.pop_back();
    bad.grad.push_back(Tensor(nullptr, {tail}, D::kBFloat16, ctx.device));
    reject(bad);
    bad = bind(offset);
    bad.grad.pop_back();
    bad.grad.push_back(Tensor(g.at(offset), {0}, D::kBFloat16, ctx.device));
    reject(bad);
    bad = bind(offset);
    bad.param.pop_back();
    bad.param.push_back(Tensor(g.at(offset + 1), {tail}, D::kBFloat16, ctx.device));
    reject(bad);
    bad = bind(offset);
    bad.param.pop_back();
    reject(bad);
    reject({});
    bad = bind(offset);
    bad.grad.pop_back();
    bad.grad.push_back(Tensor(g.at(offset + offsets[count - 1]), {tail}, D::kFloat16, ctx.device));
    reject(bad);
    bad = bind(offset);
    bad.step.pop_back();
    bad.step.push_back(Tensor(t.at(count - 1), {1}, D::kInt64, ctx.device));
    reject(bad);
    auto changed = c;
    changed.lr += .5;
    require(!plan.run_if_supported(ctx, a, changed), "changed attributes accepted");
    auto wrong = ctx;
    wrong.stream = nullptr;
    require(!plan.run_if_supported(wrong, a, c), "null stream");
    wrong.stream = foreign;
    require(!plan.run_if_supported(wrong, a, c), "foreign stream");
    verify();
    for (int iteration = 0; iteration < 3; ++iteration) {
      plan.run(ctx, a);
      for (std::size_t j = 0; j < count; ++j) {
        const auto step = ++t.host[j];
        const float rate = float(-c.lr / (1. - std::pow(c.beta1, double(step))));
        const float divisor = float(std::sqrt(1. - std::pow(c.beta2, double(step))));
        for (auto i = offset + offsets[j]; i < offset + offsets[j + 1]; ++i) {
          std::uint32_t bits = unsigned(g.host[i]) << 16;
          float grad;
          std::memcpy(&grad, &bits, sizeof(bits));
          const float weight = float(1. - c.beta1);
          const float delta = grad - m.host[i];
          m.host[i] = weight < .5f ? std::fma(weight, delta, m.host[i])
                                    : std::fma(-delta, 1.f - weight, grad);
          const float prev = v.host[i] * float(c.beta2);
          v.host[i] = std::fma(float(1. - c.beta2), grad * grad, prev);
          const volatile float scaled = std::sqrt(v.host[i]) / divisor;
          const float denom = scaled + float(c.eps);
          const float decayed = w.host[i] * float(1. - c.lr * c.wd);
          w.host[i] = std::fma(rate, m.host[i] / denom, decayed);
          p.host[i] = narrow(w.host[i]);
        }
      }
      if (!iteration && first_writeback)
        require(p.host[offset + 7] == *first_writeback, "AdamW division rounding changed");
      verify();
    }
    std::cout << "PASS " << plan.provider_id() << " tail=" << tail << " offset=" << offset
              << " lr=" << c.lr << std::endl;
  }
}
} // namespace

int main() try {
  int count = 0;
  checked(cudaGetDeviceCount(&count));
  require(count == 1, "isolate one GPU");
  char pci[64]{};
  checked(cudaDeviceGetPCIBusId(pci, sizeof(pci), 0));
  auto expected = std::getenv("INFINIOPS_TEST_NVIDIA_PCI");
  require(expected && !strcasecmp(pci, expected), "set INFINIOPS_TEST_NVIDIA_PCI to the GPU bus ID");
  checked(cudaSetDevice(0));
  Stream first, second;
  CUcontext other{}, popped{};
  CUstream foreign{};
  require(cuCtxCreate(&other, 0, 0) == CUDA_SUCCESS, "second context");
  require(cuStreamCreate(&foreign, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS, "second context stream");
  require(cuCtxPopCurrent(&popped) == CUDA_SUCCESS && popped == other, "restore primary context");
  Context ctx(Device(Device::Type::kNvidia, 0));
  ctx.stream = first.handle;
  for (auto tail : {1, 1023, 1024, 1025, 16383, 16384, 16385, 65537})
    exercise(ctx, second, foreign, tail, {1e-5, .9, .999, 1e-8, .01});
  exercise(ctx, second, foreign, 257, {1e-7, .9, .999, 1e-8, .01}, 0xb185);
  exercise(ctx, second, foreign, 4097, {.5, .5, .75, 1., 0.});
  exercise(ctx, second, foreign, 4, {0., 0., 0., 1., 0.});
  // The complements remain nonzero even when both betas round to 1.f.
  exercise(ctx, second, foreign, 16385, {1e-5, 1. - 0x1p-26, 1. - 0x1p-27, 1e-8, .01});
  exercise(ctx, second, foreign, 524289, {1e-5, 1. - 0x1p-32, 1. - 0x1p-34, 1e-8, .01});
  require(cuCtxDestroy(other) == CUDA_SUCCESS, "destroy context");
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
