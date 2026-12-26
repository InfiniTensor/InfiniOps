#include <infini/ops/contracts/softmax_backward.h>
#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <type_traits>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using B = contracts::SoftmaxBackward;
using BF = infini::rt::BFloat16;

template <class T> T cast(float x) {
  if constexpr (std::is_same_v<T, float>) return x;
  else return BF::FromFloat(x);
}
double real(float x) { return x; }
double real(BF x) { return x.ToFloat(); }

template <class T> struct BufferPair {
  std::vector<T> host;
  std::unique_ptr<void, decltype(&cudaFree)> storage{nullptr, cudaFree};
  explicit BufferPair(size_t n) : host(n, cast<T>(-7)) {
    void *p = nullptr;
    checked(cudaMalloc(&p, bytes()));
    storage.reset(p);
  }
  size_t bytes() const { return host.size() * sizeof(T); }
  T *data() { return static_cast<T *>(storage.get()); }
  void upload() { checked(cudaMemcpy(data(), host.data(), bytes(), cudaMemcpyHostToDevice)); }
  void verify() {
    auto copy = host;
    checked(cudaMemcpy(copy.data(), data(), bytes(), cudaMemcpyDeviceToHost));
    require(!std::memcmp(copy.data(), host.data(), bytes()), "input modified");
  }
};

template <class T> void exercise(size_t w) {
  constexpr size_t rows = 12;
  const auto type = sizeof(T) == 2 ? DataType::kBFloat16 : DataType::kFloat32;
  const Device device(Device::Type::kHygon, 0);
  const auto &registry = sdk::global_registry();
  Stream streams[2];
  Context ctx(device);
  ctx.stream = streams[0].handle;
  const auto pitch = rows * w + 8;
  BufferPair<T> g(pitch * 2), y(pitch * 2), out(pitch * 2);
  auto view = [&](BufferPair<T> &b, size_t offset) {
    return Tensor(b.data() + offset, {rows, w}, type, device);
  };
  B::Args a{view(g, 0), view(y, 0), view(out, 0)};
  auto plan = registry.prepare<B>(ctx, a, {-1});
  require(plan.provider_id() == std::string("hygon.dtk.softmax_backward:") + B::hash,
          "wrong provider");
  require(!registry.can_prepare<B>(ctx, a, {-3}) && !registry.can_prepare<B>(ctx, a, {0}),
          "invalid or non-last axis");
  require(!registry.can_prepare<B>(Context(device), a, {1}), "missing stream");
  if (w) {
    require(!plan.run_if_supported(ctx, {view(g, 0), view(y, 0), view(g, 1)}, {-1}),
            "partial alias with grad");
    require(!plan.run_if_supported(ctx, {view(g, 0), view(y, 0), view(y, 0)}, {-1}),
            "exact alias with output");
    Tensor padded(g.data(), {rows, w}, type, device, {static_cast<Tensor::Stride>(w + 1), 1});
    require(!registry.can_prepare<B>(ctx, {padded, view(y, 0), view(out, 0)}, {1}),
            "padded rows");
  }
  std::vector<double> ref(out.host.size(), -7);
  std::vector<double> zero_expected(out.host.size(), 0);
  for (size_t off : {size_t(0), pitch + 1}) {
    for (size_t r = 0; r < rows; ++r) {
      auto first = off + r * w;
      double sum = 0;
      float terms[256] = {};
      for (size_t j = 0; j < w; ++j) {
        float grad = (int((j * 37 + r + off) % 127) - 63) / 32.f;
        float prob = (j % 7 == 2 || r == 1) ? 0.f : 1.f / w;
        if (r == 2) prob = j == w - 1;
        if (r == 3 && !j) grad = NAN;
        if (r == 4 && !j) grad = INFINITY;
        if (r == 5 && j == w - 1) grad = -INFINITY;
        if (r == 6 && !j) { prob = 0; grad = INFINITY; }
        if (r == 7) prob = NAN;
        if (r == 8 && !j) prob = INFINITY;
        if (r == 9 && w > 512) {
          prob = (j == 0 || j == 1 || j == 256 || j == 512) ? .25f : 0.f;
          grad = j == 0 ? 8.f : j == 256 ? -8.f : j == 512 ? 0x1p-21f : 0.f;
        }
        if (r == 11 && w == 3) {
          grad = j + 1;
          prob = j == 1 ? .5f : .25f;
        }
        if (r == 10) prob = j < w / 2 ? 0.f : 0.5f / w;
        g.host[first + j] = cast<T>(grad);
        y.host[first + j] = cast<T>(prob);
        const auto grad_value = real(g.host[first + j]);
        const auto prob_value = real(y.host[first + j]);
        sum += grad_value * prob_value;
        terms[j % 256] = std::fma(float(grad_value), float(prob_value), terms[j % 256]);
      }
      for (unsigned step = 128; step; step /= 2)
        for (unsigned i = 0; i < step; ++i) terms[i] += terms[i + step];
      for (size_t i = first; i < first + w; ++i) {
        ref[i] = real(y.host[i]) * (real(g.host[i]) - sum);
        // A mathematically zero unmasked result may have a small FP32 residual
        // (e.g. width 321). Keep the FP64 bound and check the original tree too.
        if (ref[i] == 0 && real(y.host[i]) != 0) {
          float residual = float(real(y.host[i])) * (float(real(g.host[i])) - terms[0]);
          require(std::abs(real(cast<T>(residual))) <= 1e-9, "FP64 zero residual bound");
          zero_expected[i] = real(cast<T>(residual));
        }
      }
    }
  }
  g.upload();
  y.upload();
  out.upload();
  // Nonblocking plan streams do not inherit default-stream uploads or fills.
  checked(cudaStreamSynchronize(nullptr));
  plan.run(ctx, a);
  checked(cudaStreamSynchronize(streams[0].handle));
  ctx.stream = streams[1].handle;
  auto off = pitch + 1;
  plan.run(ctx, {view(g, off), view(y, off), view(out, off)});
  checked(cudaStreamSynchronize(streams[1].handle));
  g.verify();
  y.verify();
  checked(cudaMemcpy(out.host.data(), out.data(), out.bytes(), cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < ref.size(); ++i) {
    double x = real(out.host[i]), z = ref[i];
    if (std::isnan(z)) require(std::isnan(x), "NaN propagation");
    else if (z == 0) require(x == zero_expected[i], "mask or FP32 zero residual");
    else if (std::isinf(z) || z == -7 || z == -0x1p-25)
      require(x == z, "infinity, guard, mask or cancellation");
    else require(std::abs(x - z) <= 1e-9 + (sizeof(T) == 2 ? .004 : 3e-6) * std::abs(z),
                 "FP64 mismatch");
  }
}
} // namespace

int main() {
  checked(cudaSetDevice(0));
  for (auto w : {0, 1, 3, 255, 256, 257, 316, 320, 321, 330, 384, 385, 448, 449,
                 511, 512, 513, 576, 577, 640, 641, 704, 705, 768, 769, 1023,
                 1024, 1025, 1026, 1279, 1280, 1281, 4095, 4096, 4097}) {
    std::cout << "width " << w << std::endl;
    exercise<float>(w);
    exercise<BF>(w);
  }
  std::cout << "FP64_REFERENCE_PASS" << std::endl;
}
