#include <infini/ops/contracts/softmax_backward.h>
#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Backward = contracts::SoftmaxBackward;
constexpr std::size_t width = 4096, rows = 16 * 4096, count = rows * width;
constexpr std::size_t chunk = 128 * width;
constexpr float guard = -93.f;

// Distinguish both grid halves even when otherwise repeating the stress rows.
void inputs(float *g, float *y, unsigned row) {
  for (unsigned j = 0; j < width; ++j) {
    unsigned v = (j + row * width) * 2654435761u;
    v ^= v >> 13;
    g[j] = (int(v & 65535) - 32768) * 0x1p-14f;
    y[j] = 0x1p-12f;
  }
  unsigned kind = row % 128;
  if (kind > 7) return;
  std::fill_n(y, width, 0.f);
  if (kind == 0) g[width - 1] = INFINITY; // even 0 * infinity contributes
  if (kind == 1) y[width - 1] = NAN;
  if (kind == 2) y[width - 1] = 1.f;
  if (kind == 3) g[0] = -INFINITY;
  if (kind == 4) std::fill_n(g, width, -0.f);
  if (kind == 5) {
    // The second FMA leaves -2^-48. Rounding the product first gives zero.
    g[0] = -1.f;
    g[256] = 1.f + 0x1p-23f;
    g[1] = g[2] = 0.f;
    y[0] = .25f;
    y[256] = .25f * (1.f - 0x1p-23f);
    y[1] = .5f;
    y[2] = 0x1p-25f;
  }
  if (kind == 6 || kind == 7) {
    // Straddle the boundary between the two groups of eight products.
    g[1] = 0.f;
    g[7 * 256] = 8.f;
    g[8 * 256] = kind == 6 ? -8.f : 0x1p-22f;
    g[15 * 256] = kind == 6 ? 0x1p-22f : -8.f;
    y[1] = y[7 * 256] = y[8 * 256] = y[15 * 256] = .25f;
  }
}

void verify(const float *g, const float *y, const float *out, unsigned row) {
  float sums[256] = {};
  for (unsigned j = 0; j < width; ++j)
    sums[j % 256] = std::fma(g[j], y[j], sums[j % 256]);
  for (unsigned step = 128; step; step /= 2)
    for (unsigned j = 0; j < step; ++j) sums[j] += sums[j + step];
  if (row % 128 == 5) require(sums[0] == -0x1p-48f, "FMA witness");
  if (row % 128 == 6) require(sums[0] == 0x1p-24f, "early cancellation");
  if (row % 128 == 7) require(sums[0] == 0.f, "late cancellation");
  for (unsigned j = 0; j < width; ++j) {
    const float dx = y[j] * (g[j] - sums[0]);
    if (std::isnan(dx) ? !std::isnan(out[j]) : std::memcmp(&dx, out + j, sizeof(dx))) {
      std::cerr << "mismatch row=" << row << " column=" << j << std::hexfloat
                << " expected=" << dx << " got=" << out[j] << '\n';
      throw std::runtime_error("ordered vision gradient");
    }
  }
}

auto allocate() {
  void *p = nullptr;
  checked(cudaMalloc(&p, 3 * (count + 16) * sizeof(float)));
  return std::unique_ptr<float, decltype(&cudaFree)>(static_cast<float *>(p), cudaFree);
}
} // namespace

int main() {
  checked(cudaSetDevice(0));
  Device device(Device::Type::kHygon, 0);
  Stream first, second;
  Context ctx(device);
  ctx.stream = first.handle;
  const auto &registry = sdk::global_registry();
  auto view = [&](void *p) { return Tensor(p, {1, 16, 4096, width}, DataType::kFloat32, device); };
  // One slab also keeps the rejected one-element-overlap views in bounds.
  auto slab = allocate();
  auto *grad = slab.get(), *prob = grad + count + 16, *dx = prob + count + 16;
  Backward::Args aligned{view(grad + 4), view(prob + 4), view(dx + 4)};
  auto plan = registry.prepare<Backward>(ctx, aligned, {-1});
  require(plan.provider_id() == std::string("hygon.dtk.softmax_backward:") + Backward::hash,
          "unexpected provider");
  for (auto *p : {grad + 4, prob + 4}) {
    for (auto *dest : {p, p + count - 1}) {
      Backward::Args bad{aligned.grad_output, aligned.output, view(dest)};
      require(!registry.can_prepare<Backward>(ctx, bad, {-1}) &&
                  !plan.run_if_supported(ctx, bad, {-1}), "output overlaps input");
    }
  }
  auto unaligned = view(reinterpret_cast<unsigned char *>(dx) + 1);
  require(!plan.run_if_supported(ctx, {aligned.grad_output, aligned.output, unaligned}, {-1}),
          "byte-misaligned result");
  std::vector<float> g(chunk), y(chunk), out(chunk), copy(chunk);
  constexpr auto bytes = chunk * sizeof(float);
  for (unsigned pass : {0u, 1u}) {
    ctx.stream = pass ? second.handle : first.handle;
    auto *a = grad + 4 + pass, *b = prob + 4 + 2 * pass;
    auto *c = dx + 4 + 3 * pass;
    for (unsigned i = 0; i < count; i += chunk) {
      for (unsigned j = 0; j < chunk; j += width) inputs(&g[j], &y[j], (i + j) / width);
      checked(cudaMemcpy(a + i, g.data(), bytes, cudaMemcpyHostToDevice));
      checked(cudaMemcpy(b + i, y.data(), bytes, cudaMemcpyHostToDevice));
    }
    checked(cudaMemset(c, 0xa5, count * sizeof(float)));
    for (auto *edge : {c - 1, c + count})
      checked(cudaMemcpy(edge, &guard, sizeof(float), cudaMemcpyHostToDevice));
    // Nonblocking plan streams do not inherit default-stream uploads or fills.
    checked(cudaStreamSynchronize(nullptr));
    plan.run(ctx, {view(a), view(b), view(c)});
    checked(cudaStreamSynchronize(pass ? second.handle : first.handle));
    for (unsigned i = 0; i < count; i += chunk) {
      for (unsigned j = 0; j < chunk; j += width) inputs(&g[j], &y[j], (i + j) / width);
      checked(cudaMemcpy(copy.data(), a + i, bytes, cudaMemcpyDeviceToHost));
      require(!std::memcmp(copy.data(), g.data(), bytes), "gradient modified");
      checked(cudaMemcpy(copy.data(), b + i, bytes, cudaMemcpyDeviceToHost));
      require(!std::memcmp(copy.data(), y.data(), bytes), "probability modified");
      checked(cudaMemcpy(out.data(), c + i, bytes, cudaMemcpyDeviceToHost));
      for (unsigned j = 0; j < chunk; j += width)
        verify(&g[j], &y[j], &out[j], (i + j) / width);
    }
    for (auto *edge : {c - 1, c + count}) {
      float v;
      checked(cudaMemcpy(&v, edge, sizeof(v), cudaMemcpyDeviceToHost));
      require(v == guard, "output guard");
    }
    std::cout << plan.provider_id() << " pass=" << pass << " elements=" << count << std::endl;
  }
}
