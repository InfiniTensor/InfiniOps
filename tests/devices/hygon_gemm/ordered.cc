#include <infini/ops/contracts/gemm.h>
#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Gemm = contracts::Gemm;
using Bits = std::uint16_t;
constexpr auto dtype = DataType::kBFloat16;
constexpr std::size_t k = 17408, n = 8;
constexpr Bits guard = 0x4321;

struct Storage {
  std::vector<Bits> host;
  std::unique_ptr<void, decltype(&cudaFree)> device{nullptr, cudaFree};
  explicit Storage(std::size_t count) : host(count + 16, guard) {
    void *ptr = nullptr;
    checked(cudaMalloc(&ptr, bytes()));
    device.reset(ptr);
  }
  std::size_t bytes() const { return host.size() * sizeof(Bits); }
  Bits *data() const { return static_cast<Bits *>(device.get()); }
  void upload() const {
    checked(cudaMemcpy(data(), host.data(), bytes(), cudaMemcpyHostToDevice));
  }
  void verify() const {
    std::vector<Bits> result(host.size());
    checked(cudaMemcpy(result.data(), data(), bytes(), cudaMemcpyDeviceToHost));
    require(result == host, "ordered GEMM output, input or guard mismatch");
  }
};

enum class Layout { View, Transpose, Row, Padded };

void exercise(Device d, std::size_t m, Layout layout) {
  const bool column = layout != Layout::Row;
  const std::size_t pitch = k + (layout == Layout::Padded);
  Storage a(m * pitch), b(k * n), y(m * n);
  auto bind = [&](std::size_t shift) {
    const Tensor x(a.data() + shift, {m, k}, dtype, d, {Tensor::Stride(pitch), 1});
    const Tensor w = layout == Layout::Transpose
                         ? Tensor(b.data() + shift, {n, k}, dtype, d)
                         : Tensor(b.data() + shift, {k, n}, dtype, d,
                                  column ? Tensor::Strides{1, k} : Tensor::Strides{n, 1});
    return Gemm::Args{x, w, Tensor(y.data() + shift, {m, n}, dtype, d)};
  };
  Stream first, second;
  Context ctx(d);
  ctx.stream = first.handle;
  Gemm::Attrs attrs{};
  attrs.trans_b = layout == Layout::Transpose;
  attrs.allow_reduced_precision_reduction = true;
  const auto &registry = sdk::global_registry();
  const bool small = m <= 120;
  require(bool(registry.can_prepare<Gemm>(ctx, bind(0), attrs)) == small,
          "changed BF16 permission threshold");
  if (!small) attrs.allow_reduced_precision_reduction = false;
  auto plan = registry.prepare<Gemm>(ctx, bind(0), attrs);
  const auto expected = small ? "hygon_dtk.hygon.linear_algebra.gemm.strided"
                              : std::string("pilot.hygon.gemm.0:") + Gemm::hash;
  require(plan.provider_id() == expected && !plan.workspace_size_in_bytes(), "wrong GEMM plan");
  for (int shift : {0, 1}) {
    if (!small && shift) break;
    ctx.stream = shift ? second.handle : first.handle;
    std::fill(a.host.begin(), a.host.end(), guard);
    std::fill(b.host.begin(), b.host.end(), guard);
    std::fill(y.host.begin(), y.host.end(), guard);
    y.upload();
    for (std::size_t c = 0; c < n; ++c) {
      for (std::size_t p = 0; p < k; ++p) {
        auto &weight = b.host[shift + (column ? c * k + p : p * n + c)];
        weight = p == 1 ? 0x4000 : 0x3f80; // 2 or 1
        if (p == k - 1) weight = 0x3f80 + c;
      }
    }
    for (std::size_t r = 0; r < m; ++r) {
      auto *row = a.host.data() + shift + r * pitch;
      std::fill_n(row, k, 0);
      row[k - 1] = 0x3f80;
      // Only the ordered domain promises these particular cancellations.
      if (small && r % 3 == 0) {
        row[0] = 0xff7f; // -max + max * 2 rounds to max in one FMA
        row[1] = 0x7f7f;
        row[2] = 0xff7f;
      } else if (small && r % 3 == 1) {
        row[127] = 0x4c00; // 2^25 + 1 - 2^25 rounds to zero
        row[128] = 0x3f80;
        row[129] = 0xcc00;
      }
      if (r % 2) row[k - 1] = 0xbf80;
      for (std::size_t c = 0; c < n; ++c)
        y.host[shift + r * n + c] = (r % 2 ? 0xbf80 : 0x3f80) + c;
    }
    a.upload();
    b.upload();
    checked(cudaStreamSynchronize(nullptr));
    plan.run(ctx, bind(shift));
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    y.verify();
    a.verify();
    b.verify();
  }
}
} // namespace

int main() try {
  int count = 0;
  checked(cudaGetDeviceCount(&count));
  require(count == 1, "restrict visibility to one admitted Hygon device");
  checked(cudaSetDevice(0));
  const Device d(Device::Type::kHygon, 0);
  for (auto m : {1, 106, 115, 117, 119, 120, 121, 128, 316, 330})
    for (auto layout : {Layout::View, Layout::Transpose, Layout::Row})
      exercise(d, m, layout);
  exercise(d, 119, Layout::Padded);
  std::cout << "ordered BF16 projection and fallback passed\n";
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
