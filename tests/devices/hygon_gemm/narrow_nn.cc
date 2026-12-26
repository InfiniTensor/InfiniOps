// Standalone next SDK test. Build against dtk/gemm and dtk/narrow_gemm.
#include "../cuda_eager_fixture.h"
#include <infini/ops/contracts/gemm.h>
#include <infini/rt/extensions.h>

#include <cstring>
#include <iostream>
#include <algorithm>
#include <strings.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Op = contracts::Gemm;
constexpr int h = 8, m = 2048, k = 256, n = 80, count = h * m * n;
const Policy candidate{"hygon_narrow.hygon.linear_algebra.gemm.tile128"};

struct Storage {
  std::vector<float> data;
  std::unique_ptr<void, decltype(&cudaFree)> ptr{nullptr, cudaFree};

  explicit Storage(int size) : data(size + 32, -73.f) {
    void *p = nullptr;
    checked(cudaMalloc(&p, bytes()));
    ptr.reset(p);
  }
  float *at(int off) { return static_cast<float *>(ptr.get()) + off; }
  std::size_t bytes() const { return data.size() * sizeof(float); }
  void upload(cudaStream_t stream) {
    checked(cudaMemcpyAsync(ptr.get(), data.data(), bytes(), cudaMemcpyHostToDevice, stream));
  }
  void check() {
    std::vector<float> actual(data.size());
    checked(cudaMemcpy(actual.data(), ptr.get(), bytes(), cudaMemcpyDeviceToHost));
    require(!std::memcmp(actual.data(), data.data(), bytes()), "storage differs");
  }
};

void check_layout(bool interleave) {
  Context ctx(Device(Device::Type::kHygon, 0));
  Stream first, second;
  ctx.stream = first.handle;
  Storage a(h * m * k), b(h * k * n), y(count);
  auto args = [&](int off, float *dst) -> Op::Args {
    constexpr auto fp = DataType::kFloat32;
    return {Tensor(a.at(off), {h, m, k}, fp, ctx.device),
            Tensor(b.at(off), {h, k, n}, fp, ctx.device,
                   {interleave ? n : k * n, interleave ? h * n : n, 1}),
            Tensor(dst, {h, m, n}, fp, ctx.device)};
  };
  const auto &reg = sdk::global_registry();
  const Op::Attrs attrs{1.f, 0, 0, true, false, true};
  auto init = args(8, y.at(8));
  auto plan = reg.prepare_for<Op>(ctx, init, attrs, sdk::Use::Retained, candidate);
  require(plan.provider_id() == candidate.provider_id && !plan.workspace_size_in_bytes(),
          "wrong provider or workspace");
  require(reg.can_replace<Op>(ctx, init, attrs, candidate, true) == !interleave,
          "online eligibility differs from default domain");
  auto scaled = attrs;
  scaled.alpha = -1.f;
  require(!reg.can_prepare<Op>(ctx, init, scaled, candidate), "accepted scale");
  for (auto *bad : {a.at(8), b.at(9), y.at(9)}) {
    auto invalid = args(8, bad);
    require(!reg.can_prepare<Op>(ctx, invalid, attrs, candidate), "invalid binding");
    require(!plan.run_if_supported(ctx, invalid, attrs), "submitted invalid binding");
  }
  for (int off : {8, 12}) {
    const auto stream = off == 8 ? first.handle : second.handle;
    ctx.stream = stream;
    auto value = [&](int head, int row, int col) -> float & {
      int index = interleave ? row * h + head : head * k + row;
      return b.data[off + index * n + col];
    };
    for (int head = 0; head < h; ++head) {
      for (int t = 0; t < k; ++t)
        for (int col = 0; col < n; ++col)
          value(head, t, col) = ((head * 97 + t * 17 + col + off) % 251 - 125) / 32.f;
      for (int row = 0; row < m; ++row)
        for (int t = 0; t < k; ++t)
          a.data[off + (head * m + row) * k + t] = float(t == (row + head + off) % k);
    }
    std::fill(y.data.begin(), y.data.end(), -73.f);
    a.upload(stream);
    b.upload(stream);
    y.upload(stream);
    plan.run(ctx, args(off, y.at(off)));
    checked(cudaStreamSynchronize(stream));
    for (int head = 0; head < h; ++head)
      for (int row = 0; row < m; ++row)
        for (int col = 0; col < n; ++col)
          y.data[off + (head * m + row) * n + col] = value(head, (row + head + off) % k, col);
    a.check();
    b.check();
    y.check();
  }
}
} // namespace

int main(int argc, char **argv) try {
  int count = 0;
  char pci[64]{};
  checked(cudaGetDeviceCount(&count));
  require(argc == 2 && count == 1, "pass PCI ID with one visible device");
  checked(cudaDeviceGetPCIBusId(pci, sizeof(pci), 0));
  require(!strcasecmp(pci, argv[1]), "unexpected PCI device");
  infini::rt::set_runtime_device_type(Device::Type::kHygon);
  checked(cudaSetDevice(0));
  check_layout(false);
  check_layout(true);
  std::cout << "PASS narrow NN packed and interleaved " << pci << '\n';
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
