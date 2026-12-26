// Standalone next SDK regression for the D=72 Hygon Matmul tile.
// Exercise non-square probability views so a transpose cannot pass by symmetry.
#include "../cuda_eager_fixture.h"
#include <infini/ops/contracts/matmul.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <strings.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using BF = infini::rt::BFloat16;
using Op = contracts::Matmul;
constexpr auto dtype = DataType::kBFloat16;
constexpr int h = 16, m = 65, k = 129, d = 72;

struct Storage {
  explicit Storage(int size) : host(size + 16, BF{0x4555}) {
    void *ptr = nullptr;
    checked(cudaMalloc(&ptr, bytes()));
    dev.reset(ptr);
  }

  BF *at(int index) { return static_cast<BF *>(dev.get()) + index; }
  std::size_t bytes() const { return host.size() * sizeof(BF); }
  void upload(cudaStream_t stream) {
    checked(cudaMemcpyAsync(dev.get(), host.data(), bytes(), cudaMemcpyHostToDevice, stream));
  }

  void verify(bool allow_nan = false) {
    std::vector<BF> actual(host.size());
    checked(cudaMemcpy(actual.data(), dev.get(), bytes(), cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < actual.size(); ++i) {
      if (allow_nan && std::isnan(host[i].ToFloat()))
        require(std::isnan(actual[i].ToFloat()), "expected NaN");
      else
        require(actual[i].bits == host[i].bits, "PV storage mismatch");
    }
  }
  std::vector<BF> host;
  std::unique_ptr<void, decltype(&cudaFree)> dev{nullptr, cudaFree};
};

void exercise(Device device, bool transposed) {
  Context ctx(device);
  Stream first, second;
  Storage p(h * m * k), v(h * k * d), y(h * m * d);
  auto args = [&](int off) -> Op::Args {
    return {Tensor(p.at(off), {h, m, k}, dtype, device,
                   {m * k, transposed ? 1 : k, transposed ? m : 1}),
            Tensor(v.at(off), {h, k, d}, dtype, device, {d, h * d, 1}),
            Tensor(y.at(off), {h, m, d}, dtype, device)};
  };

  ctx.stream = first.handle;
  auto initial = args(8);
  auto plan = functional::prepare_matmul(ctx, initial.input, initial.other, initial.out);
  require(plan.provider_id() == "hygon_dtk.hygon.linear_algebra.matmul.strided", "wrong provider");
  require(plan.workspace_size_in_bytes() == 0, "unexpected workspace");
  for (int trial : {0, 1, 2}) {
    ctx.stream = trial == 0 ? first.handle : trial == 1 ? second.handle : nullptr;
    const int off = 8 + trial;
    const auto a = args(off);
    for (auto *src : {&p, &v})
      for (int delta : {0, 1}) {
        const Tensor alias(src->at(off + delta), a.out.shape(), dtype, device);
        const Op::Args bad{a.input, a.other, alias};
        require(!sdk::global_registry().can_prepare<Op>(ctx, bad, {}), "accepted PV overlap");
        bool rejected = false;
        try {
          plan.run(ctx, bad);
        } catch (const std::invalid_argument &) {
          rejected = true;
        }
        require(rejected, "accepted PV overlap on rebind");
      }

    auto prob = [&](int head, int row, int t) -> BF & {
      return p.host[off + head * m * k + (transposed ? t * m + row : row * k + t)];
    };
    auto value = [&](int head, int t, int col) -> BF & {
      return v.host[off + (t * h + head) * d + col];
    };
    for (int head = 0; head < h; ++head) {
      for (int row = 0; row < m; ++row)
        for (int t = 0; t < k; ++t) {
          // A permutation and a dense row with mass 128/128 plus one zero.
          const int pick = (row * 7 + head + k - 1) % k;
          prob(head, row, t) = BF::FromFloat(trial ? float(t != pick) / 128 : float(t == pick));
        }
      for (int t = 0; t < k; ++t)
        for (int col = 0; col < d; ++col)
          value(head, t, col) = BF::FromFloat(((head * 19 + t * 11 + col + trial) % 127 - 63) / 8.f);
    }
    if (trial == 2) {
      const float inf = std::numeric_limits<float>::infinity();
      prob(1, m - 1, 0) = BF::FromFloat(std::numeric_limits<float>::quiet_NaN());
      value(h - 1, k - 1, d - 1) = BF::FromFloat(inf);
      value(2, 0, 0) = BF::FromFloat(-inf);
      value(3, 1, 1) = BF::FromFloat(-0.f);
    }
    std::fill(y.host.begin(), y.host.end(), BF{0x4555});
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    p.upload(stream);
    v.upload(stream);
    y.upload(stream);
    // The reference below overwrites the host staging buffer.
    checked(cudaStreamSynchronize(stream));
    for (int head = 0; head < h; ++head)
      for (int row = 0; row < m; ++row)
        for (int col = 0; col < d; ++col) {
          float sum = 0;
          for (int t = 0; t < k; ++t)
            sum += prob(head, row, t).ToFloat() * value(head, t, col).ToFloat();
          y.host[off + (head * m + row) * d + col] = BF::FromFloat(sum);
        }
    plan.run(ctx, a);
    checked(cudaStreamSynchronize(stream));
    p.verify();
    v.verify();
    y.verify(true);
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "pass the expected PCI bus ID");
    int count = -1;
    checked(cudaGetDeviceCount(&count));
    require(count == 1, "expected one visible device");
    char bus[64]{};
    checked(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0));
    require(strcasecmp(bus, argv[1]) == 0, "wrong PCI bus ID");
    checked(cudaSetDevice(0));
    for (bool transpose : {false, true})
      exercise(Device(Device::Type::kHygon, 0), transpose);
    std::cout << "HYGON_MATMUL_PV_PASS " << bus << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
