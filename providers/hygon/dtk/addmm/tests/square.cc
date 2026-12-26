// Standalone against a typed Hygon Addmm + Gemm SDK built with
// INFINIOPS_HYGON_ADDMM_SQUARE=ON. Supply the visible device ordinal.
#include "tests/devices/cuda_eager_fixture.h"
#include <infini/ops/contracts/addmm.h>
#include <infini/ops/contracts/gemm.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <string>

namespace {
using namespace infini::ops;
using namespace verification::cuda_fixture;
using Addmm = contracts::Addmm;
using Gemm = contracts::Gemm;
using BF = infini::rt::BFloat16;
constexpr auto dtype = DataType::kBFloat16;
constexpr std::size_t pad = 16;
constexpr BF guard{0x5a5a};

struct Matrix {
  std::vector<BF> host;
  std::unique_ptr<void, decltype(&cudaFree)> storage{nullptr, cudaFree};
  explicit Matrix(std::size_t count) : host(count + 2 * pad, guard) {
    void *p = nullptr;
    checked(cudaMalloc(&p, bytes()));
    storage.reset(p);
  }
  BF *data() const { return static_cast<BF *>(storage.get()); }
  std::size_t bytes() const { return host.size() * sizeof(BF); }
  void upload() const { checked(cudaMemcpy(data(), host.data(), bytes(), cudaMemcpyHostToDevice)); }
  std::vector<BF> read() const {
    std::vector<BF> result(host.size());
    checked(cudaMemcpy(result.data(), data(), bytes(), cudaMemcpyDeviceToHost));
    checked(cudaStreamSynchronize(nullptr));
    return result;
  }
  void verify() const {
    require(!std::memcmp(host.data(), read().data(), bytes()), "changed operand or guard");
  }
};

void exercise(Device device, std::size_t m, std::size_t k) {
  Matrix x(m * k), w(k * k), bias(k), out(m * k), product(m * k);
  Stream first, second;
  Context ctx(device);
  ctx.stream = first.handle;
  const auto &registry = sdk::global_registry();
  auto bind = [&](std::size_t offset) -> Addmm::Args {
    return {{bias.data() + offset, {k}, dtype, device},
            {x.data() + offset, {m, k}, dtype, device},
            {w.data() + offset, {k, k}, dtype, device, {1, Tensor::Stride(k)}},
            {out.data() + offset, {m, k}, dtype, device}};
  };
  const auto initial = bind(pad);
  auto plan = registry.prepare<Addmm>(ctx, initial, {});
  require(plan.provider_id() == "hygon.dtk.addmm.vision.bf16" && !plan.workspace_size_in_bytes(),
          "expected workspace-free vision Addmm");
  auto reject = [&](const Addmm::Args &args, const Addmm::Attrs &attrs) {
    require(!registry.can_prepare<Addmm>(ctx, args, attrs) &&
                !plan.run_if_supported(ctx, args, attrs), "unexpected vision binding");
  };
  reject(initial, {1, 0});
  reject(initial, {-1, 1});
  reject(bind(pad + 1), {});
  reject({initial.bias, initial.input, Tensor(w.data() + pad, {k, k}, dtype, device),
          initial.out}, {});
  auto output_alias = initial;
  output_alias.out.data() = x.data() + pad;
  reject(output_alias, {});
  auto bias_alias = initial;
  bias_alias.bias.data() = x.data() + pad + 8;
  reject(bias_alias, {});

  std::mt19937 gen(143);
  for (int pass = 0; pass < 3; ++pass) {
    ctx.stream = pass == 2 ? nullptr : (pass ? second.handle : first.handle);
    const auto offset = pad - pass * 8;
    const auto args = bind(offset);
    auto fill = [&](Matrix &a, std::size_t count) {
      std::fill(a.host.begin(), a.host.end(), guard);
      for (std::size_t i = offset; i < offset + count; ++i)
        a.host[i] = pass ? BF::FromFloat(std::ldexp(float(int(gen() % 511) - 255),
                                                   int(gen() % 23) - 18)) : BF{0};
    };
    fill(x, m * k);
    fill(w, k * k);
    fill(bias, k);
    if (!pass) {
      // RNE(1 + 2^-8) - 1 = 0. Adding bias before rounding produces 2^-8.
      for (std::size_t i = 0; i < m; ++i) {
        x.host[offset + i * k] = BF::FromFloat(1);
        x.host[offset + i * k + k - 1] = BF::FromFloat(1.f / 16);
      }
      for (std::size_t j = 0; j < k; ++j) {
        w.host[offset + j * k] = BF::FromFloat(1);
        w.host[offset + j * k + k - 1] = BF::FromFloat(1.f / 16);
        bias.host[offset + j] = BF::FromFloat(-1);
      }
    }
    for (const auto *a : {&x, &w, &bias, &out, &product}) a->upload();
    checked(cudaStreamSynchronize(nullptr));
    const Gemm::Args g{args.input, args.other, Tensor(product.data() + offset, {m, k}, dtype, device)};
    auto mul = registry.prepare<Gemm>(ctx, g, {});
    require(mul.provider_id() == std::string("pilot.hygon.gemm.0:") + Gemm::hash,
            "expected DTK Gemm reference");
    mul.run(ctx, g);
    plan.run(ctx, args);
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    x.verify();
    w.verify();
    bias.verify();
    const auto dots = product.read(), actual = out.read();
    for (std::size_t i = 0; i < actual.size(); ++i) {
      if (i < offset || i >= offset + m * k) {
        require(actual[i].bits == guard.bits && dots[i].bits == guard.bits, "overrun");
        continue;
      }
      const auto b = bias.host[offset + (i - offset) % k];
      const auto expected = BF::FromFloat(dots[i].ToFloat() + b.ToFloat());
      require(actual[i].bits == expected.bits && (pass || actual[i].bits == 0),
              "square Addmm rounding or accumulation mismatch");
    }
  }
  std::cout << "verified M=" << m << " K=N=" << k << '\n';
}
} // namespace

int main(int argc, char **argv) try {
  require(argc == 2, "usage: square ORDINAL");
  const int ordinal = std::stoi(argv[1]);
  checked(cudaSetDevice(ordinal));
  const Device device(Device::Type::kHygon, ordinal);
  exercise(device, 4096, 1152);
  exercise(device, 256, 4096);
  exercise(device, 2048, 1152);
  exercise(device, 1024, 1024);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
