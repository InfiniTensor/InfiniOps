#include <infini/ops/contracts/patch_projection.h>
#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <iostream>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using P = contracts::PatchProjection;
using B = infini::rt::BFloat16;
using Values = std::vector<B>;
constexpr auto dtype = DataType::kBFloat16;
constexpr size_t channels = 1152, patches = 4096, taps = 588;
const Policy policy{"hygon.dtk.patch_projection.rgb896"};

struct Storage {
  std::unique_ptr<void, decltype(&cudaFree)> data{nullptr, cudaFree};
  explicit Storage(const Values &host) {
    void *ptr = nullptr;
    checked(cudaMalloc(&ptr, host.size() * sizeof(B)));
    data.reset(ptr);
    checked(cudaMemcpy(ptr, host.data(), host.size() * sizeof(B), cudaMemcpyHostToDevice));
  }
  B *at(size_t offset) const { return static_cast<B *>(data.get()) + offset; }
  void verify(const Values &expected) const {
    Values actual(expected.size());
    const auto bytes = expected.size() * sizeof(B);
    checked(cudaMemcpy(actual.data(), data.get(), bytes, cudaMemcpyDeviceToHost));
    require(!std::memcmp(actual.data(), expected.data(), bytes), "BF16 contents or guards changed");
  }
};

void check(const Context &ctx, const Context &other, bool bias) {
  constexpr size_t patterns = 13;
  const auto guard = B::FromFloat(-891.f);
  Values x(3 * 896 * 896 + 4, guard), w(channels * taps + 4, guard), b(channels + 4, guard);
  Values initial(channels * patches + 4, guard), expected = initial;
  auto pixel = [](int pattern, int k) {
    return B::FromFloat(pattern ? ((pattern * 37 + k * 13) % 127 - 63) / 27.f : 1.f);
  };
  for (size_t p = 0; p < patches; ++p)
    for (size_t k = 0; k < taps; ++k) {
      const size_t row = k / 196 * 896 + p / 64 * 14 + k / 14 % 14;
      x[1 + row * 896 + p % 64 * 14 + k % 14] = pixel(p % patterns, k);
    }
  for (size_t c = 0; c < channels; ++c) {
    b[1 + c] = B::FromFloat(c ? (c % 97) / 31.f : 1.f);
    auto *filter = w.data() + 1 + c * taps;
    for (int k = 0; k < int(taps); ++k)
      filter[k] = B::FromFloat(c < 2 ? 0.f : ((int(c) * 17 + k * 43) % 89 - 44) / 21.f);
    // Bias-last and intermediate BF16 rounding give distinct answers.
    if (!c) {
      filter[0] = B::FromFloat(0x1p24f);
      filter[1] = B::FromFloat(-0x1p24f);
    } else if (c == 1) {
      filter[0] = B::FromFloat(1.f);
      filter[1] = filter[2] = B::FromFloat(0x1p-8f);
    }
    for (size_t pat = 0; pat < patterns; ++pat) {
      float sum = bias ? b[1 + c].ToFloat() : 0.f;
      for (size_t k = 0; k < taps; ++k)
        sum = std::fma(pixel(pat, k).ToFloat(), filter[k].ToFloat(), sum);
      for (size_t p = pat; p < patches; p += patterns)
        expected[1 + p * channels + c] = B::FromFloat(sum);
    }
  }

  const auto d = ctx.device;
  Storage dx(x), dw(w), db(b), old(initial), out(initial);
  auto args = [&](size_t offset, const Storage &dst) {
    P::Args a{Tensor(dx.at(offset), {1, 3, 896, 896}, dtype, d),
              Tensor(dw.at(offset), {channels, 3, 14, 14}, dtype, d), std::nullopt,
              Tensor(dst.at(offset), {patches, channels}, dtype, d)};
    if (bias) a.bias.emplace(db.at(offset), Tensor::Shape{channels}, dtype, d);
    return a;
  };
  auto aligned = args(2, old), rebound = args(1, out);
  const auto &registry = sdk::global_registry();
  auto plan = registry.prepare<P>(ctx, aligned, {}, policy);
  require(plan.provider_id() == policy.provider_id && !plan.workspace_size_in_bytes(),
          "unexpected projection provider or workspace");
  auto rejected = [&](P::Args a) {
    require(!registry.can_prepare<P>(ctx, a, {}, policy), "unexpected projection eligibility");
    require(!plan.run_if_supported(other, a, {}), "invalid rebound submission");
  };
  auto reject_y = [&](Tensor y) { rejected({rebound.x, rebound.w, rebound.bias, y}); };
  auto reject_x = [&](Tensor x) { rejected({x, rebound.w, rebound.bias, rebound.y}); };
  reject_y(Tensor(dx.at(1), {patches, channels}, dtype, d));
  reject_y(Tensor(dw.at(2), {patches, channels}, dtype, d));
  if (bias) {
    rejected({rebound.x, rebound.w, Tensor(out.at(5), {channels}, dtype, d), rebound.y});
    rejected({rebound.x, rebound.w, Tensor(db.at(1), {channels}, dtype, d, {2}), rebound.y});
  }
  reject_x(Tensor(dx.at(1), {1, 3, 895, 896}, dtype, d));
  reject_x(Tensor(dx.at(1), {1, 3, 896, 896}, dtype, d, {2408448, 1, 2688, 3}));
  reject_y(Tensor(out.at(1), {patches, channels}, dtype, d, {1, 4096}));
  rejected({Tensor(dx.at(1), {patches, taps}, dtype, d),
            Tensor(dw.at(1), {channels, 3, 1, 14, 14}, dtype, d), rebound.bias, rebound.y});
  reject_x(Tensor(reinterpret_cast<char *>(dx.at(1)) + 1, {1, 3, 896, 896}, dtype, d));

  rejected({rebound.x, Tensor(dw.at(1), {channels, 3, 14, 14}, dtype, d, {588, 1, 42, 3}),
            rebound.bias, rebound.y});
  rejected({rebound.x, Tensor(dw.at(1), {1151, 3, 14, 14}, dtype, d), std::nullopt,
            Tensor(out.at(1), {patches, 1151}, dtype, d)});
  rejected({Tensor(dx.at(1), {1, 3, 448, 448}, dtype, d),
            Tensor(dw.at(1), {1024, 3, 14, 14}, dtype, d), std::nullopt,
            Tensor(out.at(1), {1024, 1024}, dtype, d)});

  plan.run(other, rebound);
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(other.stream)));
  out.verify(expected);
  old.verify(initial);
  dx.verify(x);
  dw.verify(w);
  db.verify(b);
  // Rebind every operand again, now with aligned pairs and all reads
  // sharing one allocation. An old output binding must stay untouched.
  Values ones(x.size(), B::FromFloat(1.f));
  Storage same(ones), fresh(initial);
  P::Args shared{Tensor(same.at(2), {1, 3, 896, 896}, dtype, d),
                 Tensor(same.at(2), {channels, 3, 14, 14}, dtype, d), std::nullopt,
                 Tensor(fresh.at(2), {patches, channels}, dtype, d)};
  if (bias) shared.bias.emplace(same.at(2), Tensor::Shape{channels}, dtype, d);
  plan.run(ctx, shared);
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
  out.verify(expected);
  old.verify(initial);
  same.verify(ones);
  std::fill_n(initial.begin() + 2, channels * patches, B::FromFloat(bias ? 589.f : 588.f));
  fresh.verify(initial);
  std::cout << "PASS token-major bias=" << bias << " outputs=" << channels * patches << '\n';
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "expected one visible DCU and its PCI address");
    int count = 0;
    char bus[64]{};
    checked(cudaGetDeviceCount(&count));
    require(count == 1, "unexpected visible device count");
    checked(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0));
    std::string pci(bus);
    std::transform(pci.begin(), pci.end(), pci.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    require(pci == argv[1], "wrong physical device");
    checked(cudaSetDevice(0));
    Stream a, b;
    Context ctx(Device(Device::Type::kHygon, 0)), other(ctx.device);
    ctx.stream = a.handle;
    other.stream = b.handle;
    check(ctx, other, true);
    check(ctx, other, false);
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
