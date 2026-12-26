#include <infini/ops/contracts/gemm.h>
#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <type_traits>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using BF = infini::rt::BFloat16;

template<class T> T encode(float x) {
  if constexpr (std::is_same_v<T, BF>) return BF::FromFloat(x);
  else return x;
}

template<class T> float decode(T x) {
  if constexpr (std::is_same_v<T, BF>) return x.ToFloat();
  else return x;
}

template<class T> struct Storage {
  std::unique_ptr<void, decltype(&cudaFree)> ptr{nullptr, cudaFree};
  std::vector<T> host;

  explicit Storage(std::size_t count) : host(count + 16, encode<T>(-55.f)) {
    void *p = nullptr;
    checked(cudaMalloc(&p, bytes()));
    ptr.reset(p);
  }
  std::size_t bytes() const { return host.size() * sizeof(T); }
  T *data() const { return static_cast<T *>(ptr.get()) + 8; }
  void write() { checked(cudaMemcpy(ptr.get(), host.data(), bytes(), cudaMemcpyHostToDevice)); }
  std::vector<T> read() const {
    std::vector<T> copy(host.size());
    checked(cudaMemcpy(copy.data(), ptr.get(), bytes(), cudaMemcpyDeviceToHost));
    return copy;
  }
};

// Inputs are physically [token, head, channel]. A nontrivial head stride
// rules out the default BLAS provider even for the fallback samples.
template<class T>
void exercise(Device device, std::size_t heads, std::size_t m, std::size_t n,
              std::size_t k, bool transpose, bool extreme) {
  constexpr auto dt = std::is_same_v<T, BF> ? DataType::kBFloat16 : DataType::kFloat32;
  Storage<T> x(heads * m * k + 1), w(heads * n * k + 1), out(heads * m * n);
  const auto step = Tensor::Stride(k), pitch = Tensor::Stride(heads * k);
  Stream first, second;
  Context ctx(device);
  functional::GemmAttrs attrs;
  attrs.trans_b = transpose;
  attrs.alpha = -0.75f;
  std::mt19937 rng(143);
  auto left = [&](int shift) {
    return Tensor(x.data() + shift, {heads, m, k}, dt, device, {step, pitch, 1});
  };
  auto right = [&](int shift) {
    return transpose ? Tensor(w.data() + shift, {heads, n, k}, dt, device, {step, pitch, 1})
                     : Tensor(w.data() + shift, {heads, k, n}, dt, device, {step, 1, pitch});
  };
  const Tensor y(out.data(), {heads, m, n}, dt, device);
  ctx.stream = first.handle;
  auto plan = functional::prepare_gemm(ctx, left(0), right(0), y, attrs);
  require(plan.provider_id() == "hygon_dtk.hygon.linear_algebra.gemm.strided" &&
              plan.workspace_size_in_bytes() == 0, "unexpected GEMM plan");

  // A rebound address may have only natural element alignment.
  for (int shift : {0, 1}) {
    for (auto *input : {&x, &w}) {
      for (auto &v : input->host)
        v = encode<T>((int(rng() % 63) - 31) / 32.f);
      input->write();
    }
    if (!extreme && std::is_same_v<T, float>) {
      // Fused accumulation gives -2^-26 here. Rounding the product first
      // loses that residual, even with exactly the same channel order.
      auto *row = x.host.data() + 8 + shift;
      auto *col = w.host.data() + 8 + shift;
      std::fill_n(row, k, encode<T>(0.f));
      row[0] = encode<T>(-1.f);
      col[0] = encode<T>(1.f);
      row[1] = encode<T>(1.f + 0x1p-13f);
      col[1] = encode<T>(1.f - 0x1p-13f);
      x.write();
      w.write();
    }
    if (extreme) {
      auto *row = x.host.data() + 8 + shift;
      row[0] = encode<T>(std::numeric_limits<float>::infinity());
      row[k] = encode<T>(std::numeric_limits<float>::quiet_NaN());
      row[2 * k] = encode<T>(0x1p120f);
      row[3 * k] = encode<T>(-0.f);
      x.write();
    }
    out.write();
    ctx.stream = shift ? second.handle : first.handle;
    plan.run(ctx, {left(shift), right(shift), y});
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    const auto got = out.read();
    require(!std::memcmp(x.read().data(), x.host.data(), x.bytes()) &&
                !std::memcmp(w.read().data(), w.host.data(), w.bytes()), "GEMM changed inputs");
    for (std::size_t i = 0; i < got.size(); ++i) {
      float expected = -55.f;
      if (i >= 8 && i < got.size() - 8) {
        const auto index = i - 8, h = index / n / m;
        const auto a = 8 + shift + (index / n % m * heads + h) * k;
        const auto b = 8 + shift + (index % n * heads + h) * k;
        double sum = 0;
        for (std::size_t j = 0; j < k; ++j)
          sum += double(decode(x.host[a + j])) * decode(w.host[b + j]);
        expected = decode(encode<T>(-0.75f * float(sum)));
      }
      const float actual = decode(got[i]);
      require(actual == expected || (std::isnan(actual) && std::isnan(expected)),
              "incorrect head score or output guard");
    }
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 3, "usage: hygon_gemm_scores ORDINAL PCI");
    const int ordinal = std::stoi(argv[1]);
    checked(cudaSetDevice(ordinal));
    char pci[64]{};
    checked(cudaDeviceGetPCIBusId(pci, sizeof(pci), ordinal));
    require(std::string(pci) == argv[2], "wrong device");
    Device device(Device::Type::kHygon, ordinal);
    for (auto k : {71, 72, 73}) {
      exercise<float>(device, 4, 33, 17, k, false, true);
      exercise<BF>(device, 4, 33, 17, k, true, true);
    }
    exercise<float>(device, 16, 113, 127, 72, true, false);
    exercise<BF>(device, 16, 113, 127, 72, false, false);
    std::cout << "HYGON_HEAD_SCORES_PASS\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
