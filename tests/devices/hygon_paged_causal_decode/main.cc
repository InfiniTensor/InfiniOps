#include "../cuda_eager_fixture.h"
#include <infini/ops/contracts/paged_causal_decode.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using BF = infini::rt::BFloat16;
using Decode = contracts::PagedCausalDecode;

template<class T> struct Storage {
  std::vector<T> host;
  std::unique_ptr<void, decltype(&cudaFree)> ptr{nullptr, cudaFree};
  explicit Storage(std::size_t n) : host(n + 2) {
    void *p = nullptr;
    checked(cudaMalloc(&p, bytes()));
    ptr.reset(p);
  }
  // Natural scalar alignment only, with guards at either end.
  T *data() const { return static_cast<T *>(ptr.get()) + 1; }
  std::size_t bytes() const { return host.size() * sizeof(T); }
  T &operator[](std::size_t i) { return host[i + 1]; }
  void upload() const {
    checked(cudaMemcpy(ptr.get(), host.data(), bytes(), cudaMemcpyHostToDevice));
  }
  void check() const {
    std::vector<T> actual(host.size());
    checked(cudaMemcpy(actual.data(), ptr.get(), bytes(), cudaMemcpyDeviceToHost));
    require(!std::memcmp(actual.data(), host.data(), bytes()), "data or guard mismatch");
  }
};

struct Request {
  Storage<BF> q{2048}, k{8 * 16 * 1024}, v{8 * 16 * 1024}, out{2048};
  Storage<int> length{1}, pages{8};

  Decode::Args bind(const Context &ctx) const {
    const auto d = ctx.device;
    const auto bf = DataType::kBFloat16, i = DataType::kInt32;
    return {Tensor(q.data(), {1,1,16,128}, bf, d), Tensor(k.data(), {8,16,8,128}, bf, d),
            Tensor(v.data(), {8,16,8,128}, bf, d), Tensor(length.data(), {1}, i, d),
            Tensor(pages.data(), {1,8}, i, d), Tensor(out.data(), {1,1,16,128}, bf, d)};
  }

  void reset(int n, int rotation) {
    const auto zero = BF::FromFloat(0), poison = BF::FromFloat(NAN);
    std::fill(q.host.begin(), q.host.end(), zero);
    std::fill(k.host.begin(), k.host.end(), poison);
    std::fill(v.host.begin(), v.host.end(), poison);
    std::fill(out.host.begin(), out.host.end(), poison);
    length[0] = n;
    for (int i = 0; i < 8; ++i) pages[i] = 16 * i < n ? (5 * i + rotation) % 8 : -1;
    for (int h = 0; h < 16; ++h) q[128 * h + (h % 2 ? 127 : 0)] = BF::FromFloat(1);
    // Paired query heads select the first and last live key respectively.
    // With scale 1, exp(-256) rounds to zero, so the answer is exact.
    for (int j = 0; j < n; ++j) {
      const int row = (pages[j / 16] * 16 + j % 16) * 1024;
      for (int h = 0; h < 8; ++h) {
        const int base = row + h * 128;
        for (int c = 0; c < 128; ++c) {
          k[base + c] = zero;
          v[base + c] = BF::FromFloat(float((j * 7 + h * 13 + c + rotation) % 251));
        }
        if (!j) k[base] = BF::FromFloat(256);
        if (j == n - 1) k[base + 127] = BF::FromFloat(256);
      }
    }
    q.upload();
    k.upload();
    v.upload();
    pages.upload();
    length.upload();
    out.upload();
    for (int h = 0; h < 16; ++h)
      for (int c = 0; c < 128; ++c) {
        const int j = h % 2 ? n - 1 : 0;
        out[h * 128 + c] = n ? BF::FromFloat(float((j * 7 + (h / 2) * 13 + c + rotation) % 251)) : zero;
      }
  }

  void check() const {
    q.check();
    k.check();
    v.check();
    pages.check();
    length.check();
    out.check();
  }
};
// DTK evaluates the maximum on rounded scores and the weight exponent
// with a fused scale/subtract. Both scores round to 37748744, while the
// residuals are -2 and +1. Storing rounded scores alone would return 0.5.
void check_score_rounding(const Context &ctx) {
  Request r;
  r.reset(2, 0);
  for (int h = 0; h < 16; ++h) {
    r.q[h * 128] = BF::FromFloat(1);
    r.q[h * 128 + 1] = BF::FromFloat(1);
  }
  for (int j = 0; j < 2; ++j) {
    for (int h = 0; h < 8; ++h) {
      const int base = j * 1024 + h * 128;
      r.k[base] = BF::FromFloat(25165824);
      r.k[base + 1] = BF::FromFloat(j ? 6 : 4);
      r.k[base + 127] = BF::FromFloat(0);
      for (int c = 0; c < 128; ++c) r.v[base + c] = BF::FromFloat(float(j));
    }
  }
  r.q.upload();
  r.k.upload();
  r.v.upload();
  const auto expected = BF::FromFloat(float(1. / (1. + std::exp(-3.))));
  for (int i = 0; i < 2048; ++i) r.out[i] = expected;
  auto plan = sdk::global_registry().prepare<Decode>(ctx, r.bind(ctx), {128, 1.5});
  plan.run(ctx, r.bind(ctx));
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
  r.check();
}
} // namespace

int main() {
  int count = 0;
  checked(cudaGetDeviceCount(&count));
  require(count == 1, "expose a single Hygon device");
  checked(cudaSetDevice(0));
  Stream first, second;
  Context ctx(Device(Device::Type::kHygon, 0));
  ctx.stream = first.handle;
  check_score_rounding(ctx);
  Request a, b;
  auto plan = sdk::global_registry().prepare<Decode>(ctx, a.bind(ctx), {128, 1.});
  require(plan.provider_id() == "hygon_dtk.hygon.attention.paged_causal_decode.native", "provider");
  int i = 0;
  for (int n : {0, 1, 3, 4, 15, 16, 17, 23, 55, 87, 128, 0}) {
    Request &r = i % 2 ? b : a;
    ctx.stream = i % 2 ? second.handle : first.handle;
    r.reset(n, i++ % 8);
    plan.run(ctx, r.bind(ctx));
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    r.check();
  }
  const auto args = a.bind(ctx);
  auto reject = [&](const Tensor &out) {
    try {
      plan.run(ctx, {args.q, args.k_cache, args.v_cache, args.cache_seqlens, args.block_table, out});
    } catch (const std::invalid_argument &) {
      return;
    }
    throw std::runtime_error("invalid output accepted");
  };
  reject(args.q);
  reject(Tensor(a.k.data() + 1, args.out.shape(), args.out.dtype(), ctx.device));
  reject(Tensor(reinterpret_cast<char *>(a.out.data()) + 1, args.out.shape(), args.out.dtype(), ctx.device));
  a.check();
  b.check();
  std::cout << "Hygon paged causal decode passed\n";
}
