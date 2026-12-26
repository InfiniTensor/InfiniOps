#include "../cuda_eager_fixture.h"
#include <infini/ops/contracts/attention_with_kv_cache.h>
#include <cmath>
#include <cstring>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Op = contracts::FlashAttnWithKvcache;
using BF = infini::rt::BFloat16;

template<class T> struct Array {
  std::vector<T> host;
  std::unique_ptr<void, decltype(&cudaFree)> ptr{nullptr, cudaFree};
  explicit Array(std::size_t n) : host(n + 2) {
    void *p = nullptr;
    checked(cudaMalloc(&p, bytes()));
    ptr.reset(p);
  }
  std::size_t bytes() const { return host.size() * sizeof(T); }
  T *data() const { return static_cast<T *>(ptr.get()) + 1; }
  T &operator[](int i) { return host[i + 1]; }
  void upload() const {
    checked(cudaMemcpy(ptr.get(), host.data(), bytes(), cudaMemcpyHostToDevice));
  }
  void check() const {
    std::vector<T> actual(host.size());
    checked(cudaMemcpy(actual.data(), ptr.get(), bytes(), cudaMemcpyDeviceToHost));
    require(!std::memcmp(actual.data(), host.data(), bytes()), "incorrect output, input or guard");
  }
};

void test(Context ctx, cudaStream_t other, std::size_t heads, std::size_t page) {
  constexpr std::size_t blocks = 8, groups = 8;
  const auto bf = DataType::kBFloat16, i32 = DataType::kInt32;
  const auto d = ctx.device;
  Array<BF> queries(heads * 128), keys(blocks * page * 1024), values(blocks * page * 1024);
  Array<BF> first(heads * 128), second(heads * 128);
  Array<int> lengths(1), pages(blocks);
  auto bind = [&](BF *output) {
    return Op::Args{Tensor(queries.data(), {1,1,heads,128}, bf, d),
                    Tensor(keys.data(), {blocks,page,groups,128}, bf, d),
                    Tensor(values.data(), {blocks,page,groups,128}, bf, d),
                    Tensor(output, {1,1,heads,128}, bf, d),
                    Tensor(lengths.data(), {1}, i32, d), Tensor(pages.data(), {1,blocks}, i32, d)};
  };
  auto plan = sdk::global_registry().prepare<Op>(ctx, bind(first.data()), {});
  require(plan.provider_id() == "hygon.dtk.attention.paged", "wrong KV provider");
  require(plan.capture_safe(), "paged decode lost capture support");
  const auto zero = BF::FromFloat(0.f), poison = BF::FromFloat(NAN);
  std::fill(queries.host.begin(), queries.host.end(), zero);
  queries.upload();
  int iteration = 0;
  for (int n : {0, 1, 15, 16, 17, 23, 55, 87, 0}) {
    auto &out = iteration++ % 2 ? first : second;
    lengths[0] = n;
    std::fill(keys.host.begin(), keys.host.end(), poison);
    std::fill(values.host.begin(), values.host.end(), poison);
    std::fill(out.host.begin(), out.host.end(), poison);
    for (int i = 0; i < int(blocks); ++i)
      pages[i] = i * int(page) < n ? (3 * i + iteration) % blocks : -1;
    // Uniform scores. Only the first and last live tokens contribute.
    for (int j = 0; j < n; ++j) {
      const int base = (pages[j / page] * page + j % page) * 1024;
      for (int c = 0; c < 1024; ++c) {
        keys[base + c] = zero;
        values[base + c] = BF::FromFloat(float(n * ((j == 0 && c % 2 == 0) +
                                                      (j == n - 1 && c % 2 == 1))) *
                                           (c / 128 % 2 ? -1.f : 1.f));
      }
    }
    lengths.upload();
    pages.upload();
    keys.upload();
    values.upload();
    out.upload();
    plan.run(ctx, bind(out.data()));
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    for (std::size_t h = 0; h < heads; ++h)
      for (int c = 0; c < 128; ++c)
        out[h * 128 + c] = n ? BF::FromFloat(h / (heads / groups) % 2 ? -1.f : 1.f) : zero;
    out.check();
    queries.check();
    keys.check();
    values.check();
    pages.check();
    lengths.check();
  }
  auto reject = [&](const Context &context, BF *out) {
    try {
      plan.run(context, bind(out));
    } catch (const std::invalid_argument &) {
      return;
    }
    throw std::runtime_error("invalid decode binding accepted");
  };
  reject(ctx, queries.data());
  reject(ctx, keys.data() + 1);
  reject(ctx, reinterpret_cast<BF *>(reinterpret_cast<char *>(first.data()) + 1));
  ctx.stream = other;
  reject(ctx, first.data());
}
} // namespace

int main() {
  int count = 0;
  checked(cudaGetDeviceCount(&count));
  require(count == 1, "expose a single Hygon device");
  checked(cudaSetDevice(0));
  Stream owner, other;
  Context ctx(Device(Device::Type::kHygon, 0));
  ctx.stream = owner.handle;
  test(ctx, other.handle, 16, 16);
  test(ctx, other.handle, 40, 16);
  test(ctx, other.handle, 16, 32);
  std::cout << "Hygon KV page16 and fallback passed\n";
}
