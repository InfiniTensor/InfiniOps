// Hygon Matmul v1. Cover every score without a second device score matrix.
#include "../cuda_eager_fixture.h"
#include <infini/ops/contracts/matmul.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <strings.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using BF = infini::rt::BFloat16;
using Op = contracts::Matmul;
constexpr auto dtype = DataType::kBFloat16;
constexpr int heads = 16, tokens = 4096, width = 72, pitch = heads * width;

struct Storage {
  std::unique_ptr<void, decltype(&cudaFree)> base{nullptr, cudaFree};
  std::vector<BF> host;

  explicit Storage(int count) : host(count + 17, BF{0xdead}) {
    void *p = nullptr;
    checked(cudaMalloc(&p, bytes()));
    base.reset(p);
  }

  std::size_t bytes() const { return host.size() * sizeof(BF); }
  BF *data() const { return static_cast<BF *>(base.get()); }
  void upload(cudaStream_t stream) {
    checked(cudaMemcpyAsync(data(), host.data(), bytes(), cudaMemcpyHostToDevice, stream));
  }
  void verify() const {
    std::vector<BF> actual(host.size());
    checked(cudaMemcpy(actual.data(), data(), bytes(), cudaMemcpyDeviceToHost));
    require(!std::memcmp(host.data(), actual.data(), bytes()), "input or guard changed");
  }
};

// Exact dot product of two sign vectors = 72 - 2 * Hamming distance.
// Use independent bits for each channel of each token and head.
struct Signs {
  std::uint64_t first;
  unsigned tail;
  float at(int j) const {
    return ((j < 64 ? first >> j : tail >> (j - 64)) & 1) ? -1.f : 1.f;
  }
  float dot(Signs b) const {
    return width - 2 * (__builtin_popcountll(first ^ b.first) + __builtin_popcount(tail ^ b.tail));
  }
};

struct Panel {
  Storage storage{tokens * pitch};
  std::vector<Signs> signs = std::vector<Signs>(tokens * heads);

  void fill(std::mt19937_64 &rng, int offset) {
    for (int i = 0; i < tokens * heads; ++i) {
      signs[i] = {rng(), unsigned(rng() & 255)};
      for (int j = 0; j < width; ++j)
        storage.host[offset + i * width + j] = BF::FromFloat(signs[i].at(j));
    }
  }
};

void exercise(Device device) {
  Context ctx(device);
  Stream first, second;
  ctx.stream = first.handle;
  Panel q, k;
  Storage out(heads * tokens * tokens);
  auto args = [&](std::size_t m, int row, int col, int offset) -> Op::Args {
    return {Tensor(q.storage.data() + offset + row * pitch, {heads, m, width},
                   dtype, device, {width, pitch, 1}),
            Tensor(k.storage.data() + offset + col * pitch, {heads, width, m},
                   dtype, device, {width, 1, pitch}),
            Tensor(out.data() + offset, {heads, m, m}, dtype, device)};
  };
  const auto &registry = sdk::global_registry();
  // Current tiled provider supports at most 2048 rows and columns. Keep
  // the full reduction intact and rebind four quadrants in that case.
  const bool direct = bool(registry.can_prepare<Op>(ctx, args(tokens, 0, 0, 8), {}));
  const int m = direct ? tokens : tokens / 2;
  const auto initial = args(m, 0, 0, 8);
  require(!registry.can_prepare<Op>(ctx, initial, {true}), "accepted BF16 FullFp32");
  auto plan = functional::prepare_matmul(ctx, initial.input, initial.other, initial.out);
  const auto bytes_required = plan.workspace_size_in_bytes();
  std::unique_ptr<void, decltype(&cudaFree)> scratch{nullptr, cudaFree};
  if (bytes_required) {
    void *p = nullptr;
    checked(cudaMalloc(&p, bytes_required));
    scratch.reset(p);
    ctx.workspace = p;
    ctx.workspace_size_in_bytes = bytes_required - 1;
    require(!plan.run_if_supported(ctx, initial, {}), "accepted undersized workspace");
    ctx.workspace_size_in_bytes = bytes_required;
  }
  std::cout << plan.provider_id() << " direct=" << direct << " tile=" << m << '\n';
  for (int shift : {0, 1}) {
    auto *alias = out.data() + 8 + shift;
    const Tensor a(alias, initial.input.shape(), dtype, device, initial.input.strides());
    const Tensor b(alias, initial.other.shape(), dtype, device, initial.other.strides());
    for (const auto &bad : {Op::Args{a, initial.other, initial.out},
                            Op::Args{initial.input, b, initial.out}}) {
      require(!registry.can_prepare<Op>(ctx, bad, {}), "accepted overlap");
      require(!plan.run_if_supported(ctx, bad, {}), "accepted overlap on rebind");
    }
  }

  const Tensor changed(q.storage.data() + 8, initial.input.shape(), dtype, device);
  require(!plan.run_if_supported(ctx, {changed, initial.other, initial.out}, {}),
          "accepted changed input strides");

  std::mt19937_64 rng(143);
  for (int offset : {8, 9}) {
    q.fill(rng, offset);
    k.fill(rng, offset);
    // A BF16 midpoint, a cancellation sensitive to K order, and nonfinite
    // rows. Verify these directly, independently of the sign-vector oracle.
    auto *special = q.storage.host.data() + offset;
    std::fill_n(special, 6 * width, BF::FromFloat(0.f));
    special[0] = BF::FromFloat(1.f);
    special[71] = BF::FromFloat(0x1p-8f);
    special[width] = BF::FromFloat(0x1p30f);
    special[width + 1] = BF::FromFloat(1.f);
    special[width + 2] = BF::FromFloat(-0x1p30f);
    special[2 * width] = BF::FromFloat(std::numeric_limits<float>::infinity());
    special[3 * width] = BF::FromFloat(-std::numeric_limits<float>::infinity());
    special[4 * width] = BF::FromFloat(std::numeric_limits<float>::quiet_NaN());
    special[4 * width + 1] = BF::FromFloat(-0.f);
    special[5 * width] = BF::FromFloat(0x1p30f);
    special[5 * width + 16] = BF::FromFloat(1.f);
    special[5 * width + 32] = BF::FromFloat(-0x1p30f);
    auto stream = offset == 8 ? first.handle : second.handle;
    ctx.stream = stream;
    q.storage.upload(stream);
    k.storage.upload(stream);
    for (int row = 0; row < tokens; row += m)
      for (int col = 0; col < tokens; col += m) {
        const int count = heads * m * m;
        const auto bytes = (count + 17) * sizeof(BF);
        checked(cudaMemsetAsync(out.data(), 0xad, bytes, stream));
        plan.run(ctx, args(m, row, col, offset));
        checked(cudaMemcpyAsync(out.host.data(), out.data(), bytes, cudaMemcpyDeviceToHost, stream));
        checked(cudaStreamSynchronize(stream));
        for (int i = 0; i < 17; ++i)
          require(out.host[i < offset ? i : count + i].bits == 0xadad, "output guard changed");
        for (int h = 0; h < heads; ++h)
          for (int i = 0; i < m; ++i) {
            const int x = (row + i) * heads + h;
            for (int j = 0; j < m; ++j) {
              const auto w = k.signs[(col + j) * heads + h];
              float expected = q.signs[x].dot(w);
              if (x < 6) {
                expected = 0;
                for (int t = 0; t < width; ++t)
                  expected += special[x * width + t].ToFloat() * w.at(t);
              }
              const auto got = out.host[offset + (h * m + i) * m + j];
              const bool ok = std::isnan(expected) ? std::isnan(got.ToFloat())
                                                   : got.bits == BF::FromFloat(expected).bits;
              if (!ok) {
                std::cerr << "head=" << h << " row=" << row + i << " col=" << col + j
                          << " expected=" << expected << " actual=" << got.ToFloat() << '\n';
                throw std::runtime_error("D72 score mismatch");
              }
            }
          }
      }
    q.storage.verify();
    k.storage.verify();
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "pass expected PCI bus ID");
    int count = 0;
    checked(cudaGetDeviceCount(&count));
    require(count == 1, "expected one visible device");
    char pci[64]{};
    checked(cudaDeviceGetPCIBusId(pci, sizeof(pci), 0));
    require(!strcasecmp(pci, argv[1]), "wrong PCI bus");
    checked(cudaSetDevice(0));
    exercise(Device(Device::Type::kHygon, 0));
    std::cout << "PASS Hygon BF16 D72 2 x 268435456 scores on " << pci << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
