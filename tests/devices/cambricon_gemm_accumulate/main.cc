#include "device.h"
#include <infini/ops/contracts/gemm_accumulate.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using G = contracts::GemmAccumulate;
using Host = std::vector<float>;

template <class F> void reject(F submit) {
  try {
    submit();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("invalid GEMM rebind succeeded");
}

void verify(Context ctx, Queue &other, bool batched, float alpha, float beta) {
  // dY^T X with padded rows. In the batched case, share dY and store X transposed.
  constexpr int m = 7, k = 17, n = 33;
  constexpr int lda = m + 2, ldy = n + 3;
  const int batches = batched ? 2 : 1;
  const int ldb = (batched ? k : n) + 1;
  const int span = (batched ? n : k) * ldb;
  // Reserve enough space for the invalid partial overlap probes as well.
  Host a(batches * m * ldy + 4), b(batches * span + 4), y(batches * m * ldy + 4);
  Buffer left(a.size() * sizeof(float)), right(b.size() * sizeof(float)), out(y.size() * sizeof(float));
  auto bind = [&](int off) -> G::Args {
    constexpr auto f = DataType::kFloat32;
    auto *pa = static_cast<float *>(left.data) + off;
    auto *pb = static_cast<float *>(right.data) + off;
    auto *py = static_cast<float *>(out.data) + off;
    if (batched)
      return {Tensor(pa, {1, k, m}, f, ctx.device, {0, lda, 1}),
              Tensor(pb, {2, n, k}, f, ctx.device, {span, ldb, 1}),
              Tensor(py, {2, m, n}, f, ctx.device, {m * ldy, ldy, 1})};
    return {Tensor(pa, {k, m}, f, ctx.device, {lda, 1}),
            Tensor(pb, {k, n}, f, ctx.device, {ldb, 1}),
            Tensor(py, {m, n}, f, ctx.device, {ldy, 1})};
  };
  G::Attrs attrs{alpha, beta, true, batched};
  // This leaf is a domain extension. Exercise it without changing the SDK default.
  const Policy policy{"cambricon_bang.cambricon.linear_algebra.gemm_accumulate.strided"};
  const auto &registry = sdk::global_registry();
  auto plan = registry.prepare<G>(ctx, bind(0), attrs, policy);
  require(plan.provider_id() == policy.provider_id, "wrong accumulation provider");
  require(!registry.can_prepare<G>(ctx, bind(0), {NAN, beta, true, batched}, policy),
          "accepted NaN alpha");
  require(!registry.can_prepare<G>(ctx, bind(0), {alpha, INFINITY, true, batched}, policy),
          "accepted infinite beta");
  require(!plan.workspace_size_in_bytes(), "unexpected accumulation workspace");
  for (int off : {0, 1}) {
    if (off) ctx.stream = other.value;
    std::fill(a.begin(), a.end(), -31);
    std::fill(b.begin(), b.end(), -37);
    std::fill(y.begin(), y.end(), -41);
    auto args = bind(off);
    auto ai = [&](int i, int t) { return off + t * lda + i; };
    auto bi = [&](int z, int t, int j) {
      return off + z * span + (batched ? j * ldb + t : t * ldb + j);
    };
    // Exact binary products. Low bits in both the sum and previous y must survive.
    for (int i = 0; i < m; ++i)
      for (int t = 0; t < k; ++t)
        a[ai(i, t)] = !alpha ? NAN : t ? 0x1p-16f : 1.f + (i + off) * 0x1p-15f;
    for (int z = 0; z < batches; ++z)
      for (int j = 0; j < n; ++j)
        for (int t = 0; t < k; ++t)
          b[bi(z, t, j)] = !alpha || j == 0 ? INFINITY : j == 1 ? NAN : 1 + (z + j + t) % 3;
    if (alpha) {
      // In lane (0, 2), ordered FP32 loses the unit before cancellation.
      // Accumulating the prior y first or moving the unit past the pair changes bits.
      a[ai(0, 0)] = 1.f;
      for (int z = 0; z < batches; ++z) {
        b[bi(z, 0, 2)] = 0x1p25f;
        b[bi(z, 1, 2)] = 0x1p16f;
        b[bi(z, 2, 2)] = -0x1p41f;
      }
    }
    Host expected = y;
    for (int z = 0; z < batches; ++z)
      for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) {
          int q = off + (z * m + i) * ldy + j;
          y[q] = !beta ? NAN : -1.f + (q % 11) * 0x1p-17f;
          float sum = 0;
          if (alpha)
            for (int t = 0; t < k; ++t)
              sum += a[ai(i, t)] * b[bi(z, t, j)];
          expected[q] = (alpha ? alpha * sum : 0.f) + (beta ? beta * y[q] : 0.f);
        }
    left.put(a);
    right.put(b);
    out.put(y);
    for (auto *tensor : {&args.a, &args.b, &args.y}) {
      void *saved = tensor->data();
      tensor->data() = nullptr;
      reject([&] { plan.call(ctx, args); });
      tensor->data() = static_cast<char *>(saved) + 1;
      reject([&] { plan.call(ctx, args); });
      tensor->data() = saved;
    }
    for (auto *input : {&args.a, &args.b})
      for (int delta : {0, 1}) {
        auto bad = args;
        bad.y.data() = static_cast<float *>(input->data()) + delta;
        reject([&] { plan.call(ctx, bad); });
      }
    auto changed = attrs;
    changed.beta += 1.f;
    reject([&] { plan.run(ctx, args, changed); });
    plan.call(ctx, args);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    require(!std::memcmp(left.get<float>().data(), a.data(), left.bytes), "modified dY");
    require(!std::memcmp(right.get<float>().data(), b.data(), right.bytes), "modified X");
    const auto actual = out.get<float>();
    for (std::size_t q = 0; q < expected.size(); ++q) {
      if (std::isnan(expected[q]) && std::isnan(actual[q])) continue;
      if (std::memcmp(&actual[q], &expected[q], sizeof(float)))
        throw std::runtime_error("incorrect FP32 result or guard at " + std::to_string(q));
    }
  }
  std::cout << "PASS " << plan.provider_id() << " batched=" << batched
            << " alpha=" << alpha << " beta=" << beta << " workspace=0\n";
}
} // namespace

int main() try {
  require(std::getenv("INFINIOPS_TEST_CAMBRICON_PCI"), "set the approved physical PCI address");
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Queue first, second;
  Context ctx(Device(Device::Type::kCambricon, 0));
  ctx.stream = first.value;
  for (bool batched : {false, true}) {
    verify(ctx, second, batched, 1.f, 1.f);
    verify(ctx, second, batched, -0.5f, 0.25f);
    verify(ctx, second, batched, 1.f, -0.f);
    verify(ctx, second, batched, 0.f, -2.f);
    verify(ctx, second, batched, -0.f, 0.f);
  }
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
