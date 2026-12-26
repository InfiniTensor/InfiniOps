#include <infini/ops/contracts/gemm.h>
#include "../metax_device_fixture.h"

#include <algorithm>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using G = contracts::Gemm;
constexpr auto fp = DataType::kFloat32;
const Policy candidate{"metax_mcblas.metax.linear_algebra.gemm.pack_tn"};

void exercise(Context ctx, mcStream_t other, std::size_t h, std::size_t m,
              std::size_t n, std::size_t k) {
  const auto &r = sdk::global_registry();
  const auto dev = ctx.device;
  const auto na = h * m * k, nb = h * n * k, ny = h * m * n;
  std::vector<float> a(na), b(nb), ia(na + 1), ib(nb + 1), expected(ny);
  for (std::size_t i = 0; i < na; ++i) {
    a[i] = float(int(i % 7) - 3);
    ia[(i / k % m * h + i / k / m) * k + i % k] = a[i];
  }
  for (std::size_t i = 0; i < nb; ++i) {
    b[i] = float(int(i % 11) - 5);
    ib[(i % n * h + i / n / k) * k + i / n % k] = b[i];
  }
  for (std::size_t i = 0; i < ny; ++i)
    for (std::size_t j = 0; j < k; ++j)
      expected[i] += a[i / n * k + j] * b[(i / n / m * k + j) * n + i % n];
  Buffer x(ia), w(ib), dx(a), dw(b), out(std::vector<float>(ny + 2, -99.f));
  Buffer temp(std::vector<float>(na + nb + 1, -88.f));
  ctx.workspace = temp.storage.get();
  ctx.workspace_size_in_bytes = (na + nb) * sizeof(float);
  const auto pitch = Tensor::Stride(h * k), width = Tensor::Stride(k);
  auto target = [&](int offset) {
    return Tensor(static_cast<float *>(out.storage.get()) + offset, {h, m, n}, fp, dev);
  };
  const Tensor left(x.storage.get(), {h,m,k}, fp, dev, {width,pitch,1});
  const Tensor right(w.storage.get(), {h,k,n}, fp, dev, {width,1,pitch});
  const Tensor trans(w.storage.get(), {h,n,k}, fp, dev, {width,pitch,1});
  const G::Args raw{left, right, target(0)};
  const G::Args dense{Tensor(dx.storage.get(), {h,m,k}, fp, dev),
                      Tensor(dw.storage.get(), {h,k,n}, fp, dev), target(0)};
  G::Attrs attrs;
  attrs.full_fp32 = true;
  const auto baseline = r.prepare<G>(ctx, dense, attrs).provider_id();
  require(baseline != candidate.provider_id, "default was replaced");
  require(r.can_replace<G>(ctx, dense, attrs, candidate, true), "dense race unavailable");
  require(!r.can_replace<G>(ctx, raw, attrs, candidate, true), "missing baseline entered race");
  for (auto use : {sdk::Use::Immediate, sdk::Use::Cached, sdk::Use::Retained})
    require(r.prepare_for<G>(ctx, dense, attrs, use).provider_id() == baseline, "unexpected selection");
  for (std::size_t other_k : {40, 56, 71, 104, 128}) {
    const G::Args excluded{Tensor(dx.storage.get(), {h,m,other_k}, fp, dev),
                           Tensor(dw.storage.get(), {h,other_k,n}, fp, dev), target(0)};
    require(!r.can_prepare<G>(ctx, excluded, attrs, candidate), "unqualified reduction accepted");
  }
  auto bad = attrs;
  bad.full_fp32 = false;
  require(!r.can_prepare<G>(ctx, raw, bad, candidate), "fast mode accepted");
  bad = attrs;
  bad.alpha = .5f;
  require(!r.can_prepare<G>(ctx, raw, bad, candidate), "scaling accepted");
  bad = attrs;
  bad.allow_split_k = false;
  require(!r.can_prepare<G>(ctx, raw, bad, candidate), "unsupported policy accepted");
  require(!r.can_prepare<G>(ctx, {left, dense.b, raw.y}, attrs, candidate), "mixed strides accepted");
  const Tensor padded(x.storage.get(), {h,m,k}, fp, dev, {width,pitch+1,1});
  require(!r.can_prepare<G>(ctx, {padded, right, raw.y}, attrs, candidate), "padded view accepted");
  auto plan = r.prepare<G>(ctx, raw, attrs, candidate);
  require(plan.workspace_size_in_bytes() == ctx.workspace_size_in_bytes && !plan.capture_safe(),
          "workspace or capture claim");
  auto short_ctx = ctx;
  --short_ctx.workspace_size_in_bytes;
  require(!plan.run_if_supported(short_ctx, raw, attrs), "short scratch accepted");
  for (auto *ptr : {x.storage.get(), w.storage.get(), out.storage.get()}) {
    auto aliased = ctx;
    aliased.workspace = ptr;
    require(!plan.run_if_supported(aliased, raw, attrs), "aliased scratch accepted");
  }
  require(!plan.run_if_supported(ctx, {left,right,Tensor(x.storage.get(), {h,m,n}, fp, dev)}, attrs),
          "output alias accepted");
  require(!plan.run_if_supported(ctx, dense, attrs), "metadata change accepted");
  auto verify = [&](int offset) {
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    const auto result = out.read();
    require(std::equal(expected.begin(), expected.end(), result.begin() + offset), "wrong element");
    require(result.back() == -99.f && temp.read().back() == -88.f, "guard changed");
    require(x.matches(ia) && w.matches(ib) && dx.matches(a) && dw.matches(b), "input modified");
  };
  for (int mode : {0,1,2}) {
    auto v = attrs;
    if (mode == 1) v.trans_b = 1;
    const G::Args args = mode == 2 ? dense : G::Args{left, mode ? trans : right, target(0)};
    auto chosen = r.prepare<G>(ctx, args, v, candidate);
    for (int offset : {0,1}) {
      if (offset) ctx.stream = other;
      check(mcMemsetAsync(out.storage.get(), 0xff, ny * sizeof(float), static_cast<mcStream_t>(ctx.stream)));
      chosen.call(ctx, {args.a,args.b,target(offset)});
      verify(offset);
    }
  }
  std::cout << "PASS dense, interleaved and trans_b " << h << 'x' << m << 'x' << n << 'x' << k << '\n';
}
} // namespace

int main() try {
  check(mcSetDevice(0));
  infini::rt::set_runtime_device_type(Device::Type::kMetax);
  Stream first, second;
  Context ctx(Device(Device::Type::kMetax, 0));
  ctx.stream = first.value;
  exercise(ctx, second.value, 3, 256, 512, 72);
  exercise(ctx, second.value, 5, 512, 256, 80);
  exercise(ctx, second.value, 2, 256, 256, 96);
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
