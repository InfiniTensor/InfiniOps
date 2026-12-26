#include "device.h"
#include "../../common/pointwise.h"
#include <infini/ops/contracts/add.h>
#include <infini/ops/contracts/addmm.h>
#include <infini/ops/contracts/gemm.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Op = contracts::Addmm;
using Gemm = contracts::Gemm;
using Add = contracts::Add;
using Word = std::uint16_t;
constexpr auto bf16 = DataType::kBFloat16;
constexpr Word guard = 0xdead;
const Policy fused{"cambricon.cnnl.addmm.bias"};

void exercise(Device device, std::size_t m, std::size_t k, std::size_t n, bool bench) {
  std::cout << "shape " << m << ' ' << k << ' ' << n << std::endl;
  Queue first, second;
  Context ctx(device);
  ctx.stream = first.value;
  Buffer x(2 * (m * k + 4)), w(2 * (n * k + 4)), b(2 * (n + 4));
  Buffer y(2 * (m * n + 4)), p(y.bytes), z(y.bytes);
  auto ptr = [](Buffer &v, int i) { return static_cast<Word *>(v.data) + i; };
  auto output = [&](Buffer &v, int i) { return Tensor(ptr(v, i), {m, n}, bf16, device); };
  auto args = [&](int i) -> Op::Args {
    return {Tensor(ptr(b, i), {n}, bf16, device),
            Tensor(ptr(x, i), {m, k}, bf16, device),
            Tensor(ptr(w, i), {k, n}, bf16, device, {1, static_cast<long>(k)}),
            output(y, i)};
  };
  const auto &r = sdk::global_registry();
  auto a = args(0);
  require(!r.can_prepare<Op>(ctx, a, {}), "unexpected implicit Addmm");
  Context none(device);
  none.stream = nullptr;
  require(!r.can_prepare<Op>(none, a, {}, fused), "missing queue accepted");
  require(!r.can_prepare<Op>(ctx, a, {1, 0}, fused), "beta=0 accepted");
  require(!r.can_prepare<Op>(ctx, a, {0, 1}, fused), "alpha=0 accepted");
  Tensor row(w.data, {k, n}, bf16, device);
  require(!r.can_prepare<Op>(ctx, {a.bias, a.input, row, a.out}, {}, fused), "NN accepted");
  auto plan = r.prepare<Op>(ctx, a, {}, fused);
  require(plan.provider_id() == fused.provider_id, "unexpected provider");
  auto gemm = r.prepare<Gemm>(ctx, {a.input, a.other, output(p, 0)}, {});
  cambricon::cnnl::PointwiseKernel<Add> add(ctx, {output(p, 0), a.bias, output(z, 0)},
                                           CNNL_OP_TENSOR_ADD, 1.f);
  Buffer scratch(std::max({plan.workspace_size_in_bytes(), gemm.workspace_size_in_bytes(),
                           add.workspace_size_in_bytes()}));
  ctx.workspace = scratch.data;
  ctx.workspace_size_in_bytes = scratch.bytes;
  std::cout << plan.provider_id() << " vs " << gemm.provider_id() << " + CNNL OpTensor"
            << " bytes=" << scratch.bytes << std::endl;
  for (int off : {0, 1}) {
    auto q = off ? second.value : first.value;
    ctx.stream = q;
    auto live = args(off);
    Tensor alias(ptr(y, off) + 1, {n}, bf16, device);
    require(!plan.run_if_supported(ctx, {alias, live.input, live.other, live.out}, {}),
            "aliased bias");
    require(!plan.run_if_supported(ctx, live, {1, 0}), "changed coefficient");
    std::vector<Word> left(x.bytes / 2, guard), right(w.bytes / 2, guard);
    std::vector<Word> bias(b.bytes / 2, guard), blank(y.bytes / 2, guard);
    std::fill_n(left.data() + off, m * k, Word{0});
    std::fill_n(right.data() + off, n * k, Word{0});
    for (std::size_t i = 0; i < m; ++i) {
      left[off + i * k] = 0x3f80;
      left[off + i * k + k - 1] = 0x3b80;
    }
    for (std::size_t j = 0; j < n; ++j) {
      right[off + j * k] = right[off + j * k + k - 1] = 0x3f80;
      bias[off + j] = (j + off) % 2 ? 0xbf80 : 0x3f80;
    }
    x.put(left);
    w.put(right);
    b.put(bias);
    y.put(blank);
    z.put(blank);
    p.put(blank);
    Gemm::Args g{live.input, live.other, output(p, off)};
    Add::Args plus{g.y, live.bias, output(z, off)};
    auto run = [&](bool fusion) {
      auto start = std::chrono::steady_clock::now();
      if (fusion) plan.run(ctx, live);
      else {
        gemm.run(ctx, g);
        add.execute(ctx, plus, {});
      }
      check(cnrtQueueSync(q));
      return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    };
    run(false);
    run(true);
    auto got = y.get<Word>(), ref = z.get<Word>(), product = p.get<Word>();
    std::size_t mismatch = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      if (i < std::size_t(off) || i >= off + m * n) {
        require(got[i] == guard && ref[i] == guard && product[i] == guard, "guard");
        continue;
      }
      bool negative = i % 2;
      require(product[i] == 0x3f80 && ref[i] == (negative ? 0 : 0x4000), "split rounding");
      // 1 + 2^-8 rounds to 1 if first stored to BF16. Adding -1
      // before that store instead leaves the exactly representable 2^-8.
      require(got[i] == (negative ? 0x3b80 : 0x4000), "fused rounding");
      mismatch += ref[i] != got[i];
    }
    std::cout << "offset " << off << " first " << got[off] << " second " << got[off + 1]
              << " diff " << mismatch << " / " << m * n << std::endl;
    require(x.get<Word>() == left && w.get<Word>() == right && b.get<Word>() == bias, "input");
    if (bench) {
      for (int i = -8; i < 60; ++i) {
        auto u = run(i % 2 != 0), v = run(i % 2 == 0);
        if (i % 2) std::swap(u, v);
        if (i >= 0) std::cout << "pair " << i << ' ' << u << ' ' << v << '\n';
      }
    }
  }
}
} // namespace

int main(int argc, char **) try {
  use_isolated_card();
  cnrtDeviceProp_t prop{};
  check(cnrtGetDeviceProperties(&prop, 0));
  char uuid[33]{};
  for (unsigned i = 0; i < 16; ++i)
    std::snprintf(uuid + 2 * i, 3, "%02x", unsigned(static_cast<unsigned char>(prop.uuid.uuid[i])));
  const auto *expected = std::getenv("INFINIOPS_TEST_CAMBRICON_UUID");
  require(expected && !std::strcmp(uuid, expected), "wrong MLU UUID");
  std::cout << "logical0=" << prop.name << " uuid=" << uuid << std::endl;
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  const Device device(Device::Type::kCambricon, 0);
  for (auto m : {1025, 1024, 1026}) {
    exercise(device, m, 1024, 4096, argc > 1);
    exercise(device, m, 4096, 1024, argc > 1);
  }
  exercise(device, 4096, 1152, 4304, argc > 1);
  exercise(device, 4096, 4304, 1152, argc > 1);
  exercise(device, 256, 1152, 4304, argc > 1);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
