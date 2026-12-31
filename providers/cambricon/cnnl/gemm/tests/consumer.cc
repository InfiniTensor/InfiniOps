#include "device.h"
#include "vendor.h"
#include <infini/ops/contracts/add.h>
#include <infini/ops/contracts/addmm.h>
#include <infini/ops/contracts/gemm.h>
#include "../../common/pointwise.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>

#ifdef TRACE_BIAS
void expect_bias(cnrtQueue_t, const void *, const void *, const void *, const void *);
void verify_bias(unsigned);
#endif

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

#ifdef TRACE_BIAS
unsigned executions = 0;
#endif

Word pack(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return static_cast<Word>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

float unpack(Word value) {
  std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
  float x;
  std::memcpy(&x, &bits, sizeof(x));
  return x;
}

void check_misses(Device device) {
  Queue queue;
  Context ctx(device);
  ctx.stream = queue.value;
  const auto &r = sdk::global_registry();
  Buffer x(4096), w(4096), b(4096), y(4096);
  for (auto type : {DataType::kFloat32, DataType::kFloat16, bf16}) {
    Tensor input(x.data, {8, 32}, type, device), out(y.data, {8, 32}, type, device);
    Tensor nn(w.data, {32, 32}, type, device), nt(w.data, {32, 32}, type, device, {1, 32});
    Tensor scalar(b.data, {1}, type, device), bias(b.data, {32}, type, device);
    require(!r.can_prepare<Op>(ctx, {bias, input, nn, out}, {}), "small NN");
    require(!r.can_prepare<Op>(ctx, {scalar, input, nt, out}, {}), "small scalar");
    require(!r.can_prepare<Op>(ctx, {bias, input, nt, out}, {2, 1}), "small nonunit");
    if (type != bf16)
      require(!r.can_prepare<Op>(ctx, {bias, input, nt, out}, {}), "small non-BF16");
  }
}

void exercise(Device device, std::size_t m, std::size_t k, std::size_t n, bool bench, bool row_bias = false) {
  std::cout << "shape " << m << ' ' << k << ' ' << n << std::endl;
  Queue first, second;
  Context ctx(device);
  ctx.stream = first.value;
  Buffer x(2 * (m * k + 4)), w(2 * (n * k + 4)), b(2 * (n + 4));
  Buffer y(2 * (m * n + 4)), p(y.bytes), z(y.bytes);
  auto ptr = [](Buffer &v, int i) { return static_cast<Word *>(v.data) + i; };
  auto output = [&](Buffer &v, int i) { return Tensor(ptr(v, i), {m, n}, bf16, device); };
  auto args = [&](int i) -> Op::Args {
    return {row_bias ? Tensor(ptr(b, i), {1, n}, bf16, device)
                     : Tensor(ptr(b, i), {n}, bf16, device),
            Tensor(ptr(x, i), {m, k}, bf16, device),
            Tensor(ptr(w, i), {k, n}, bf16, device, {1, static_cast<long>(k)}),
            output(y, i)};
  };
  const auto &r = sdk::global_registry();
  auto a = args(0);
  require(bool(r.can_prepare<Op>(ctx, a, {})), "missing implicit Addmm");
  require(r.prepare<Op>(ctx, a, {}).provider_id() == fused.provider_id, "wrong Addmm domain");
  Context none(device);
  none.stream = nullptr;
  require(!r.can_prepare<Op>(none, a, {}, fused), "missing queue accepted");
  require(!r.can_prepare<Op>(ctx, a, {1, 0}, fused), "beta=0 accepted");
  require(!r.can_prepare<Op>(ctx, a, {0, 1}, fused), "alpha=0 accepted");
  Tensor row(w.data, {k, n}, bf16, device);
  require(!r.can_prepare<Op>(ctx, {a.bias, a.input, row, a.out}, {}, fused), "NN accepted");
  Tensor scalar(b.data, {1}, bf16, device);
  require(!r.can_prepare<Op>(ctx, {scalar, a.input, a.other, a.out}, {}, fused), "scalar bias");
  Tensor pitched(x.data, {m, k}, bf16, device, {static_cast<long>(k + 1), 1});
  require(!r.can_prepare<Op>(ctx, {a.bias, pitched, a.other, a.out}, {}, fused), "pitch");
  auto miss = [&](std::size_t rows, std::size_t cols) {
    const Op::Args smaller{Tensor(b.data, {cols}, bf16, device),
                           Tensor(x.data, {rows, k}, bf16, device),
                           Tensor(w.data, {k, cols}, bf16, device, {1, static_cast<long>(k)}),
                           Tensor(y.data, {rows, cols}, bf16, device)};
    return !r.can_prepare<Op>(ctx, smaller, {}, fused);
  };
  require(miss(0, n) && miss(m, n - 1), "unqualified projection");
  require(!r.can_prepare<Op>(ctx, a, {1, 1, true}, fused), "incompatible arithmetic");
  auto plan = r.prepare<Op>(ctx, a, {}, fused);
  require(plan.provider_id() == fused.provider_id, "unexpected provider");
  require(!plan.capture_safe() && !plan.run_if_supported(none, a, {}), "queue or capture");
  require(!plan.run_if_supported(ctx, {a.bias, pitched, a.other, a.out}, {}), "rebound pitch");
  auto odd = Tensor(static_cast<char *>(b.data) + 1, a.bias.shape(), bf16, device);
  require(!r.can_prepare<Op>(ctx, {odd, a.input, a.other, a.out}, {}), "odd bias address");
  require(!plan.run_if_supported(ctx, {odd, a.input, a.other, a.out}, {}), "odd bias rebind");
  require(!std::getenv("CAMBRICON_TF32_OVERRIDE"), "start with TF32 override unset");
  require(!setenv("CAMBRICON_TF32_OVERRIDE", "1", 1), "set TF32");
  require(!r.can_prepare<Op>(ctx, a, {}) && !plan.run_if_supported(ctx, a, {}), "forced TF32");
  require(!unsetenv("CAMBRICON_TF32_OVERRIDE"), "reset TF32");
  require(plan.workspace_size_in_bytes() <= 2 * m * n, "oversized scratch");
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
    for (const auto *v : {&live.input, &live.other, &live.bias}) {
      Tensor shared(const_cast<void *>(v->data()), {m, n}, bf16, device);
      require(!plan.run_if_supported(ctx, {live.bias, live.input, live.other, shared}, {}),
              "output overlaps an operand");
    }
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
    auto run = [&](bool fusion, const Op::Args &bound) {
      auto start = std::chrono::steady_clock::now();
      if (fusion) {
#ifdef TRACE_BIAS
        expect_bias(q, bound.input.data(), bound.other.data(), bound.bias.data(), bound.out.data());
        ++executions;
#endif
        plan.run(ctx, bound);
      } else {
        gemm.run(ctx, g);
        add.execute(ctx, plus, {});
      }
      check(cnrtQueueSync(q));
      return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    };
    run(false, live);
    run(true, live);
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
    // Integer dot products scaled by 2^-8 are exact in FP32. Reuse
    // seven distinct weight rows for an independent full-output oracle.
    auto sample = [](std::size_t i) {
      return static_cast<int>(((i * 48271 + i / 17) % 65521) % 7) - 3;
    };
    for (std::size_t i = 0; i < m * k; ++i)
      left[off + i] = pack(sample(i + off) / 16.f);
    for (std::size_t j = 0; j < n; ++j) {
      for (std::size_t t = 0; t < k; ++t)
        right[off + j * k + t] = pack(sample((j % 7) * k + t + 11 + off) / 16.f);
      bias[off + j] = pack(sample(j + off + 13) / 256.f);
    }
    x.put(left);
    w.put(right);
    b.put(bias);
    y.put(blank);
    z.put(blank);
    p.put(blank);
    run(false, live);
    run(true, live);
    auto exact = blank, intermediate = blank, staged = blank;
    for (std::size_t i = 0; i < m; ++i) {
      int sums[7]{};
      for (std::size_t j = 0; j < 7; ++j)
        for (std::size_t t = 0; t < k; ++t)
          sums[j] += sample(i * k + t + off) * sample(j * k + t + 11 + off);
      for (std::size_t j = 0; j < n; ++j) {
        const auto index = off + i * n + j;
        const float value = sums[j % 7] / 256.f;
        intermediate[index] = pack(value);
        staged[index] = pack(unpack(intermediate[index]) + unpack(bias[off + j]));
        exact[index] = pack(value + unpack(bias[off + j]));
      }
    }
    auto verify = [&] {
      require(y.get<Word>() == exact, "bias epilogue or guard");
      require(p.get<Word>() == intermediate && z.get<Word>() == staged, "split or guard");
      require(x.get<Word>() == left && w.get<Word>() == right && b.get<Word>() == bias, "input");
    };
    verify();
    if (bench) {
      Buffer raw(y.bytes);
      raw.put(blank);
      vendor::Direct direct(m, k, n, q, live.bias.data());
      auto vendor_time = [&] {
        auto start = std::chrono::steady_clock::now();
        direct.run(live.input.data(), live.other.data(), ptr(raw, off));
        check(cnrtQueueSync(q));
        return std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - start).count();
      };
      vendor_time();
      require(raw.get<Word>() == exact, "vendor output");
      // All six orders to balance position, with no tracing in timed runs.
      constexpr int orders[][3] = {
          {0, 1, 2}, {2, 1, 0}, {1, 2, 0}, {0, 2, 1}, {2, 0, 1}, {1, 0, 2}};
      for (int i = -8; i < 60; ++i) {
        double us[3]{};
        for (auto arm : orders[(i + 12) % 6])
          us[arm] = arm == 2 ? vendor_time() : run(arm == 1, live);
        if (i >= 0)
          std::cout << "pair " << i << ' ' << us[0] << ' ' << us[1] << ' ' << us[2] << '\n';
      }
      require(raw.get<Word>() == exact, "vendor output or guard");
      verify();
    }
    // Same queue and input matrices, fresh bias address. Distinguish
    // non-finite propagation from the finite midpoint checks above.
    Buffer alternate(b.bytes);
    for (std::size_t j = 0; j < n; ++j)
      bias[off + j] = j % 3 == 0 ? 0x7fc0 : j % 3 == 1 ? 0x7f80 : 0xff80;
    alternate.put(bias);
    const auto changed_bias = row_bias ? Tensor(ptr(alternate, off), {1, n}, bf16, device)
                                       : Tensor(ptr(alternate, off), {n}, bf16, device);
    y.put(blank);
    run(true, {changed_bias, live.input, live.other, live.out});
    const auto special = y.get<Word>();
    for (std::size_t i = 0; i < special.size(); ++i) {
      if (i < std::size_t(off) || i >= off + m * n) {
        require(special[i] == guard, "special guard");
        continue;
      }
      const auto j = (i - off) % n;
      require(j % 3 ? special[i] == bias[off + j] : (special[i] & 0x7fff) > 0x7f80,
              "NaN or infinity propagation");
    }
    require(alternate.get<Word>() == bias && x.get<Word>() == left && w.get<Word>() == right,
            "special input");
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
  check_misses(device);
  for (auto m : {255, 256, 257})
    exercise(device, m, 1152, 3456, argc > 1);
  exercise(device, 577, 1024, 4096, argc > 1);
  exercise(device, 256, 1152, 4304, argc > 1, true);
  for (auto m : {1025, 1024, 1026}) {
    exercise(device, m, 1024, 4096, argc > 1);
    exercise(device, m, 4096, 1024, argc > 1);
  }
  for (auto m : {4096, 4095, 4097}) {
    exercise(device, m, 1152, 4304, argc > 1);
    exercise(device, m, 4304, 1152, argc > 1);
  }
  exercise(device, 2050, 1024, 4096, argc > 1, true);
  exercise(device, 2050, 4096, 1024, argc > 1, true);
  exercise(device, 2048, 1088, 4224, argc > 1);
  exercise(device, 2048, 4224, 1088, argc > 1);
  exercise(device, 1025, 1024, 1024, argc > 1);
#ifdef TRACE_BIAS
  verify_bias(executions);
#endif
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
