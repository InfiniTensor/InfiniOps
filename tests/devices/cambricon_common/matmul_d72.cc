// Standalone for cambricon/bang/ops (Matmul strided) and cambricon/cnnl/gemm
// with FullFp32. Exercise the same logical product through both contracts.
#include "device.h"
#include <infini/ops/contracts/gemm.h>
#include <infini/ops/contracts/matmul.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Matmul = contracts::Matmul;
using Gemm = contracts::Gemm;
constexpr auto fp32 = DataType::kFloat32;
constexpr std::size_t heads = 16, width = 72, pitch = heads * width, guard = 64;
constexpr float sentinel = -6457.5f;
const Policy bang{"cambricon_bang.cambricon.linear_algebra.matmul.strided"};

// P^T dY has a transposed left operand and token-major interleaved heads
// on the right. Hold both plans while the process switch changes. The
// workspace lease belongs to a prepared plan, not to that switch.
void check_product(Device device, std::size_t n, bool column_major) {
  const auto count = n * pitch;
  const auto square = n * n;
  Buffer a((heads * square + 2 * guard) * sizeof(float));
  Buffer b((count + 2 * guard) * sizeof(float)), y(b.bytes);
  // A caller that accepts [head, channel, token] physical storage can
  // retain [head, token, channel] logical shape without a separate copy.
  auto output = [&](void *data, bool columns) {
    if (columns)
      return Tensor(data, {heads, n, width}, fp32, device,
                    {Tensor::Stride(n * width), 1, Tensor::Stride(n)});
    return Tensor(data, {heads, n, width}, fp32, device);
  };
  auto bind = [&](std::size_t offset) -> Matmul::Args {
    return {Tensor(static_cast<float *>(a.data) + offset, {heads, n, n}, fp32, device,
                   {Tensor::Stride(square), 1, Tensor::Stride(n)}),
            Tensor(static_cast<float *>(b.data) + offset, {heads, n, width}, fp32, device,
                   {width, pitch, 1}),
            output(static_cast<float *>(y.data) + offset, column_major)};
  };
  Queue first, second;
  Context ctx(device);
  ctx.stream = first.value;
  const auto &registry = sdk::global_registry();
  const auto initial = bind(guard);
  Matmul::Attrs ma{};
  ma.full_fp32 = true;
  // 16 * 60^2 * 72 fits the bounded BANG provider. 61 crosses 2^22.
  const bool small = n == 60;
  require(bool(registry.can_prepare<Matmul>(ctx, initial, ma, bang)) == small,
          "unexpected Matmul strided domain");
  std::optional<sdk::Plan<Matmul>> direct;
  if (small)
    direct.emplace(registry.prepare<Matmul>(ctx, initial, ma, bang));
  Gemm::Attrs ga{};
  ga.full_fp32 = true;
  auto prepare = [&](const char *setting) {
    require(setenv("INFINIOPS_CAMBRICON_VISION_PV", setting, 1) == 0, "set PV switch");
    auto plan = registry.prepare<Gemm>(ctx, {initial.input, initial.other, initial.out}, ga);
    require(plan.provider_id() == std::string("pilot.cambricon.gemm.0:") + Gemm::hash,
            "expected CNNL Gemm");
    return plan;
  };
  auto plain = prepare("0");
  auto staged = prepare("1");
  const auto bytes = staged.workspace_size_in_bytes();
  if (n == 4096 && !column_major)
    require(bytes >= count * sizeof(float), "missing product buffer");
  else
    require(bytes == plain.workspace_size_in_bytes(), "unexpected staging on control");
  const auto capacity = std::max(plain.workspace_size_in_bytes(), bytes);
  auto scratch = std::make_shared<Buffer>(capacity + 512);
  auto *workspace = static_cast<unsigned char *>(scratch->data) + 256;
  std::vector<unsigned char> canary(scratch->bytes, 0xa5);
  for (std::size_t pass = 0; pass < 2; ++pass) {
    ctx.stream = pass ? second.value : first.value;
    const auto offset = guard + pass;
    auto x = bind(offset);
    std::vector<float> av(a.bytes / sizeof(float), sentinel);
    std::vector<float> bv(b.bytes / sizeof(float), sentinel);
    std::vector<float> expected(y.bytes / sizeof(float), sentinel);
    std::fill_n(av.begin() + offset, heads * square, 0.f);
    for (std::size_t i = 0; i < count; ++i)
      bv[offset + i] = float(i + 1 + pass);
    for (std::size_t h = 0; h < heads; ++h) {
      for (std::size_t row = 0; row < n; ++row) {
        const auto lane = row == n - 1 ? n - 1 : (13 * row + 17 * h + pass) % n;
        float weight = 1.f;
        if (pass && row == 0) weight = std::numeric_limits<float>::infinity();
        if (pass && row == 1) weight = -std::numeric_limits<float>::infinity();
        if (pass && row == 2) weight = std::numeric_limits<float>::quiet_NaN();
        av[offset + h * square + lane * n + row] = weight;
        for (std::size_t col = 0; col < width; ++col) {
          const auto index = column_major ? col * n + row : row * width + col;
          expected[offset + h * n * width + index] =
              weight * bv[offset + lane * pitch + h * width + col];
        }
      }
    }
    a.put(av);
    b.put(bv);
    auto run = [&](auto &plan, auto args, auto attrs) {
      const auto need = plan.workspace_size_in_bytes();
      std::size_t requests = 0;
      auto call = ctx;
      call.acquire_workspace = [&](std::size_t asked) {
        require(asked == need && asked <= capacity, "wrong lease size");
        ++requests;
        return WorkspaceLease{std::shared_ptr<void>(scratch, workspace), asked};
      };
      auto raw = ctx;
      if (need) {
        raw.workspace = workspace;
        raw.workspace_size_in_bytes = need - 1;
        require(!plan.run_if_supported(raw, args, attrs), "short workspace");
        raw.workspace_size_in_bytes = need;
      }
      auto changed = attrs;
      changed.full_fp32 = false;
      require(!plan.run_if_supported(raw, args, changed), "changed precision");
      using Args = decltype(args);
      for (auto *ptr : {x.input.data(), x.other.data()}) {
        for (int shift : {0, 1}) {
          auto alias = output(static_cast<float *>(ptr) + shift, column_major);
          require(!plan.run_if_supported(raw, Args{x.input, x.other, alias}, attrs),
                  "accepted aliased output");
        }
      }
      auto other_layout = output(x.out.data(), !column_major);
      require(!plan.run_if_supported(raw, Args{x.input, x.other, other_layout}, attrs),
              "changed output strides");
      Tensor packed(x.other.data(), x.other.shape(), fp32, device);
      require(!plan.run_if_supported(raw, Args{x.input, packed, x.out}, attrs), "changed strides");
      if (n == 4096 && need >= count * sizeof(float)) {
        for (void *ptr : {x.input.data(), x.other.data(), x.out.data(),
                          static_cast<void *>(workspace + 1)}) {
          raw.workspace = ptr;
          bool rejected = false;
          try {
            plan.run(raw, args);
          } catch (const std::invalid_argument &) {
            rejected = true;
          }
          require(rejected, "workspace overlap or misalignment");
        }
      }
      scratch->put(canary);
      std::vector<float> poisoned(expected.size(), sentinel);
      y.put(poisoned);
      plan.call(call, args);
      check(cnrtQueueSync(static_cast<cnrtQueue_t>(call.stream)));
      require(requests == (need ? 1u : 0u), "unexpected workspace acquisition");
      const auto got = y.get<float>();
      for (std::size_t i = 0; i < got.size(); ++i)
        require(std::isnan(expected[i]) ? std::isnan(got[i]) : got[i] == expected[i],
                "incorrect product or output guard");
      require(std::memcmp(a.get<float>().data(), av.data(), a.bytes) == 0 &&
              std::memcmp(b.get<float>().data(), bv.data(), b.bytes) == 0, "input modified");
      const auto saved = scratch->get<unsigned char>();
      require(std::equal(saved.begin(), saved.begin() + 256, canary.begin()) &&
              std::equal(saved.begin() + 256 + need, saved.end(), canary.begin() + 256 + need),
              "workspace guard");
      std::cout << plan.provider_id() << " n=" << n << " offset=" << offset
                << " columns=" << column_major << " elements=" << count << " workspace=" << need
                << " leases=" << requests << std::endl;
    };
    if (direct) run(*direct, x, ma);
    Gemm::Args g{x.input, x.other, x.out};
    run(plain, g, ga);
    require(setenv("INFINIOPS_CAMBRICON_VISION_PV", "0", 1) == 0, "reset PV switch");
    run(staged, g, ga);
  }
}
} // namespace

int main() try {
  use_isolated_card();
  const Device device(Device::Type::kCambricon, 0);
  for (std::size_t n : {60, 61, 4096})
    for (bool columns : {false, true})
      check_product(device, n, columns);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
