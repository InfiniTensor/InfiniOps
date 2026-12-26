#include "device.h"
#include <infini/ops/contracts/softmax_backward.h>

#include <algorithm>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Op = contracts::SoftmaxBackward;
const Policy vision{"cambricon_bang.cambricon.reduction.softmax_backward.vision"};
constexpr int width = 1025;
const Device device(Device::Type::kCambricon, 0);

void fill(float *g, float *p, int rows, unsigned seed) {
  std::mt19937 rng(seed);
  for (int i = 0; i < rows * width; ++i) {
    g[i] = (int(rng() >> 8) - 8388608) * 0x1p-22f;
    p[i] = (rng() >> 8) * 0x1p-33f;
  }
  // Column 1024 cancels column 0 in the even chain. The odd unit
  // survives, but would be lost if the last column were added separately.
  std::fill_n(g, 2 * width, 0.f);
  std::fill_n(p, 2 * width, 0.f);
  for (int i : {0, 511, 512, 1024}) p[i] = .25f;
  g[0] = 0x1p25f;
  g[511] = 1.f;
  g[1024] = -0x1p25f;
  // The middle unit instead belongs to the same chain and is rounded away.
  for (int i : {0, 512, 513, 1024}) p[width + i] = .25f;
  g[width] = 0x1p25f;
  g[width + 512] = 1.f;
  g[width + 1024] = -0x1p25f;
  // Concentrate 4095/4096 of the probability in the middle or last column.
  // Subtracting before multiplying gives -0x1.ffe000p-13 instead.
  for (int col : {512, 1024}) {
    const int base = (col == 512 ? 10 : 11) * width;
    std::fill_n(g + base, width, 0.f);
    std::fill_n(p + base, width, 0.f);
    p[base] = 0x1p-12f;
    p[base + col] = 1.f - p[base];
    g[base] = 2.f;
    g[base + col] = 0x1.000002p+0f;
  }
  using Limits = std::numeric_limits<float>;
  int row = 2;
  for (float x : {-0.f, 0.f, Limits::denorm_min(), Limits::max(), Limits::lowest(),
                  Limits::infinity(), -Limits::infinity(), Limits::quiet_NaN()}) {
    g[row * width + 1024] = x;
    p[(row + 20) * width + 512] = x;
    ++row;
  }
}

void exercise(int batches, int heads, int dim) {
  const int rows = batches * heads * width, n = rows * width, size = n + 128;
  const Tensor::Shape shape{std::size_t(batches), std::size_t(heads), width, width};
  Buffer g(size * sizeof(float)), p(g.bytes), out(g.bytes), ref(g.bytes);
  Queue first, second;
  Context ctx(device);
  ctx.stream = first.value;
  auto view = [&](Buffer &b, int offset) {
    return Tensor(static_cast<float *>(b.data) + offset, shape, DataType::kFloat32, device);
  };
  auto bind = [&](int offset, Buffer &dst) {
    return Op::Args{view(g, offset), view(p, offset), view(dst, offset)};
  };
  const auto &reg = sdk::global_registry();
  auto plan = reg.prepare<Op>(ctx, bind(64, out), {dim}, vision);
  auto baseline = reg.prepare<Op>(ctx, bind(64, ref), {dim});
  require(baseline.provider_id().find("cambricon.cnnl.softmax_backward:") == 0,
          "default FP32 provider changed");
  require(plan.workspace_size_in_bytes() == 0, "unexpected workspace");
  require(!reg.can_prepare<Op>(ctx, bind(64, out), {-2}, vision), "accepted non-last axis");
  auto transposed = [&](Buffer &b) {
    return Tensor(b.data, shape, DataType::kFloat32, device,
                  {heads * width * width, width * width, 1, width});
  };
  const Op::Args strided{transposed(g), transposed(p), transposed(out)};
  require(!reg.can_prepare<Op>(ctx, strided, {dim}, vision), "accepted strided input");
  for (int offset : {64, 3}) {
    if (offset == 3) ctx.stream = second.value;
    const auto args = bind(offset, out);
    std::vector<float> grad(size, -73.f), prob(size, -74.f), init(size, -75.f);
    fill(grad.data() + offset, prob.data() + offset, rows, 143 + offset);
    g.put(grad);
    p.put(prob);
    out.put(init);
    ref.put(init);
    for (auto *input : {&g, &p}) {
      for (int delta : {0, 1}) {
        Op::Args bad{args.grad_output, args.output, view(*input, offset + delta)};
        require(!reg.can_prepare<Op>(ctx, bad, {dim}, vision), "accepted output overlap");
        bool rejected = false;
        try {
          plan.run(ctx, bad);
        } catch (const std::invalid_argument &) {
          rejected = true;
        }
        require(rejected, "accepted overlapping rebind");
      }
    }
    baseline.run(ctx, bind(offset, ref));
    plan.run(ctx, args);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    auto got = out.get<float>();
    auto expected = ref.get<float>();
    require(got[offset + 512] == -.0625f && got[offset + width + 513] == 0.f,
            "changed cancellation order");
    require(got[offset + 10 * width + 512] == -0x1.ffcp-13f &&
            got[offset + 11 * width + 1024] == -0x1.ffcp-13f, "changed product rounding");
    require(!std::memcmp(got.data(), expected.data(), g.bytes), "FP32 storage mismatch");
    for (int i = 0; i < size; ++i)
      if (i < offset || i >= offset + n) require(got[i] == init[i], "output guard changed");
    require(!std::memcmp(grad.data(), g.get<float>().data(), g.bytes), "grad_output changed");
    require(!std::memcmp(prob.data(), p.get<float>().data(), p.bytes), "output changed");
    // Only the destination must be disjoint. Rebind both reads to one tensor.
    if (offset == 3) {
      auto same = [&](Buffer &dst) {
        return Op::Args{args.output, args.output, view(dst, offset)};
      };
      // CNNL rejects y == diff_y. Supply separate copies of identical bits
      // to the reference while exercising the actual alias on the variant.
      g.put(prob);
      baseline.run(ctx, bind(offset, ref));
      plan.run(ctx, same(out));
      check(cnrtQueueSync(second.value));
      require(!std::memcmp(out.get<float>().data(), ref.get<float>().data(), g.bytes),
              "shared input mismatch");
      require(!std::memcmp(prob.data(), p.get<float>().data(), p.bytes), "shared input changed");
      require(!std::memcmp(prob.data(), g.get<float>().data(), g.bytes), "reference input changed");
    }
    std::cout << "PASS " << batches << "x" << heads << " dim=" << dim << " offset=" << offset
              << " " << baseline.provider_id() << " " << plan.provider_id() << std::endl;
  }
}
} // namespace

int main() try {
  use_isolated_card();
  exercise(1, 16, -1);
  exercise(2, 2, 3);
  exercise(1, 1, -1);
  exercise(1, 15, 3);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
