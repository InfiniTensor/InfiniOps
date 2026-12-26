// Modern SDK with CNNL Gemm, BANG activation_ops and BANG reduction/Gemm leaves.
// Use an untuned registry to verify default routing independently of explicit IDs.
#include "device.h"
#include <infini/ops/contracts/gelu_backward.h>
#include <infini/ops/contracts/gemm.h>
#include <infini/ops/contracts/softmax_backward.h>

#include <algorithm>
#include <iostream>
#include <iterator>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Word = std::uint16_t;
constexpr auto bf16 = DataType::kBFloat16;
constexpr Word guard = 0xdead;

void gemm(Context ctx) {
  using Op = contracts::Gemm;
  const auto &registry = sdk::global_registry();
  const Policy variant{"cambricon.cnnl.gemm.dense_bf16"};
  const Policy primary{std::string("pilot.cambricon.gemm.0:") + Op::hash};
  // A is a dense transpose view of [[1,4],[2,5],[3,6]].
  std::vector<Word> a{0x3f80, 0x4080, 0x4000, 0x40a0, 0x4040, 0x40c0};
  std::vector<Word> b{0x3f80, 0, 0, 0x3f80, 0x4000, 0x4040};
  std::vector<Word> expected{0x4060, 0x40b0, 0x4100, 0x4138, guard};
  Buffer x(a.size() * 2), w(b.size() * 2), y(expected.size() * 2);
  x.put(a);
  w.put(b);
  Op::Args args{Tensor(x.data, {2, 3}, bf16, ctx.device, {1, 2}),
                Tensor(w.data, {3, 2}, bf16, ctx.device), Tensor(y.data, {2, 2}, bf16, ctx.device)};
  Op::Attrs attrs{};
  attrs.alpha = 0.5f;
  require(!registry.can_prepare<Op>(ctx, args, attrs, variant), "missing permission accepted");
  attrs.allow_reduced_precision_reduction = true;
  require(!registry.can_prepare<Op>(ctx, args, attrs, primary), "primary domain expanded");
  attrs.allow_split_k = false;
  require(!registry.can_prepare<Op>(ctx, args, attrs, variant), "split K restriction ignored");
  attrs.allow_split_k = true;
  for (const auto &policy : {Policy{}, variant}) {
    std::vector<Word> init(expected.size(), guard);
    y.put(init);
    auto plan = registry.prepare<Op>(ctx, args, attrs, policy);
    require(plan.provider_id() == (policy.provider_id.empty()
                ? "cambricon_bang.cambricon.linear_algebra.gemm.reduced" : variant.provider_id),
            "unexpected GEMM provider");
    Buffer scratch(plan.workspace_size_in_bytes());
    Context run(ctx);
    run.workspace = scratch.data;
    run.workspace_size_in_bytes = scratch.bytes;
    plan.run(run, args);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(run.stream)));
    require(y.get<Word>() == expected, "scaled GEMM or padding changed");
  }
  require(x.get<Word>() == a && w.get<Word>() == b, "GEMM input changed");
}

void backward_rows(Context ctx, std::size_t rows, std::size_t width) {
  using Op = contracts::SoftmaxBackward;
  const auto &registry = sdk::global_registry();
  const Policy variant{"cambricon_bang.cambricon.reduction.softmax_backward.rows"};
  std::vector<Word> grad(rows * width, 0), prob(grad), expected(rows * width + 2, 0);
  expected.front() = expected.back() = guard;
  for (std::size_t i = 0; i < rows; ++i) {
    const auto first = i * width, last = first + width - 1;
    grad[first] = (i % 2) ? 0x4040 : 0x3f80;
    grad[last] = (i % 2) ? 0x3f80 : 0x4040;
    prob[first] = prob[last] = 0x3f00;
    expected[first + 1] = (i % 2) ? 0x3f00 : 0xbf00;
    expected[last + 1] = (i % 2) ? 0xbf00 : 0x3f00;
  }
  Buffer g(grad.size() * 2), p(g.bytes), dst(expected.size() * 2);
  g.put(grad);
  p.put(prob);
  const Tensor::Shape shape{rows, width};
  Op::Args args{Tensor(g.data, shape, bf16, ctx.device), Tensor(p.data, shape, bf16, ctx.device),
                Tensor(static_cast<Word *>(dst.data) + 1, shape, bf16, ctx.device)};
  require(!registry.can_prepare<Op>(ctx, args, {0}, variant), "non-last axis accepted");
  if (width > 8192) {
    require(!registry.can_prepare<Op>(ctx, args, {-1}, variant), "oversized row accepted");
    return;
  }
  require(registry.prepare<Op>(ctx, args, {-1}).provider_id() != variant.provider_id,
          "parallel reduction took over default");
  auto plan = registry.prepare<Op>(ctx, args, {-1}, variant);
  require(plan.provider_id() == variant.provider_id, "parallel variant unavailable");
  std::vector<Word> init(expected.size(), guard);
  dst.put(init);
  plan.run(ctx, args);
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  auto got = dst.get<Word>();
  // The sign of a zero gradient is immaterial for this parallel variant.
  for (std::size_t i = 1; i + 1 < got.size(); ++i)
    if (got[i] == 0x8000) got[i] = 0;
  require(got == expected && g.get<Word>() == grad && p.get<Word>() == prob,
          "parallel gradient, padding or input changed");
}

void erf_gradient(Context ctx, std::size_t n) {
  using Op = contracts::GeluBackward;
  // The approximate exp instruction produced 0x3d3a for these BF16 inputs.
  std::vector<Word> x(n, 0xc011), grad(n, 0xbf49), init(n + 2, guard);
  Buffer input(n * 2), dy(n * 2), dx(init.size() * 2);
  input.put(x);
  dy.put(grad);
  dx.put(init);
  Op::Args args{Tensor(dy.data, {n}, bf16, ctx.device), Tensor(input.data, {n}, bf16, ctx.device),
                Tensor(static_cast<Word *>(dx.data) + 1, {n}, bf16, ctx.device)};
  auto plan = sdk::global_registry().prepare<Op>(ctx, args, {}, Policy{"cambricon.bang.gelu_backward"});
  plan.run(ctx, args);
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  std::fill(init.begin() + 1, init.end() - 1, Word{0x3d39});
  require(dx.get<Word>() == init && input.get<Word>() == x && dy.get<Word>() == grad,
          "erf gradient, padding or input changed");
}

// Exercise every BF16 input with both ordinary and subnormal gradients.
// Small slices use the same provider's scalar FP32 implementation.
void tanh_gradient(Context ctx) {
  using Op = contracts::GeluBackward;
  constexpr std::size_t domain = 1u << 16;
  constexpr Word gradients[] = {0x3f80, 1, 0x807f, 0x0080, 0x80ff};
  constexpr std::size_t n = domain * std::size(gradients);
  std::vector<Word> x(n), grad(n), init(n + 2, guard);
  for (std::size_t i = 0; i < n; ++i) {
    x[i] = static_cast<Word>(i);
    grad[i] = gradients[i / domain];
  }
  Buffer input(n * 2), dy(n * 2), dx(init.size() * 2), ref(dx.bytes);
  input.put(x);
  dy.put(grad);
  dx.put(init);
  ref.put(init);
  const Policy policy{"cambricon.bang.gelu_backward"};
  auto run = [&](Buffer &out, std::size_t start, std::size_t count) {
    auto view = [&](Buffer &buffer, std::size_t offset) {
      return Tensor(static_cast<Word *>(buffer.data) + start + offset, {count}, bf16, ctx.device);
    };
    Op::Args args{view(dy, 0), view(input, 0), view(out, 1)};
    sdk::global_registry().prepare<Op>(ctx, args, {true}, policy).run(ctx, args);
  };
  run(dx, 0, n);
  for (std::size_t i = 0; i < n; i += 2048) run(ref, i, 2048);
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  auto got = dx.get<Word>();
  require(got == ref.get<Word>() && got.front() == guard && got.back() == guard &&
              input.get<Word>() == x && dy.get<Word>() == grad,
          "tanh gradient, padding or input changed");
}
} // namespace

int main() try {
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Queue q;
  Context ctx(Device(Device::Type::kCambricon, 0));
  ctx.stream = q.value;
  gemm(ctx);
  backward_rows(ctx, 2064, 1025);
  backward_rows(ctx, 132, 4096);
  backward_rows(ctx, 33, 8192);
  backward_rows(ctx, 1, 8193);
  for (auto n : {4095, 4096, 13121, 419841, 839681}) erf_gradient(ctx, n);
  tanh_gradient(ctx);
  std::cout << "PASS opt-in GEMM, parallel SoftmaxBackward and GELU gradients\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
