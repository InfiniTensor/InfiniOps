#include "../ascend_common/device_fixture.h"
#include <infini/ops/contracts/flash_attn_varlen_backward.h>
#include <infini/ops/contracts/flash_attn_varlen_func.h>

#include <acl/acl.h>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using F = contracts::FlashAttnVarlenFunc;
using G = contracts::FlashAttnVarlenBackward;
using Word = uint16_t;
constexpr auto bf = DataType::kBFloat16;
constexpr std::size_t heads = 16, width = 72;

Word round_even(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return Word((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

template<class Fn> void reject(Fn f) {
  try {
    f();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("invalid call accepted");
}

void exercise(Device dev, std::size_t n) {
  Stream first, other;
  Context ctx(dev), wrong(dev), moved(dev);
  ctx.stream = first.value;
  wrong.stream = nullptr;
  moved.stream = other.value;
  const Tensor::Shape shape{n, heads, width};
  auto count = n * heads * width;
  std::vector<Word> q(count), k(count), v(count), dy(count), empty(count, 0x7fc1);
  double scale = 1. / std::sqrt(double(width));
  // The last channel is constant across keys, so probabilities are
  // uniform. V and the penultimate K channel are balanced signs. Thus
  // Y=0, dQ=scale*mean(sign^2), dK=scale*sign*Q and dV=1.
  for (std::size_t i = 0; i < n * heads; ++i) {
    auto base = i * width;
    auto t = i / heads;
    float sign = t >= (n & ~std::size_t{1}) ? 0.f : t % 2 ? -1.f : 1.f;
    q[base + 71] = round_even(1);
    k[base + 71] = round_even(float(i % heads));
    k[base + 70] = v[base] = round_even(sign);
    dy[base] = round_even(1);
  }

  Buffer<Word> qb(first.value, q), kb(first.value, k), vb(first.value, v),
      y(first.value, empty), second(first.value, empty), grad(first.value, dy),
      dq(first.value, empty), dk(first.value, empty), dv(first.value, empty);
  Buffer<float> stats(first.value, std::vector<float>(heads * n, NAN));
  Buffer<int32_t> ends(first.value, {0, int32_t(n)});
  auto cu = ends.view(dev, {2}, DataType::kInt32);
  auto lse = stats.view(dev, {heads, n}, DataType::kFloat32);
  F::Args a{qb.view(dev, shape, bf), kb.view(dev, shape, bf), vb.view(dev, shape, bf),
            cu, cu, y.view(dev, shape, bf)};
  F::Attrs at{int64_t(n), int64_t(n), scale};
  auto plan = functional::prepare_flash_attn_varlen_func_args(ctx, a, at);
  require(plan.provider_id() == std::string("pilot.ascend.cann91.flash_attn_varlen_bsh.0:") + F::hash,
          "unexpected attention provider");
  auto invalid = at;
  invalid.causal = true;
  require(!functional::can_prepare_flash_attn_varlen_func(ctx, a, invalid), "accepted causal");
  invalid = at;
  invalid.softmax_scale = std::numeric_limits<double>::infinity();
  require(!functional::can_prepare_flash_attn_varlen_func(ctx, a, invalid), "accepted infinite scale");
  invalid.softmax_scale = NAN;
  require(!functional::can_prepare_flash_attn_varlen_func(ctx, a, invalid), "accepted NaN scale");
  auto bad = a;
  bad.out.data() = nullptr;
  reject([&] { plan.run(ctx, bad); });
  bad.out.data() = a.q.data();
  reject([&] { plan.run(ctx, bad); });
  reject([&] { plan.run(wrong, a); });
  y.compare(empty);
  plan.run(ctx, a);
  check(rt::StreamSynchronize(first.value), "inference");
  auto expected = std::vector<Word>(count);
  y.compare(expected);
  a.out.data() = second.view(dev, shape, bf).data();
  // Reuse the same prefix address after modifying it in stream order.
  // A cached plan must reject both shared and independently rebound bad
  // prefixes without touching the new destination.
  const int32_t invalid_pair[]{0, int32_t(n - 1)}, valid_pair[]{0, int32_t(n)};
  check(rt::MemcpyAsync(cu.data(), invalid_pair, sizeof(invalid_pair),
                        rt::kMemcpyHostToDevice, first.value), "invalidate shared prefix");
  reject([&] { plan.run(ctx, a); });
  second.compare(empty);
  check(rt::MemcpyAsync(cu.data(), valid_pair, sizeof(valid_pair),
                        rt::kMemcpyHostToDevice, first.value), "restore shared prefix");
  Buffer<int32_t> distinct(first.value, {1, int32_t(n)});
  auto separate = a;
  separate.cu_seqlens_k.data() = distinct.view(dev, {2}, DataType::kInt32).data();
  reject([&] { plan.run(ctx, separate); });
  second.compare(empty);
  std::cout << "PASS shared and separate prefix checks S=" << n << std::endl;
  // Plans may migrate after draining the previous stream (provider_sdk.h).
  check(rt::StreamSynchronize(other.value), "drain second stream");
  plan.run(moved, a);
  check(rt::StreamSynchronize(other.value), "rebind");
  second.compare(expected);
  std::cout << "PASS inference S=" << n << " provider=" << plan.provider_id() << std::endl;
  a.softmax_lse.emplace(lse);
  auto train = functional::prepare_flash_attn_varlen_func_args(ctx, a, at);
  train.run(ctx, a);
  check(rt::StreamSynchronize(first.value), "training forward");
  second.compare(expected);
  auto actual = stats.read();
  for (std::size_t i = 0; i < actual.size(); ++i)
    require(std::abs(actual[i] - (std::log(double(n)) + (i / n) * scale)) < 2e-6, "LSE mismatch");
  G::Args b{a.q, a.k, a.v, cu, cu, a.out, lse, grad.view(dev, shape, bf),
            dq.view(dev, shape, bf), dk.view(dev, shape, bf), dv.view(dev, shape, bf)};
  G::Attrs bt{int64_t(n), int64_t(n)};
  auto back = functional::prepare_flash_attn_varlen_backward_args(ctx, b, bt);
  reject([&] { back.run(wrong, b); });
  if (n == 4096) {
    auto admits = [&](const Context &c, bool expected) {
      auto inference = a;
      inference.softmax_lse.reset();
      return bool(functional::can_prepare_flash_attn_varlen_func(c, inference, at)) == expected &&
             bool(functional::can_prepare_flash_attn_varlen_func(c, a, at)) == expected &&
             bool(functional::can_prepare_flash_attn_varlen_backward(c, b, bt)) == expected;
    };
    aclrtContext primary = nullptr, secondary = nullptr;
    require(aclrtGetCurrentContext(&primary) == ACL_SUCCESS && primary, "primary");
    require(aclrtCreateContext(&secondary, dev.index()) == ACL_SUCCESS && secondary != primary,
            "secondary");
    Context foreign(dev);
    require(aclrtCreateStream(&foreign.stream) == ACL_SUCCESS, "secondary stream");
    const bool secondary_ok = admits(foreign, true) && admits(ctx, false);
    require(aclrtSetCurrentContext(primary) == ACL_SUCCESS, "restore primary");
    const bool primary_ok = admits(ctx, true) && admits(foreign, false);
    require(aclrtSetCurrentContext(secondary) == ACL_SUCCESS, "switch context");
    require(aclrtDestroyStream(foreign.stream) == ACL_SUCCESS, "destroy foreign stream");
    require(aclrtDestroyContext(secondary) == ACL_SUCCESS, "destroy secondary");
    require(aclrtSetCurrentContext(primary) == ACL_SUCCESS, "restore context");
    require(secondary_ok && primary_ok, "incorrect stream context eligibility");
    require(aclmdlRICaptureBegin(ctx.stream, static_cast<aclmdlRICaptureMode>(0)) == ACL_SUCCESS,
            "begin capture");
    const bool capture_rejected = admits(ctx, false);
    require(aclrtMemsetAsync(b.dq.data(), 64, 0, 64, ctx.stream) == ACL_SUCCESS, "record test node");
    aclmdlRI graph = nullptr;
    require(aclmdlRICaptureEnd(ctx.stream, &graph) == ACL_SUCCESS, "end capture");
    require(aclmdlRIDestroy(graph) == ACL_SUCCESS, "destroy graph");
    require(capture_rejected && admits(ctx, true), "incorrect capture eligibility");
    std::cout << "PASS D72 forward and backward context isolation, capture rejection" << std::endl;
  }
  auto alias = b;
  alias.dk.data() = b.dq.data();
  reject([&] { back.run(ctx, alias); });
  back.run(ctx, b);
  check(rt::StreamSynchronize(first.value), "training backward");
  for (std::size_t i = 0; i < n * heads; ++i)
    expected[i * width + 70] = round_even(scale * (n - n % 2) / n);
  dq.compare(expected);
  for (std::size_t i = 0; i < n * heads; ++i) {
    expected[i * width + 70] = 0;
    expected[i * width + 71] = !v[i * width] ? 0 : round_even((i / heads) % 2 ? -scale : scale);
  }
  dk.compare(expected);
  dv.compare(dy);
  qb.compare(q);
  kb.compare(k);
  vb.compare(v);
  grad.compare(dy);
  stats.compare(actual);
  ends.compare({0, int32_t(n)});
  std::cout << "PASS LSE and gradients S=" << n << " provider=" << back.provider_id() << std::endl;
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "pass visible device ordinal");
    auto dev = select_device(std::stoi(argv[1]));
    exercise(dev, 4096);
    exercise(dev, 127);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL Ascend D72 " << e.what() << '\n';
    return 1;
  }
}
