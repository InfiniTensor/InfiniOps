#include "device.h"
#include <infini/ops/contracts/fill.h>

#include <algorithm>
#include <cstring>
#include <iostream>
#include <limits>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Fill = contracts::Fill;
using Word = std::uint16_t;
constexpr auto bf = DataType::kBFloat16;
const Policy candidate{"cambricon_bang.cambricon.creation.fill.dense_zero"};
const Policy original{std::string("pilot.cambricon.fill.0:") + Fill::hash};

void exercise(Context &ctx, Queue &first, Queue &second, std::size_t n) {
  const auto &r = sdk::global_registry();
  const bool eligible = n >= 32768 && n <= (1u << 28);
  const bool selected = eligible && n >= 131072 && r.has_selector<Fill>(ctx.device.type());
  Buffer storage((n + 64) * sizeof(Word));
  auto bind = [&](Buffer &b, int offset) {
    return Fill::Args{Tensor(static_cast<Word *>(b.data) + offset, {n}, bf, ctx.device)};
  };
  ctx.stream = first.value;
  auto args = bind(storage, 0);
  require(r.can_replace<Fill>(ctx, args, {}, candidate) == eligible, "substitution domain");
  require(bool(r.can_prepare<Fill>(ctx, args, {}, candidate)) == eligible, "explicit domain");
  require(!r.try_automatic<Fill>(ctx, args, {}, sdk::Use::Immediate, true), "capture admitted");
  for (auto use : {sdk::Use::Immediate, sdk::Use::Retained, sdk::Use::Cached}) {
    auto automatic = r.prepare_for<Fill>(ctx, args, {}, use);
    require(automatic.provider_id() == (selected ? candidate : original).provider_id, "selector");
    require(r.prepare_for<Fill>(ctx, args, {}, use, original).provider_id() == original.provider_id,
            "explicit policy overridden");
  }
  auto plan = r.prepare_for<Fill>(ctx, args, {}, sdk::Use::Cached, eligible ? candidate : original);
  require(!eligible || (!plan.workspace_size_in_bytes() && !plan.capture_safe()), "plan properties");
  Buffer scratch(plan.workspace_size_in_bytes());
  ctx.workspace = scratch.data;
  ctx.workspace_size_in_bytes = scratch.bytes;
  if (eligible) {
    require(!plan.run_if_supported(ctx, args, {-0.0}), "negative zero rebound");
    require(!plan.run_if_supported(Context(ctx.device), args, {}), "no stream");
    require(!plan.run_if_supported(ctx, {Tensor(storage.data, {n - 1}, bf, ctx.device)}, {}),
            "changed shape");
  }
  for (int turn = 0; turn < 2; ++turn) {
    Buffer other(turn ? storage.bytes : 0);
    auto &dst = turn ? other : storage;
    ctx.stream = turn ? second.value : first.value;
    const int offset = turn ? 1 : 32;
    std::vector<Word> expected(n + 64, 0xffc5);
    dst.put(expected);
    std::fill_n(expected.begin() + offset, n, 0);
    plan.call(ctx, bind(dst, offset));
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    require(dst.get<Word>() == expected, "wrong fill or guard overwrite");
  }
  ctx.workspace = nullptr;
  ctx.workspace_size_in_bytes = 0;
  std::cout << "PASS " << n << " eligible=" << eligible << " selected=" << selected << std::endl;
}

void exclusions(Context &ctx) {
  const auto &r = sdk::global_registry();
  Buffer storage(1024 * 1024);
  auto reject = [&](const Tensor &out, double value) {
    require(!r.can_prepare<Fill>(ctx, {out}, {value}, candidate), "unexpected candidate");
    require(r.prepare<Fill>(ctx, {out}, {value}).provider_id() == original.provider_id,
            "expected original plan");
  };
  Tensor dense(storage.data, {131072}, bf, ctx.device);
  for (double value : {-0., 1., -1., std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()})
    reject(dense, value);
  reject(Tensor(storage.data, {256, 512}, bf, ctx.device, {513, 1}), 0.);
  reject(Tensor(storage.data, {131072}, DataType::kFloat32, ctx.device), 0.);
  reject(Tensor(storage.data, {0}, bf, ctx.device), 0.);
  auto plan = r.prepare<Fill>(ctx, {dense}, {-0.});
  Buffer scratch(plan.workspace_size_in_bytes());
  ctx.workspace = scratch.data;
  ctx.workspace_size_in_bytes = scratch.bytes;
  plan.call(ctx, {dense});
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  const auto words = storage.get<Word>();
  require(std::all_of(words.begin(), words.begin() + dense.numel(),
                      [](Word value) { return value == 0x8000; }), "lost zero sign");
}
} // namespace

int main() try {
  use_isolated_card();
  cnrtDeviceProp_t prop{};
  check(cnrtGetDeviceProperties(&prop, 0));
  char uuid[33]{};
  for (unsigned i = 0; i < 16; ++i)
    std::snprintf(uuid + i * 2, 3, "%02x", unsigned(static_cast<unsigned char>(prop.uuid.uuid[i])));
  if (auto *expected = std::getenv("INFINIOPS_TEST_CAMBRICON_UUID"))
    require(std::strcmp(uuid, expected) == 0, "wrong MLU UUID");
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Context ctx(Device(Device::Type::kCambricon, 0));
  Queue a, b;
  std::cout << "logical0=" << prop.name << " uuid=" << uuid << std::endl;
  for (auto n : {32767, 32768, 32769, 131071, 131072, 131073, 262143, 262144, 262145,
                 768512, 1 << 25, (1 << 25) + 1, 327 * 262208, 407 * 262208,
                 458 * 262208, 1 << 28, (1 << 28) + 1})
    exercise(ctx, a, b, n);
  exclusions(ctx);
  std::cout << "PASS exclusions" << std::endl;
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
