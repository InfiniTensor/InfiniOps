#include "device.h"
#include <infini/ops/contracts/sum.h>
#include <algorithm>
#include <cstring>
#include <iostream>
#include <random>
#include <unistd.h>

#ifdef SUM_TRACE
void expect_sum(cnrtQueue_t, const void *, const void *);
void check_sum(bool, bool);
#endif

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Sum = contracts::Sum;
const Policy direct{"cambricon.cnnl.sum.strided"};

template <typename T>
void exercise(Context ctx, cnrtQueue_t other, size_t n, size_t m, bool batch, bool keep, size_t gap = 0) {
  constexpr bool last = sizeof(T) == 4;
  constexpr auto type = last ? DataType::kFloat32 : DataType::kBFloat16;
  auto &reg = sdk::global_registry();
  const auto count = last ? n : m;
  const auto input = batch ? Tensor::Shape{1, n, m} : Tensor::Shape{n, m};
  auto output = input;
  const int axis = int(batch) + int(last);
  if (keep) output[axis] = 1;
  else output = batch ? Tensor::Shape{1, count} : Tensor::Shape{count};
  const Sum::Attrs attrs{std::vector<int64_t>{keep ? axis - int(input.size()) : axis}, keep};
  auto bind = [&](T *x, T *y, ptrdiff_t pitch) {
    return Sum::Args{batch ? Tensor(x, input, type, ctx.device, {pitch, 1, pitch})
                           : Tensor(x, input, type, ctx.device, {1, pitch}),
                     Tensor(y, output, type, ctx.device)};
  };
  const size_t stride = n + gap;
  Buffer x((stride * m + 2 * m + 128) * sizeof(T)), y((count + 128) * sizeof(T));
  auto *xp = static_cast<T *>(x.data);
  auto *yp = static_cast<T *>(y.data);
  auto a = bind(xp, yp, stride);
  auto baseline = reg.prepare<Sum>(ctx, a, attrs);
  require(baseline.provider_id() == std::string("cambricon.cnnl.sum:") + Sum::hash, "default changed");
  // Check excluded neighbors with the same full numerical and binding tests.
  const bool qualified = last ? m == 1024 || m == 1152 : n != 1025 && m != 2048;
  require(bool(reg.can_prepare<Sum>(ctx, a, attrs, direct)) == qualified, "wrong qualification");
  auto plan = reg.prepare<Sum>(ctx, a, attrs, qualified ? direct : Policy{});
  require(plan.provider_id() == (qualified ? direct.provider_id : baseline.provider_id()),
          "wrong provider");
  std::cout << "n=" << n << " m=" << m << " batch=" << batch << " keep=" << keep
            << " qualified=" << qualified << " pitch=" << stride << " axis=" << attrs.dim->front() << " item=" << sizeof(T)
            << " ws=" << baseline.workspace_size_in_bytes() << "," << plan.workspace_size_in_bytes()
            << std::endl;

  Buffer work(std::max(baseline.workspace_size_in_bytes(), plan.workspace_size_in_bytes()));
  ctx.workspace = work.data;
  ctx.workspace_size_in_bytes = work.bytes;
  Context invalid(ctx.device);
  require(!plan.run_if_supported(invalid, a, attrs), "missing stream accepted");
  invalid = ctx;
  invalid.stream = nullptr;
  require(!reg.can_prepare<Sum>(invalid, a, attrs, direct), "missing stream qualified");
  const bool bang = !last && n == 4096 && (m == 1024 || m == 1152);
  require(bang == (plan.workspace_size_in_bytes() == 0), "unexpected scratch requirement");
  if (!bang) {
    invalid = ctx;
    invalid.workspace_size_in_bytes = 0;
    require(!plan.run_if_supported(invalid, a, attrs), "undersized workspace accepted");
  }
  require(!plan.run_if_supported(ctx, bind(xp, xp + 1, stride), attrs), "alias accepted");
  require(!plan.run_if_supported(ctx, bind(xp, yp, n + 2), attrs), "pitch changed");
  require(!plan.run_if_supported(ctx, a, {attrs.dim, !keep}), "keepdim changed");
  require(!reg.can_prepare<Sum>(ctx, bind(xp, yp, n + 2), attrs, direct), "gap accepted");
  require(!reg.can_prepare<Sum>(ctx, {Tensor(xp, input, type, ctx.device), a.out}, attrs, direct),
          "dense accepted");
  for (void *ptr : {x.data, y.data, static_cast<void *>(static_cast<char *>(work.data) + 1)}) {
    if (bang) break;
    invalid = ctx;
    invalid.workspace = ptr;
    bool rejected = false;
    try { plan.run(invalid, a); } catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "overlap or unaligned workspace accepted");
  }
  std::mt19937 gen(7119);
  std::vector<T> values(x.bytes / sizeof(T), 0x5531), sentinels(y.bytes / sizeof(T), 0x5531);
  auto original = ctx.stream;
  for (unsigned pattern = 0; pattern < (bang ? 8u : 4u); ++pattern) {
    const size_t offset = pattern == 0 ? 0 : pattern * 3;
    ctx.stream = pattern % 2 ? other : original;
    auto live = bind(xp + offset, yp + offset, stride);
    for (size_t col = 0; col < m; ++col) {
      for (size_t row = 0; row < n; ++row) {
        const auto k = last ? col : row;
        const auto j = last ? row : col;
        uint32_t word = (gen() & 0x8fffffff) + 0x38000000;
        if (pattern == 1) word = k == j % 127 ? 0x3f800000 : 0;
        if (pattern == 2) word = gen();
        if (pattern == 3) {
          switch (j % 6) {
          case 0: word = 0x80000000; break;
          case 1: word = k == 0 ? 0x70000000 : k == 2 ? 0xf0000000 : 0x3f800000; break;
          case 2: word = k == 0 ? 0x7f800000 : k == 1 ? 0xff800000 : 0; break;
          case 3: word = k == 3 ? 0xffc10000 : k == 6 ? 0x7f810000 : 0; break;
          case 4: word = gen() & 0x807fffff; break;
          case 5: word = k % 2 ? 0x7f7f0000 : 0xff7f0000; break;
          }
        }
        if (pattern >= 4 && pattern <= 6) {
          const size_t pivot = (j * 17 + pattern * 347) % n;
          const size_t pair = (pivot + (pattern == 4 ? 32 : pattern == 5 ? 1376 : 1)) % n;
          word = k == pivot ? 0x70000000 : k == pair ? 0xf0000000 : 0x3f800000;
        }
        values[offset + col * stride + row] = last ? word : word >> 16;
      }
    }
    x.put(values);
    std::vector<T> expected;
    for (bool candidate : {false, true}) {
      y.put(sentinels);
      auto q = static_cast<cnrtQueue_t>(ctx.stream);
#ifdef SUM_TRACE
      expect_sum(q, live.input.data(), live.out.data());
#endif
      Context submission = ctx;
      if (candidate && bang) {
        submission.workspace = nullptr;
        submission.workspace_size_in_bytes = 0;
      }
      (candidate ? plan : baseline).run(submission, live);
      check(cnrtQueueSync(q));
#ifdef SUM_TRACE
      check_sum(candidate && qualified, candidate && bang);
#endif
      auto result = y.get<T>();
      require(x.get<T>() == values, "input modified");
      for (size_t j = 0; j < result.size(); ++j) {
        if (j < offset || j >= offset + count)
          require(result[j] == sentinels[j], "output guard overwritten");
        else if (pattern == 1)
          require(result[j] == (last ? 0x3f800000u : 0x3f80u), "incorrect finite sum");
      }
      if (candidate) require(expected == result, "bitwise mismatch");
      else expected = std::move(result);
    }
#ifdef SUM_ONLINE
    // Supply a lease over the same ordered scratch, with storage retained
    // until the queue is drained. Each call may use either implementation.
    Context eager(ctx.device);
    eager.stream = ctx.stream;
    eager.acquire_workspace = [&](std::size_t bytes) {
      require(bytes <= work.bytes, "unexpected online scratch");
      return WorkspaceLease{std::shared_ptr<void>(work.data, [](void *) {}), work.bytes};
    };
    const Policy tiled{"cambricon.cnnl.sum.strided.tiled"};
    require(reg.can_replace<Sum>(eager, live, attrs, tiled, true) == bang,
            "incorrect online qualification");
    require(!reg.can_replace<Sum>(ctx, live, attrs, tiled, true), "fixed scratch qualified");
    if (bang && pattern == 0) {
      for (int i = 0; i < 16; ++i) {
        y.put(sentinels);
        functional::sum_args(eager, live, attrs);
        check(cnrtQueueSync(static_cast<cnrtQueue_t>(eager.stream)));
        require(y.get<T>() == expected && x.get<T>() == values, "online result mismatch");
      }
    }
#endif
  }
}
} // namespace

int main() try {
  use_isolated_card();
  cnrtDeviceProp_t prop{};
  check(cnrtGetDeviceProperties(&prop, 0));
  char uuid[33]{};
  for (unsigned i = 0; i < 16; ++i)
    std::snprintf(uuid + 2 * i, 3, "%02x", unsigned(static_cast<unsigned char>(prop.uuid.uuid[i])));
  const auto *expected = std::getenv("INFINIOPS_TEST_CAMBRICON_UUID");
  require(expected && !std::strcmp(uuid, expected), "wrong MLU UUID");
  std::cout << "PID=" << getpid() << " logical0=" << prop.name << " uuid=" << uuid << std::endl;
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Queue first, second;
  Context ctx(Device(Device::Type::kCambricon, 0));
  ctx.stream = first.value;
  for (bool batch : {false, true}) {
    for (bool keep : {false, true}) {
      for (size_t m : {1152, 4096, 1024, 2560})
        exercise<uint32_t>(ctx, second.value, 256, m, batch, keep);
      for (size_t n : {256, 330, 577, 1025, 4096})
        exercise<uint16_t>(ctx, second.value, n, 1024, batch, keep);
      if (batch) exercise<uint16_t>(ctx, second.value, 4096, 1152, batch, keep);
      for (size_t gap : {1, 64})
        for (size_t m : {1024, 1152})
          exercise<uint16_t>(ctx, second.value, 4096, m, batch, keep, gap);
      exercise<uint16_t>(ctx, second.value, 4096, 2048, batch, keep);
      exercise<uint16_t>(ctx, second.value, 4096, 4304, batch, keep);
    }
  }
  std::cout << "strided Sum passed" << std::endl;
} catch (const std::exception &error) {
  std::cerr << error.what() << std::endl;
  return 1;
}
