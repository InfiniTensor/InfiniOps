#include "../../../providers/ascend/aclnn/max_dim/max_dim.cc"

#include <array>
#include <iostream>

namespace replay {
using Contract = contracts::MaxDim;
constexpr auto fp = DataType::kFloat32;
constexpr auto i64 = DataType::kInt64;
const Device npu(Device::Type::kAscend, 0);

struct Data {
  alignas(64) std::array<float, 22> x{
      42, -0.f, +0.f, -1, -INFINITY, 7, 7, 6, 0, -1, NAN, 3, NAN,
      -INFINITY, -INFINITY, -INFINITY, -INFINITY, 1, 2, INFINITY, INFINITY, 42};
  alignas(64) std::array<float, 7> v{};
  alignas(64) std::array<int64_t, 7> i{};

  Contract::Args args(bool keep) {
    Tensor::Shape out = keep ? Tensor::Shape{5, 1} : Tensor::Shape{5};
    v.fill(42);
    i.fill(-42);
    indices = i.data() + 1;
    elements = 20;
    return {{x.data() + 1, {5, 4}, fp, npu}, {v.data() + 1, out, fp, npu},
            {indices, out, i64, npu}};
  }
  void verify(const Data &original) const {
    require(!std::memcmp(x.data(), original.x.data(), sizeof(x)), "input overwritten");
    require(v.front() == 42 && v.back() == 42 && i.front() == -42 && i.back() == -42, "guard");
    constexpr int expected[] = {0, 0, 1, 0, 2};
    for (size_t r = 0; r < 5; ++r) {
      require(i[1 + r] == expected[r], "first index");
      require(!std::memcmp(&v[1 + r], &x[1 + 4 * r + expected[r]], sizeof(float)), "value bits");
    }
  }
};

WorkspaceLease acquire(size_t bytes) {
  require(!workspace && bytes == elements * 5, "unexpected lease");
  auto *p = new unsigned char[bytes + 16];
  std::memset(p, 0xa5, bytes + 16);
  workspace = p + 8;
  return {std::shared_ptr<void>(workspace, [p, bytes](void *) {
    require(pending.empty() && !descriptors, "early workspace release");
    for (size_t j = 0; j < 8; ++j)
      require(p[j] == 0xa5 && p[bytes + 8 + j] == 0xa5, "lease guard");
    delete[] p;
    workspace = nullptr;
    ++releases;
  }), bytes};
}

void test() {
  sdk::Registry registry;
  sdk::register_ascend_aclnn_max_dim(registry);
  registry.freeze();
  Context ctx(npu);
  ctx.stream = stream = &streams[0];
  ctx.acquire_workspace = acquire;

  // Metadata only. The caller lease excludes both output tensors and
  // opaque ACLNN allocations, whose sizes are known only at execution.
  Contract::Args gemma{{nullptr, {65536, 4096}, fp, npu}, {nullptr, {65536, 1}, fp, npu},
                       {nullptr, {65536, 1}, i64, npu}};
  auto big = registry.prepare<Contract>(ctx, gemma, {1, true});
  require(big.workspace_size_in_bytes() == 1342177280 && !big.capture_safe(), "Gemma lease");
  auto too_wide = std::numeric_limits<size_t>::max() / 5 + 1;
  Contract::Args overflow{{nullptr, {1, too_wide}, fp, npu}, {nullptr, {1}, fp, npu},
                          {nullptr, {1}, i64, npu}};
  require(!registry.can_prepare<Contract>(ctx, overflow, {-1, false}), "workspace overflow");
  require(!queries && allocations.empty(), "prepare performed ACLNN work");

  Data a, b;
  b.x[5] = 12;
  const Data original_a = a, original_b = b;
  auto args = a.args(true);
  auto plan = registry.prepare<Contract>(ctx, args, {1, true});
  require(plan.workspace_size_in_bytes() == 100, "index scratch charged to lease");
  alignas(64) char buf[100];
  ctx.workspace = buf;
  ctx.workspace_size_in_bytes = 99;
  require(!plan.run_if_supported(ctx, args, {1, true}), "short lease accepted");
  ctx.workspace_size_in_bytes = 100;
  auto reject = [&](Contract::Args bad) {
    require(!plan.run_if_supported(ctx, bad, {1, true}) && !queries, "invalid live binding");
  };
  auto bad = args;
  bad.values.data() = bad.input.data();
  reject(bad);
  bad.values.data() = args.values.data();
  bad.indices.data() = a.x.data() + 2;
  reject(bad);
  bad.indices.data() = a.v.data() + 2;
  reject(bad);
  bad.indices.data() = reinterpret_cast<char *>(args.indices.data()) + 1;
  reject(bad);
  bad.indices.data() = args.indices.data();
  bad.input.data() = reinterpret_cast<char *>(args.input.data()) + 1;
  reject(bad);
  bad.input.data() = args.input.data();
  bad.values.data() = reinterpret_cast<char *>(args.values.data()) + 1;
  reject(bad);
  ctx.stream = nullptr;
  reject(args);
  ctx.stream = stream;
  current_device = 1;
  reject(args);
  current_device = 0;
  ctx.workspace = nullptr;
  ctx.workspace_size_in_bytes = 0;

  auto short_ctx = ctx;
  short_ctx.acquire_workspace = [](size_t bytes) {
    auto lease = acquire(bytes);
    --lease.size_in_bytes;
    return lease;
  };
  try {
    plan.call(short_ctx, args);
    throw std::logic_error("accepted short allocation");
  } catch (const std::invalid_argument &error) {
    require(std::string(error.what()).find("short lease") != std::string::npos, "wrong lease error");
  }
  require(!queries && !syncs && releases == 1 && !workspace, "short lease lifetime");

  // Fail growth after the first three submissions. Only the first two
  // nonzero generations remain. Drain the queue before returning the lease.
  fail_at = 4;
  try {
    plan.call(ctx, args);
    throw std::logic_error("ignored allocator error");
  } catch (const std::runtime_error &error) {
    require(std::string(error.what()) == "allocate Ascend workspace failed: 207001", "wrong error");
  }
  require(syncs == 1 && releases == 2 && queries == 4 && live.size() == 2, "failure lifetime");
  require(allocations == std::vector<size_t>{64, 96, 144}, "unexpected pinned growth");
  require(a.v[1] == 42 && a.i[1] == -42, "submission after failure");

  fail_at = queries = 0;
  plan.call(ctx, args);
  a.verify(original_a);
  auto rebound = b.args(true);
  a.v[1] = 17;
  a.i[1] = 17;
  plan.call(ctx, rebound);
  b.verify(original_b);
  require(a.v[1] == 17 && a.i[1] == 17 && allocations.size() == 4, "stale output or unnecessary growth");
  ctx.stream = stream = &streams[1];
  plan.call(ctx, a.args(true));
  a.verify(original_a);
  require(live.size() == 6 && allocations.size() == 7, "stream arenas not isolated");
  ctx.stream = stream = &streams[0];
  auto flat = b.args(false);
  auto squeeze = registry.prepare<Contract>(ctx, flat, {-1, false});
  squeeze.call(ctx, flat);
  b.verify(original_b);
  require(syncs == 5 && releases == 6 && !workspace && !descriptors &&
          allocations.size() == 7 && queries == 20, "return to warmed stream");
  std::cout << "Gemma lease bytes=" << big.workspace_size_in_bytes()
            << " injected=207001 releases=" << releases << " syncs=" << syncs
            << " synthetic retained generations=" << live.size() << "\n";
}
} // namespace replay

int main() { replay::test(); }
