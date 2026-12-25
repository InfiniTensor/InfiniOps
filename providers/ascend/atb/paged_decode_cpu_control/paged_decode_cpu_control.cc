#include "../../../common/checked_create.h"
#include <thread>
#include <infini/ops/contracts/attention_paged_decode_cpu_control.h>
#include <acl/acl.h>
#include <atb/atb_infer.h>
#include <atb/context.h>
#include <atb/operation.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
namespace rt = infini::rt::runtime;
using Contract = contracts::FlashPagedDecodeCpuControl;
constexpr auto device = Device::Type::kAscend;
constexpr std::size_t max_lanes = 64;

void check(int status, const char *step) {
  if (status) throw std::runtime_error(std::string("ATB CPU-control attention: ") +
      step + " failed (" + std::to_string(status) + ")");
}
aclrtContext current_context(const Context &ctx) {
  aclrtContext owner = nullptr;
  int ordinal = -1;
  check(aclrtGetCurrentContext(&owner), "get context");
  check(aclrtGetDevice(&ordinal), "get device");
  if (!owner || ordinal < 0 || static_cast<std::size_t>(ordinal) != ctx.device.index())
    throw std::invalid_argument("ATB CPU-control attention requires its prepared current device");
  return owner;
}
atb::Tensor tensor(aclDataType dtype, std::initializer_list<int64_t> shape,
                   void *pointer, std::size_t bytes, bool host = false) {
  atb::Tensor t{};
  t.desc.dtype = dtype;
  t.desc.format = ACL_FORMAT_ND;
  t.desc.shape.dimNum = shape.size();
  std::copy(shape.begin(), shape.end(), t.desc.shape.dims);
  t.deviceData = host ? nullptr : pointer;
  t.hostData = host ? pointer : nullptr;
  t.dataSize = bytes;
  return t;
}
bool overlaps(const void *a, std::size_t an, const void *b, std::size_t bn) {
  const auto x = reinterpret_cast<std::uintptr_t>(a), y = reinterpret_cast<std::uintptr_t>(b);
  if (an > std::numeric_limits<std::uintptr_t>::max() - x ||
      bn > std::numeric_limits<std::uintptr_t>::max() - y)
    throw std::invalid_argument("ATB CPU-control attention address span overflows");
  return an && bn && x < y + bn && y < x + an;
}
void validate_lease(const WorkspaceLease &lease, std::size_t bytes, const Contract::Args &a) {
  if (!bytes) return;
  if (!lease.data || lease.size_in_bytes < bytes ||
      reinterpret_cast<std::uintptr_t>(lease.data.get()) % 32)
    throw std::invalid_argument("ATB CPU-control attention lease is missing, undersized or unaligned");
  for (const auto *t : {&a.q, &a.k_cache, &a.v_cache, &a.out})
    if (overlaps(lease.data.get(), bytes, t->data(), t->numel() * t->element_size()))
      throw std::invalid_argument("ATB CPU-control attention lease overlaps a bound device tensor");
}

struct Lane {
  atb::Operation *operation = nullptr;
  rt::Event event{};
  bool pending = false;
  std::vector<int32_t> lengths, pages;
  atb::VariantPack pack;
  WorkspaceLease table, scratch;
};
// Setup computes a byte count without observing scratch. Execute consumes it
// only on the ATB context's bound stream. Each submitted lane keeps its own
// lease until completion, including when a larger allocation replaces it.
struct OrderedScratch {
  aclrtContext owner;
  rt::Stream stream;
  atb::Context* context = nullptr;
  WorkspaceLease current{};
  bool failed = false;
};
std::shared_ptr<OrderedScratch> scratch_for(aclrtContext owner, rt::Stream stream) {
  static thread_local std::vector<std::weak_ptr<OrderedScratch>> entries;
  for (auto it=entries.begin(); it!=entries.end();) {
    if (auto entry=it->lock()) {
      if (entry->owner==owner && entry->stream==stream) return entry;
      ++it;
    } else {
      it=entries.erase(it);
    }
  }
  auto entry=std::make_shared<OrderedScratch>(OrderedScratch{owner,stream});
  entries.emplace_back(entry);
  return entry;
}
struct State {
  aclrtContext owner = nullptr;
  rt::Stream stream{};
  atb::Context *context = nullptr;
  atb::infer::PagedAttentionParam parameters;
  std::vector<std::unique_ptr<Lane>> lanes;
  std::shared_ptr<OrderedScratch> scratch;
  std::size_t cursor = 0;
  bool failed = false;

  // No host controls, ATB object or lease may disappear before completion.
  // On a failed drain retain the entire state; never retry compute elsewhere.
  bool close() noexcept {
    aclrtContext caller = nullptr;
    if (aclrtGetCurrentContext(&caller) != ACL_SUCCESS || !caller ||
        (caller != owner && aclrtSetCurrentContext(owner) != ACL_SUCCESS)) return false;
    bool safe = rt::StreamSynchronize(stream) == rt::kSuccess;
    for (auto &lane : lanes) {
      if (safe && lane->operation) {
        safe = atb::DestroyOperation(lane->operation) == 0;
        if (safe) lane->operation = nullptr;
      }
      if (safe && lane->event) {
        safe = rt::EventDestroy(lane->event) == rt::kSuccess;
        if (safe) lane->event = nullptr;
      }
    }
    if (safe && scratch && scratch.use_count()==1 && scratch->context) {
      safe = atb::DestroyContext(scratch->context) == 0;
      if (safe) scratch->context = nullptr;
    }
    if (safe) {
      lanes.clear();
      scratch = {};
    }
    if (caller != owner && aclrtSetCurrentContext(caller) != ACL_SUCCESS) safe = false;
    return safe;
  }
};

class Plan final : public sdk::Implementation<Contract> {
  std::unique_ptr<State> state_;
  std::thread::id owner_thread_;

  Lane &acquire_lane() {
    auto &s = *state_;
    if (!s.lanes.empty()) {
      auto &lane = *s.lanes[s.cursor];
      const auto status = lane.pending ? rt::EventQuery(lane.event) : rt::kSuccess;
      if (status == rt::kSuccess) {
        lane.pending = false;
        lane.scratch = {};
        s.cursor = (s.cursor + 1) % s.lanes.size();
        return lane;
      }
      if (!rt::IsEventNotReady(status)) check(status, "query lane completion");
      if (s.lanes.size() == max_lanes) {
        // Bounded backpressure only; ordinary submission never drains the stream.
        check(rt::EventSynchronize(lane.event), "wait oldest bounded lane");
        lane.pending = false;
        lane.scratch = {};
        s.cursor = (s.cursor + 1) % s.lanes.size();
        return lane;
      }
    }
    s.lanes.push_back(std::make_unique<Lane>());
    auto &lane = *s.lanes.back();
    provider_detail::checked_create(lane.operation, [&](auto *out) {
      return atb::CreateOperation(s.parameters, out);
    }, check, "create lane operation");
    provider_detail::checked_create(lane.event, [](auto *out) {
      return rt::EventCreate(out);
    }, check, "create lane completion");
    lane.pack.inTensors.resize(5);
    lane.pack.outTensors.resize(1);
    return lane;
  }

public:
  Plan(const Context &ctx, const Contract::Args &a, const Contract::Attrs &at)
      : state_(std::make_unique<State>()) {
    auto &s = *state_;
    s.owner = current_context(ctx);
    s.stream = static_cast<rt::Stream>(ctx.stream);
    s.scratch = scratch_for(s.owner, s.stream);
    owner_thread_ = std::this_thread::get_id();
    s.parameters.headNum = a.q.size(2);
    s.parameters.kvHeadNum = a.k_cache.size(2);
    s.parameters.qkScale = static_cast<float>(at.softmax_scale.value_or(
        1.0 / std::sqrt(static_cast<double>(a.q.size(3)))));
    s.lanes.reserve(max_lanes);
    try {
      if (s.scratch->failed) throw std::runtime_error("ATB stream owner is retired");
      if (!s.scratch->context) {
        provider_detail::checked_create(s.scratch->context, [](auto *out) {
          return atb::CreateContext(out);
        }, check, "create context");
        check(s.scratch->context->SetExecuteStream(static_cast<aclrtStream>(ctx.stream)), "bind stream");
      }
      s.context=s.scratch->context;
    } catch (...) {
      if (!s.close()) (void)state_.release();
      throw;
    }
  }
  ~Plan() override {
    if (state_ && !state_->close()) {
      std::fputs("ATB CPU-control attention: quarantining resources after failed drain\n", stderr);
      (void)state_.release();
    }
  }
  Support binding_support(const Context &ctx) const override {
    if (std::this_thread::get_id() != owner_thread_ || ctx.stream != state_->stream ||
        current_context(ctx) != state_->owner || !ctx.acquire_workspace)
      return Support::No("ATB decode requires its original worker, context, stream and a lease allocator");
    return Support::Yes();
  }
  // CPU tiling is explicit; this provider has no graph-capture qualification.
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    auto &s = *state_;
    if (s.failed || s.scratch->failed) throw std::runtime_error("ATB CPU-control attention plan is retired");
    try {
      auto &lane = acquire_lane();
      const auto b = a.q.size(0), h = a.q.size(2), d = a.q.size(3);
      const auto columns = a.block_table.size(1), factor = a.k_cache.size(1) / 64;
      const auto *lengths = static_cast<const int32_t *>(a.cache_seqlens.data());
      const auto *pages = static_cast<const int32_t *>(a.block_table.data());
      lane.lengths.assign(lengths, lengths + b);
      lane.pages.assign(b * columns * factor, 0);
      for (std::size_t row = 0; row < b; ++row) {
        const auto used = (static_cast<std::size_t>(lane.lengths[row]) + 63) / 64;
        for (std::size_t col = 0; col < used; ++col)
          lane.pages[row * columns * factor + col] =
              pages[row * columns + col / factor] * factor + col % factor;
      }
      const auto table_bytes = lane.pages.size() * sizeof(int32_t);
      if (lane.table.size_in_bytes < table_bytes) lane.table = ctx.acquire_workspace(table_bytes);
      validate_lease(lane.table, table_bytes, a);
      lane.pack.inTensors[0] = tensor(ACL_BF16, {int64_t(b), int64_t(h), int64_t(d)},
          const_cast<void *>(a.q.data()), a.q.numel() * 2);
      for (std::size_t i = 0; i < 2; ++i) {
        const auto &cache = i ? a.v_cache : a.k_cache;
        lane.pack.inTensors[i + 1] = tensor(ACL_BF16,
            {int64_t(cache.size(0) * factor), 64, int64_t(cache.size(2)), int64_t(d)},
            const_cast<void *>(cache.data()), cache.numel() * 2);
      }
      lane.pack.inTensors[3] = tensor(ACL_INT32, {int64_t(b), int64_t(columns * factor)},
          lane.table.data.get(), table_bytes);
      lane.pack.inTensors[4] = tensor(ACL_INT32, {int64_t(b)},
          lane.lengths.data(), lane.lengths.size() * sizeof(int32_t), true);
      lane.pack.outTensors[0] = tensor(ACL_BF16, {int64_t(b), int64_t(h), int64_t(d)},
          const_cast<void *>(a.out.data()), a.out.numel() * 2);
      uint64_t bytes = 0;
      check(lane.operation->Setup(lane.pack, bytes, s.context), "setup lane");
      if (bytes > std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("ATB CPU-control workspace exceeds host range");
      if (s.scratch->current.size_in_bytes < bytes) s.scratch->current = ctx.acquire_workspace(bytes);
      lane.scratch = s.scratch->current;
      validate_lease(lane.scratch, bytes, a);
      if (overlaps(lane.scratch.data.get(), bytes, lane.table.data.get(), table_bytes))
        throw std::invalid_argument("ATB CPU-control scratch overlaps its page table");
      // All controls and leases are ready before the first device submission.
      check(rt::MemcpyAsync(lane.table.data.get(), lane.pages.data(), table_bytes,
          rt::kMemcpyHostToDevice, s.stream), "upload pages");
      check(lane.operation->Execute(lane.pack, static_cast<uint8_t *>(lane.scratch.data.get()),
          bytes, s.context), "execute lane");
      check(rt::EventRecord(lane.event, s.stream), "record lane completion");
      lane.pending = true;
    } catch (...) {
      s.failed = true;
      s.scratch->failed = true;
      throw;
    }
  }
};

// A single finite attention score has unit softmax weight. Outside the
// BF16 ATB domain, gather V directly without a device copy of the controls.
// Lengths and page IDs are live host values, not part of a plan's metadata.
bool single_key(const Contract::Args &a) {
  const auto *lengths = static_cast<const int32_t *>(a.cache_seqlens.data());
  return lengths && std::all_of(lengths, lengths + a.q.size(0),
                                [](int32_t n) { return n == 1; });
}

class SingleKeyPlan final : public sdk::Implementation<Contract> {
  const aclrtContext owner_;
  const rt::Stream stream_;
  bool failed_ = false;

public:
  explicit SingleKeyPlan(const Context &ctx)
      : owner_(current_context(ctx)), stream_(static_cast<rt::Stream>(ctx.stream)) {}

  Support binding_support(const Context &ctx) const override {
    if (ctx.stream != stream_ || current_context(ctx) != owner_)
      return Support::No("single-key paged decode requires the original context and stream");
    return Support::Yes();
  }

  void execute(const Context &, const Contract::Args &a, const Contract::Attrs &) override {
    if (failed_) throw std::runtime_error("single-key paged decode plan is retired");

    // The contract checks every used page before submission. Never inspect
    // the unused tail of a row, even when it contains negative sentinels.
    const auto *pages = static_cast<const int32_t *>(a.block_table.data());
    const auto *values = static_cast<const float *>(a.v_cache.data());
    auto *out = static_cast<float *>(const_cast<void *>(a.out.data()));
    const auto heads = a.q.size(2), kv_heads = a.v_cache.size(2), dim = a.q.size(3);
    const auto group = heads / kv_heads;
    const auto span = group == 1 ? heads * dim : dim;
    failed_ = true;
    for (std::size_t row = 0; row < a.q.size(0); ++row) {
      const auto page = static_cast<std::size_t>(pages[row * a.block_table.size(1)]);
      const auto *first = values + page * a.v_cache.size(1) * kv_heads * dim;
      for (std::size_t offset = 0; offset < heads * dim; offset += span)
        check(rt::MemcpyAsync(out + row * heads * dim + offset, first + (offset / dim / group) * dim,
                              span * sizeof(float), rt::kMemcpyDeviceToDevice, stream_), "gather V");
    }
    failed_ = false;
  }
};

Support supports(const Context &ctx, const Contract::Args &a, const Contract::Attrs &at) {
  const double scale = at.softmax_scale.value_or(1.0 / std::sqrt(double(a.q.size(3))));
  if (a.q.dtype() == DataType::kFloat32) {
    if (ctx.device.type() != device || !ctx.stream || !a.v_cache.IsContiguous() ||
        !a.out.IsContiguous() || !std::isfinite(float(scale)) || float(scale) <= 0 ||
        (at.logical_kv_upper_bound != 1 && !single_key(a)))
      return Support::No("FP32 decode requires one visible key per row, contiguous V/output and a stream");
    return Support::Yes();
  }
  if (ctx.device.type() != device || !ctx.stream || a.q.dtype() != DataType::kBFloat16 ||
      a.q.size(0) > 8 || a.q.size(2) != 40 || a.q.size(3) != 128 ||
      a.k_cache.size(2) != 8 || !a.q.IsContiguous() || !a.k_cache.IsContiguous() ||
      !a.v_cache.IsContiguous() || !a.out.IsContiguous() ||
      !std::isfinite(float(scale)) || float(scale) <= 0)
    return Support::No("ATB CPU-control provider requires BF16 contiguous batch1..8 Q40/KV8 D128 decode");
  const auto page = a.k_cache.size(1), columns = a.block_table.size(1);
  if ((page != 64 && page != 256) || columns > 16384 / page ||
      a.k_cache.size(0) > std::size_t(std::numeric_limits<int32_t>::max()) / (page / 64) ||
      at.logical_kv_upper_bound > 16384)
    return Support::No("ATB CPU-control provider page/length domain is not qualified");
  return Support::Yes();
}
struct ascend_atb_paged_decode_cpu_control final {
  static void publish(sdk::Registry &registry);
};

void ascend_atb_paged_decode_cpu_control::publish(sdk::Registry &registry) {
  registry.add<Contract>({"ascend.atb.paged_decode_cpu_control.1", Contract::hash, supports,
      [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &at)
          -> std::unique_ptr<sdk::Implementation<Contract>> {
        if (a.q.dtype() == DataType::kFloat32) return std::make_unique<SingleKeyPlan>(ctx);
        return std::make_unique<Plan>(ctx, a, at);
      }, device});
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, ascend_atb_paged_decode_cpu_control)
