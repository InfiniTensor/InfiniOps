#include <infini/ops/contracts/rotary_embedding_host_positions.h>

#include <acl/acl_rt.h>
#ifdef INFINIOPS_ASCEND_ROPE_CANN91_PREVIEW
#include "../../common/stream_binding.h"
#include "../../common/lazy_ascendc.h"
#include "packed_rope_pin.h"
#endif

#include <algorithm>
#include <limits>
#include <stdexcept>

#ifdef INFINIOPS_ASCEND_ROPE_CANN91_PREVIEW
#include "aclrtlaunch_infini_rope_bf16_inline_positions.h"
#include "aclrtlaunch_infini_rope_bf16_contiguous_positions.h"
#else
extern "C" uint32_t aclrtlaunch_infini_rope_bf16_inline_positions(
    uint32_t blocks, aclrtStream stream, void *q, void *k, void *phase,
    int64_t rows, int64_t qheads, int64_t kheads, int64_t table_rows,
    int64_t p0, int64_t p1, int64_t p2, int64_t p3);

extern "C" uint32_t aclrtlaunch_infini_rope_bf16_contiguous_positions(
    uint32_t blocks, aclrtStream stream, void *q, void *k, void *phase,
    int64_t rows, int64_t qheads, int64_t kheads, int64_t table_rows,
    int64_t p0, int64_t p1, int64_t p2, int64_t p3);

#endif

namespace {
using namespace infini::ops;
using Contract = contracts::RotaryEmbeddingHostPositions;
constexpr auto device = Device::Type::kAscend;
constexpr std::size_t width = 128;
// Small batches pass each position. Larger batches pass the base of one consecutive run.
constexpr std::size_t inline_slots = 4;

Support supports(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) {
#ifdef INFINIOPS_ASCEND_ROPE_CANN91_PREVIEW
  if (!ascend::cann91::Binding::current(ctx).owner ||
      a.cos_sin_cache.size(0) > std::size_t(std::numeric_limits<int64_t>::max() / width))
    return Support::No("CANN 9.1 host RoPE requires an active 910B2C and addressable cache");
#endif
  if (ctx.device.type() != device || !ctx.stream || a.query.dtype() != DataType::kBFloat16 ||
      attrs.positions.empty() || attrs.head_size != width ||
      a.query.size(1) > width * 256 || a.key.size(1) > width * 256)
    return Support::No("Ascend host RoPE requires BF16 rows of head128");
  for (auto position : attrs.positions)
    if (position < 0 || std::size_t(position) >= a.cos_sin_cache.size(0))
      return Support::No("Host RoPE position outside phase table");
  if (attrs.positions.size() > inline_slots) {
#ifndef INFINIOPS_ASCEND_CONTIGUOUS_ROPE
    return Support::No("Ascend RoPE helper lacks the consecutive positions entry");
#else
    const auto base = attrs.positions.front();
    const auto rows = attrs.positions.size();
    const auto i64_limit = std::numeric_limits<int64_t>::max();
    if (rows != a.query.size(0) || rows != a.key.size(0) ||
        a.cos_sin_cache.size(0) > std::size_t(i64_limit / width) ||
        rows > std::size_t(i64_limit / (2 * width * 256)) ||
        rows - 1 > std::size_t(i64_limit - base))
      return Support::No("Host RoPE consecutive segment exceeds the kernel index range");
    for (std::size_t row = 1; row < rows; ++row)
      if (attrs.positions[row] != base + static_cast<int64_t>(row))
        return Support::No("Host RoPE requires consecutive positions for batches above four rows");
#endif
  }
  for (auto *view : {&a.query, &a.key, &a.cos_sin_cache})
    if (reinterpret_cast<std::uintptr_t>(view->data()) % 32)
      return Support::No("Ascend host RoPE requires 32-byte aligned data");
  int32_t current = -1;
  if (aclrtGetDevice(&current) != ACL_SUCCESS || current < 0 || std::size_t(current) != ctx.device.index())
    return Support::No("Ascend host RoPE requires the owning device");
  return Support::Yes();
}

class Plan final : public sdk::Implementation<Contract> {
  using Launch = decltype(&aclrtlaunch_infini_rope_bf16_inline_positions);
#ifdef INFINIOPS_ASCEND_ROPE_CANN91_PREVIEW
  ascend::cann91::Binding binding_;
  Launch inline_;
#ifdef INFINIOPS_ASCEND_CONTIGUOUS_ROPE
  Launch consecutive_;
#endif
#else
  static constexpr Launch inline_ = &aclrtlaunch_infini_rope_bf16_inline_positions;
#ifdef INFINIOPS_ASCEND_CONTIGUOUS_ROPE
  static constexpr Launch consecutive_ = &aclrtlaunch_infini_rope_bf16_contiguous_positions;
#endif
#endif

 public:
#ifdef INFINIOPS_ASCEND_ROPE_CANN91_PREVIEW
  explicit Plan(const Context &ctx) : binding_(ascend::cann91::Binding::require(ctx)) {
    inline_ = ::infini::ops::ascend::cann91::resolve<Launch>(
        "libinfiniops_ascend_packed_rope.so", INFINIOPS_PACKED_ROPE_SHA256,
        "aclrtlaunch_infini_rope_bf16_inline_positions", ctx.stream);
#ifdef INFINIOPS_ASCEND_CONTIGUOUS_ROPE
    consecutive_ = ::infini::ops::ascend::cann91::resolve<decltype(&aclrtlaunch_infini_rope_bf16_contiguous_positions)>(
        "libinfiniops_ascend_packed_rope.so", INFINIOPS_PACKED_ROPE_SHA256,
        "aclrtlaunch_infini_rope_bf16_contiguous_positions", ctx.stream);
#endif
  }
#endif
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) override {
    if (auto support = ::supports(ctx, a, attrs); !support) throw std::invalid_argument(support.reason);
#ifdef INFINIOPS_ASCEND_ROPE_CANN91_PREVIEW
    binding_.validate(ctx);
#endif
    const auto qheads = a.query.size(1) / width;
    const auto kheads = a.key.size(1) / width;
    const auto blocks = uint32_t(std::min<std::size_t>(32, attrs.positions.size() * (qheads + kheads)));
    int64_t positions[inline_slots]{};
    auto launch = inline_;
    if (attrs.positions.size() <= inline_slots) {
      std::copy(attrs.positions.begin(), attrs.positions.end(), positions);
    } else {
#ifdef INFINIOPS_ASCEND_CONTIGUOUS_ROPE
      launch = consecutive_;
      positions[0] = attrs.positions.front();
#else
      throw std::logic_error("Unqualified Ascend consecutive RoPE launch");
#endif
    }
    const auto status = launch(blocks,
        static_cast<aclrtStream>(ctx.stream), const_cast<void *>(a.query.data()),
        const_cast<void *>(a.key.data()), const_cast<void *>(a.cos_sin_cache.data()),
        attrs.positions.size(), qheads, kheads, a.cos_sin_cache.size(0),
        positions[0], positions[1], positions[2], positions[3]);
    if (status != ACL_SUCCESS) throw std::runtime_error("Ascend host RoPE launch failed: " + std::to_string(status));
  }
};

struct ascend_rope_host_positions final {
  static void publish(sdk::Registry &registry);
};

void ascend_rope_host_positions::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_ASCEND_ROPE_CANN91_PREVIEW
  const auto id = std::string("pilot.ascend.cann91.bf16_neox.host:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &ctx, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<Plan>(ctx);
      }, device});
#else
  const auto id = std::string("ascend.rope.bf16.inline_positions.v1:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &, const Contract::Args &, const Contract::Attrs &) { return std::make_unique<Plan>(); }, device});
#endif
  registry.set_default<Contract>(device, id);
}
}

INFINIOPS_IMPLEMENTATION(GROUP, ascend_rope_host_positions)
