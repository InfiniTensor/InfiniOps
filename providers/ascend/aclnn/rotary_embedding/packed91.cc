#include <cstring>
#include <infini/ops/contracts/rotary_embedding.h>
#include "aclrtlaunch_infini_checked_rope_bf16_single_round.h"
#include "../common/status.h"
#include "../../common/stream_binding.h"
#include "../../common/lazy_ascendc.h"
#include "packed_rope_pin.h"
#include "general91.h"

#include <algorithm>
#include <limits>
#include <vector>

namespace {
using namespace infini::ops;
using Contract = contracts::RotaryEmbedding;
using ascend::aclnn::check;
constexpr auto device = Device::Type::kAscend;
constexpr std::size_t width = 128; // Fixed vector width in checked_rope.cpp.

Support supports_packed(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) {
  if (!ascend::cann91::Binding::current(ctx).owner)
    return Support::No("AscendC RoPE requires an active 910B2C context and explicit stream");
  if (!a.key || !attrs.is_neox || attrs.inverse || attrs.rope_dim_offset || attrs.head_size != width ||
      a.query.dtype() != DataType::kBFloat16 || a.cos_sin_cache.dtype() != DataType::kBFloat16 ||
      a.cos_sin_cache.size(1) != width || !a.cos_sin_cache.IsContiguous() ||
      a.cos_sin_cache.size(0) > std::size_t(std::numeric_limits<int64_t>::max() / width))
    return Support::No("AscendC RoPE requires packed BF16 NeoX query and key with full head128");
  if (a.positions.ndim() != 1 || !a.positions.IsContiguous() || !a.positions.numel() ||
      a.positions.numel() > 8192 || a.query.ndim() != 2 || a.key->ndim() != 2 ||
      !a.query.IsContiguous() || !a.key->IsContiguous() ||
      a.query.size(1) > width * 256 || a.key->size(1) > width * 256)
    return Support::No("AscendC RoPE requires contiguous flattened rows within the packed kernel limits");
  for (const auto *view : {&a.query, &*a.key, &a.cos_sin_cache})
    if (reinterpret_cast<std::uintptr_t>(view->data()) % 32)
      return Support::No("AscendC RoPE requires 32-byte aligned vectors");
  if (reinterpret_cast<std::uintptr_t>(a.positions.data()) % alignof(int64_t))
    return Support::No("AscendC RoPE requires aligned int64 positions");
  return Support::Yes();
}

Support supports(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) {
  if (!ascend::cann91::Binding::current(ctx).owner)
    return Support::No("Ascend RoPE requires an active context and explicit stream");
  if (supports_packed(ctx, a, attrs)) return Support::Yes();
  return ascend::rope::supports(a);
}

class Plan final : public sdk::Implementation<Contract> {
 public:

 private:
  ascend::cann91::Binding binding_;
  using Launch = decltype(&aclrtlaunch_infini_checked_rope_bf16_single_round);
  Launch launch_;

 public:
  explicit Plan(const Context &ctx)
      : binding_(ascend::cann91::Binding::require(ctx)),
        launch_(::infini::ops::ascend::cann91::resolve<Launch>(
            "libinfiniops_ascend_packed_rope.so", INFINIOPS_PACKED_ROPE_SHA256,
            "aclrtlaunch_infini_checked_rope_bf16_single_round", ctx.stream)) {}

  bool capture_safe() const override { return false; }

  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) override {
    if (auto s = ::supports(ctx, a, attrs); !s) throw std::invalid_argument(s.reason);
    binding_.validate(ctx);
    const auto stream = static_cast<aclrtStream>(ctx.stream);
    const auto rows = a.positions.numel();
    if (!rows) return;
    const auto table_rows = a.cos_sin_cache.size(0);
    // Device positions can change between calls. Validate the live indices before
    // any in-place update. Host-position calls use the existing metadata provider.
    std::vector<int64_t> positions(rows);
    const auto bytes = rows * sizeof(int64_t);
    check(aclrtSynchronizeStream(stream), "wait for RoPE positions");
    check(aclrtMemcpy(positions.data(), bytes, a.positions.data(), bytes,
                      ACL_MEMCPY_DEVICE_TO_HOST), "validate RoPE positions");
    for (const auto index : positions)
      if (index < 0 || std::size_t(index) >= table_rows)
        throw std::invalid_argument("AscendC RoPE position outside packed cache");

    if (supports_packed(ctx, a, attrs))
      submit(ctx, a, launch_);
    else
      ascend::rope::Rotation(stream).execute(a, attrs);
  }

 private:
  static void submit(const Context &ctx, const Contract::Args &a, Launch launch_) {
    const auto stream = static_cast<aclrtStream>(ctx.stream);
    const auto rows = a.positions.numel();
    const auto table_rows = a.cos_sin_cache.size(0);
    const auto qheads = a.query.size(1) / width;
    const auto kheads = a.key->size(1) / width;
    const auto blocks = uint32_t(std::min<std::size_t>(32, rows * (qheads + kheads)));
    check(launch_(
              blocks, stream, const_cast<void *>(a.query.data()), const_cast<void *>(a.key->data()),
              const_cast<void *>(a.cos_sin_cache.data()), const_cast<void *>(a.positions.data()),
              rows, qheads, kheads, table_rows), "submit packed BF16 RoPE");
  }
};

struct ascend_ascendc_rope final {
  static void publish(sdk::Registry &registry);
};

void ascend_ascendc_rope::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.ascend.cann91.bf16_neox:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &ctx, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<Plan>(ctx);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_ascendc_rope)
