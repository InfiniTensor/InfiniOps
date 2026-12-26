#include <infini/ops/contracts/reshape_and_cache_flash.h>

#include "aclrtlaunch_reshape_and_cache_flash_strided.h"
#include "execution.h"
#ifdef INFINIOPS_ASCEND_KV_CANN91_PREVIEW
#include "../../common/stream_binding.h"
#include "../../common/lazy_ascendc.h"
#include "kv_scatter_pin.h"
#endif

#include <stdexcept>
#include <acl/acl.h>
#include <cstring>

namespace infini::ops::ascend::cache {
#ifdef INFINIOPS_ASCEND_ATB_KV
INFINIOPS_INTERNAL bool try_atb(const Context &context,
                               const contracts::ReshapeAndCacheFlash::Args &args);
#endif

#ifdef INFINIOPS_ASCEND_KV_CANN91_PREVIEW
using Launch = decltype(&aclrtlaunch_reshape_and_cache_flash_strided);
static void submit(Launch launch, const Geometry &g, void *stream, const void *key, const void *value,
                   const void *slots, void *key_cache, void *value_cache) {
#else
void submit(const Geometry &g, void *stream, const void *key, const void *value,
            const void *slots, void *key_cache, void *value_cache) {
  constexpr auto launch = &aclrtlaunch_reshape_and_cache_flash_strided;
#endif
  if (!g.tokens || !g.blocks)
    return;
  // Each core owns disjoint, 32-byte-aligned cache heads or slots and visits every token
  // in original order. Duplicate slots therefore preserve the serial last write.
  const auto slabs_disjoint = [&](auto block, auto page, auto head) {
    return head == static_cast<Tensor::Stride>(g.width) &&
           page == static_cast<Tensor::Stride>(g.width * g.heads) &&
           block == static_cast<Tensor::Stride>(g.page * g.width * g.heads);
  };
  const bool parallel = g.tokens > 1 && g.heads > 1 && (g.width * g.element_size) % 32 == 0 &&
      reinterpret_cast<uintptr_t>(key_cache) % 32 == 0 && reinterpret_cast<uintptr_t>(value_cache) % 32 == 0 &&
      slabs_disjoint(g.key_cache_block,g.key_cache_page,g.key_cache_head) &&
      slabs_disjoint(g.value_cache_block,g.value_cache_page,g.value_cache_head);
  const auto cores = parallel ? (g.tokens < g.heads ? std::min<std::size_t>(g.heads, 8)
                                               : std::min<std::size_t>(g.tokens, 32)) : 1;
  const auto status = launch(
      cores, static_cast<aclrtStream>(stream), const_cast<void *>(key), const_cast<void *>(value),
      const_cast<void *>(slots), key_cache, value_cache, g.tokens, g.heads, g.width, g.page,
      g.blocks, g.key_token, g.key_head, g.value_token, g.value_head, g.key_cache_block,
      g.key_cache_page, g.key_cache_head, g.value_cache_block, g.value_cache_page,
      g.value_cache_head, g.element_size);
  if (status != 0)
    throw std::runtime_error("AscendC paged KV launch failed with status " + std::to_string(status));
}
} // namespace infini::ops::ascend::cache

namespace {
using namespace infini::ops;
using Contract = contracts::ReshapeAndCacheFlash;
namespace cache = ascend::cache;
constexpr auto device = Device::Type::kAscend;

#ifdef INFINIOPS_ASCEND_KV_CANN91_PREVIEW
using ascend::cann91::Binding;
#endif

class CacheKernel final : public sdk::Implementation<Contract> {
public:

  CacheKernel(const Context &context, const Contract::Args &args)
      : geometry_(cache::prepare(args.key, args.value, args.slot_mapping,
                                 args.key_cache, args.value_cache)) {
#ifdef INFINIOPS_ASCEND_KV_CANN91_PREVIEW
    binding_ = Binding::require(context);
    launch_ = ::infini::ops::ascend::cann91::resolve<cache::Launch>(
        "libinfiniops_ascend_kv_scatter.so", INFINIOPS_KV_SCATTER_SHA256,
        "aclrtlaunch_reshape_and_cache_flash_strided", context.stream);
#else
    (void)context;
#endif
#if defined(INFINIOPS_ASCEND_KV_CAPTURE) && !defined(INFINIOPS_ASCEND_ATB_KV)
    const auto *soc = aclrtGetSocName();
    capture_qualified_ = soc && std::strcmp(soc, "Ascend910B2C") == 0 &&
        args.key.dtype() == DataType::kBFloat16 && args.slot_mapping.dtype() == DataType::kInt64 &&
        (geometry_.tokens > 0 && geometry_.tokens <= 8) && geometry_.heads == 8 &&
        geometry_.width == 128 && geometry_.page == 256 && geometry_.blocks > 0 &&
        (geometry_.key_token == 1024 || geometry_.key_token == 7168) &&
        (geometry_.value_token == 1024 || geometry_.value_token == 7168) && geometry_.key_head == 128 &&
        geometry_.value_head == 128 && args.key_cache.IsContiguous() && args.value_cache.IsContiguous();
#endif
  }

  bool capture_safe() const override { return capture_qualified_; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
#ifdef INFINIOPS_ASCEND_ATB_KV
    if (cache::try_atb(context, args))
      return;
#endif
#ifdef INFINIOPS_ASCEND_KV_CANN91_PREVIEW
    binding_.validate(context);
#endif
    cache::submit(
#ifdef INFINIOPS_ASCEND_KV_CANN91_PREVIEW
        launch_,
#endif
        geometry_, context.stream, args.key.data(), args.value.data(),
        args.slot_mapping.data(), const_cast<void *>(args.key_cache.data()),
        const_cast<void *>(args.value_cache.data()));
  }

private:
#ifdef INFINIOPS_ASCEND_KV_CANN91_PREVIEW
  Binding binding_;
  cache::Launch launch_;
#endif
  cache::Geometry geometry_;
  bool capture_qualified_ = false;
};

struct ascend_ascendc_cache final {
  static void publish(sdk::Registry &registry);
};

void ascend_ascendc_cache::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_ASCEND_KV_CANN91_PREVIEW
  const std::string id = std::string("pilot.ascend.cann91.reshape_and_cache_flash.0:") + Contract::hash;
#elif defined(INFINIOPS_ASCEND_ATB_KV)
  const std::string id = std::string("pilot.ascend.cann82.reshape_and_cache_flash.atb.1:") + Contract::hash;
#else
  const std::string id = std::string("pilot.ascend.cann82.reshape_and_cache_flash.0:") + Contract::hash;
#endif
  registry.add<Contract>(
      {id, Contract::hash,
       [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
         if (!context.stream)
           return Support::No("AscendC paged KV requires an explicit stream");
#ifdef INFINIOPS_ASCEND_KV_CANN91_PREVIEW
         if (!Binding::current(context).owner)
           return Support::No("CANN 9.1 KV needs an active Ascend910B2C context and stream");
#endif
         if (args.slot_mapping.stride(0) != 1 || args.key.stride(2) != 1 ||
             args.value.stride(2) != 1 || args.key_cache.stride(3) != 1 ||
             args.value_cache.stride(3) != 1 ||
             args.key_cache.HasBroadcastDim() || args.value_cache.HasBroadcastDim() ||
             !cache::supports_geometry(args.key, args.value, args.slot_mapping,
                                       args.key_cache, args.value_cache))
           return Support::No("provider rejected metadata");
         return Support::Yes();
       },
       [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
         return std::make_unique<CacheKernel>(context, args);
       }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_ascendc_cache)
