#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/reshape_and_cache_flash/kernel.cuh"
#include "submission.h"

#include <algorithm>

namespace infini::ops::metax {
namespace {
constexpr auto device = Device::Type::kMetax;
using Backend = Runtime<device>;
} // namespace

void submit_cache_write(void *stream, const cuda_style::KvWriteGeometry &layout,
                        const void *key, const void *value, const std::int64_t *slots,
                        void *key_cache, void *value_cache) {
  if (!layout.tokens)
    return;
  constexpr auto max_block = BackendMaxBlockSize<Backend>::value;
  const auto block = std::min(RuntimeUtils<device>::GetOptimalBlockSize(), max_block);
  const dim3 grid(static_cast<unsigned>(layout.heads), static_cast<unsigned>(layout.tokens));
  const auto cuda_stream = static_cast<Backend::Stream>(stream);
  using Storage = ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>;
  DispatchFunc<Storage, SupportedCudaBlockSizesType<max_block>>(
      {static_cast<std::int64_t>(layout.dtype), block},
      [&](auto tag) {
        using T = TypeMapType<device, ListGet<0>(tag)>;
        constexpr auto threads = ListGet<1>(tag);
        ReshapeAndCacheFlashKernel<T, threads><<<grid, threads, 0, cuda_stream>>>(
            static_cast<T *>(key_cache), static_cast<T *>(value_cache),
            static_cast<const T *>(key), static_cast<const T *>(value), slots, layout.width,
            layout.block, layout.key_token, layout.value_token, layout.key_head,
            layout.value_head, layout.key_cache_block, layout.value_cache_block,
            layout.key_cache_head, layout.value_cache_head, layout.key_cache_page,
            layout.value_cache_page);
      },
      "CudaReshapeAndCacheFlash::operator()");
}

namespace {
using Contract = contracts::ReshapeAndCacheFlash;

class CacheWritePlan final : public sdk::Implementation<Contract> {
public:
  explicit CacheWritePlan(const Contract::Args &args)
      : layout_(cuda_style::kv_write_geometry(args)) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    submit_cache_write(context.stream, layout_, args.key.data(), args.value.data(),
                       static_cast<const std::int64_t *>(args.slot_mapping.data()),
                       const_cast<void *>(args.key_cache.data()),
                       const_cast<void *>(args.value_cache.data()));
  }

private:
  const cuda_style::KvWriteGeometry layout_;
};

struct metax_maca_reshape_and_cache_flash final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_reshape_and_cache_flash::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.metax.reshape_and_cache_flash.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        if (!cuda_style::bounded_kv_write_grid(args))
          return Support::No("MetaX cache writes exceed the launch grid dimensions");
        int current = -1;
        if (context.device.type() != device || Backend::GetDevice(&current) != Backend::kSuccess ||
            current != context.device.index())
          return Support::No("MetaX cache writes require their owning device");
        if (!cuda_style::packed_kv_write_layout(args))
          return Support::No("MetaX cache writes require contiguous head and slot coordinates");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<CacheWritePlan>(args);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace
} // namespace infini::ops::metax

using metax_maca_reshape_and_cache_flash = ::infini::ops::metax::metax_maca_reshape_and_cache_flash;
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_reshape_and_cache_flash)
