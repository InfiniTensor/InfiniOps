#include "qualification.h"

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "dispatcher.h"
#include "native/cuda/ops/rotary_embedding/kernel.cuh"
#include "../common/device_qualification.h"
#include "../../../common/cuda_style/rotary_embedding/packed_geometry.h"
#include "submission.h"

#include <type_traits>

namespace infini::ops::hygon {
namespace {
constexpr auto device = Device::Type::kHygon;
using Backend = Runtime<device>;
using FloatingTypes = ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>;
} // namespace

void submit_rotary_embedding(
    void *stream, const cuda_style::RotaryGeometry &geometry, DataType query_type,
    DataType cache_type, const std::int64_t *positions, void *query, void *key,
    const void *cache) {
  if (!geometry.token_count)
    return;
  const auto cuda_stream = static_cast<Backend::Stream>(stream);
  DispatchFunc<FloatingTypes, FloatingTypes>(
      {static_cast<std::int64_t>(query_type), static_cast<std::int64_t>(cache_type)},
      [&](auto tag) {
        using T = TypeMapType<device, ListGet<0>(tag)>;
        using Cache = TypeMapType<device, ListGet<1>(tag)>;
        const auto launch = [&](auto order) {
          RotaryEmbeddingKernel<device, T, Cache, decltype(order)::value>
              <<<static_cast<std::uint32_t>(geometry.token_count), 256, 0, cuda_stream>>>(
                  positions, static_cast<T *>(query), static_cast<T *>(key),
                  static_cast<const Cache *>(cache), geometry.cache_row_stride,
                  geometry.query.token_stride, geometry.key.token_stride,
                  geometry.query.head_stride, geometry.key.head_stride,
                  geometry.query.count, geometry.key.count, geometry.width,
                  geometry.offset, geometry.inverse);
        };
        if (geometry.is_neox)
          launch(std::true_type{});
        else
          launch(std::false_type{});
      },
      "CudaRotaryEmbedding::operator()");
}

namespace {
using Contract = contracts::RotaryEmbedding;

class RotaryPlan final : public sdk::Implementation<Contract> {
public:
  RotaryPlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : geometry_(cuda_style::packed_rotary_geometry(
            args.positions, args.query, args.key, args.cos_sin_cache, attrs.head_size,
            attrs.rope_dim_offset, attrs.is_neox, attrs.inverse)) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    submit_rotary_embedding(
        context.stream, geometry_, args.query.dtype(), args.cos_sin_cache.dtype(),
        static_cast<const std::int64_t *>(args.positions.data()), const_cast<void *>(args.query.data()),
        args.key ? const_cast<void *>(args.key->data()) : nullptr, args.cos_sin_cache.data());
  }

private:
  cuda_style::RotaryGeometry geometry_;
};

struct hygon_dtk_rotary_embedding final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_rotary_embedding::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.hygon.rotary_embedding.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        auto support = hygon::qualify_rotary_embedding(args);
        return support ? hygon::qualify_current_device<Backend>(context, "RotaryEmbedding")
                       : support;
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<RotaryPlan>(args, attrs);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace
} // namespace infini::ops::hygon

using hygon_dtk_rotary_embedding = ::infini::ops::hygon::hygon_dtk_rotary_embedding;
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_rotary_embedding)
