#include <infini/ops/contracts/rotary_embedding.h>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "dispatcher.h"
#include "native/cuda/ops/rotary_embedding/kernel.cuh"
#include "../../../common/cuda_style/rotary_embedding/domain.h"
#include "../../../common/cuda_style/rotary_embedding/packed_geometry.h"
#include "submission.h"
#include "../common/primary_handle.h"
#include "../stream_context.h"

#include <type_traits>

namespace infini::ops::metax {
namespace {
constexpr auto device = Device::Type::kMetax;
using Backend = Runtime<device>;
using FloatingTypes = ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>;

// A thread keeps the same phase across heads and across query/key. The
// half-width divides the block size, so the inner loop only advances heads.
constexpr unsigned threads = 256;
using Bf16 = TypeMapType<device, DataType::kBFloat16>;

template <unsigned Half>
__device__ __forceinline__ void rotate_heads(Bf16 *data, cuda_style::RotaryHeads layout,
                                             float cosine, float sine) {
  for (std::size_t head = threadIdx.x / Half; head < layout.count; head += threads / Half) {
    auto *pair = data + head * layout.head_stride + threadIdx.x % Half;
    const float x = Caster<device>::Cast<float>(pair[0]);
    const float y = Caster<device>::Cast<float>(pair[Half]);
    pair[0] = Caster<device>::Cast<Bf16>(x * cosine - y * sine);
    pair[Half] = Caster<device>::Cast<Bf16>(y * cosine + x * sine);
  }
}

template <unsigned Half>
__global__ void rotate_token(const std::int64_t *positions, Bf16 *query, Bf16 *key,
                             const Bf16 *table, cuda_style::RotaryGeometry g) {
  const std::size_t token = blockIdx.x;
  const auto *row = table + positions[token] * g.cache_row_stride;
  const unsigned lane = threadIdx.x % Half;
  const float cosine = Caster<device>::Cast<float>(row[lane]);
  const float sine = Caster<device>::Cast<float>(row[Half + lane]);
  rotate_heads<Half>(query + token * g.query.token_stride + g.offset,
                     g.query, cosine, g.inverse ? -sine : sine);
  if (key)
    rotate_heads<Half>(key + token * g.key.token_stride + g.offset,
                       g.key, cosine, g.inverse ? -sine : sine);
}
} // namespace

void submit_rotary_embedding(
    void *stream, const cuda_style::RotaryGeometry &geometry, DataType query_type,
    DataType cache_type, const std::int64_t *positions, void *query, void *key,
    const void *cache) {
  if (!geometry.token_count)
    return;
  const auto maca_stream = static_cast<Backend::Stream>(stream);
  DispatchFunc<FloatingTypes, FloatingTypes>(
      {static_cast<std::int64_t>(query_type), static_cast<std::int64_t>(cache_type)},
      [&](auto tag) {
        using T = TypeMapType<device, ListGet<0>(tag)>;
        using Cache = TypeMapType<device, ListGet<1>(tag)>;
        // Keep mixed caches on the pinned kernel to preserve their
        // original rounding for the inverse rotation.
        if constexpr (ListGet<0>(tag) == DataType::kBFloat16 &&
                      ListGet<1>(tag) == DataType::kBFloat16) {
          if (geometry.is_neox) {
            const auto tiled = [&](auto half_width) {
              constexpr unsigned half = decltype(half_width)::value;
              rotate_token<half><<<static_cast<unsigned>(geometry.token_count), threads, 0, maca_stream>>>(
                  positions, static_cast<T *>(query), static_cast<T *>(key),
                  static_cast<const Cache *>(cache), geometry);
            };
            switch (geometry.width) {
            case 64: return tiled(std::integral_constant<unsigned, 32>{});
            case 128: return tiled(std::integral_constant<unsigned, 64>{});
            case 256: return tiled(std::integral_constant<unsigned, 128>{});
            }
          }
        }
        const auto launch = [&](auto order) {
          RotaryEmbeddingKernel<device, T, Cache, decltype(order)::value>
              <<<static_cast<std::uint32_t>(geometry.token_count), 256, 0, maca_stream>>>(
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
  if (const auto error = mcPeekAtLastError(); error != mcSuccess)
    throw std::runtime_error(mcGetErrorString(error));
}

namespace {
using Contract = contracts::RotaryEmbedding;

class RotaryPlan final : public sdk::Implementation<Contract> {
public:
  RotaryPlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : geometry_(cuda_style::packed_rotary_geometry(
            args.positions, args.query, args.key, args.cos_sin_cache, attrs.head_size,
            attrs.rope_dim_offset, attrs.is_neox, attrs.inverse)) {
    if (!owner_.context)
      throw std::invalid_argument("MetaX RoPE requires an active context");
  }

  Support binding_support(const Context &) const override {
    if (!(current_context() == owner_))
      return Support::No("MetaX RoPE requires its preparing context");
    return Support::Yes();
  }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    submit_rotary_embedding(
        context.stream, geometry_, args.query.dtype(), args.cos_sin_cache.dtype(),
        static_cast<const std::int64_t *>(args.positions.data()), const_cast<void *>(args.query.data()),
        args.key ? const_cast<void *>(args.key->data()) : nullptr, args.cos_sin_cache.data());
  }

private:
  cuda_style::RotaryGeometry geometry_;
  const ContextIdentity owner_ = current_context();
};

struct metax_maca_rotary_embedding final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_rotary_embedding::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.metax.rotary_embedding.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        int current = -1;
        if (context.device.type() != device || Backend::GetDevice(&current) != Backend::kSuccess ||
            current != context.device.index())
          return Support::No("MetaX RoPE requires its owning device");
        if (context.stream && !owns_stream(context))
          return Support::No("MetaX RoPE requires a stream on the active context");
        return cuda_style::packed_rotary_domain(
            args.positions, args.query, args.key, args.cos_sin_cache);
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<RotaryPlan>(args, attrs);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace
} // namespace infini::ops::metax

using metax_maca_rotary_embedding = ::infini::ops::metax::metax_maca_rotary_embedding;
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_rotary_embedding)
