#include "qualification.h"

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "dispatcher.h"
#include "native/cuda/ops/rotary_embedding/kernel.cuh"
#include "../common/device_qualification.h"
#include "../../../common/cuda_style/rotary_embedding/packed_geometry.h"
#include "submission.h"

#include <stdexcept>
#include <type_traits>

// The DTK CUDA frontend cannot include HIP headers alongside CUDA headers.
extern "C" int hipStreamGetDevice(void *, int *);

namespace infini::ops::hygon {
namespace {
constexpr auto device = Device::Type::kHygon;
using Backend = Runtime<device>;
using FloatingTypes = ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>;

using Bf16 = TypeMapType<device, DataType::kBFloat16>;
constexpr unsigned threads = 256;

// Keep the phase in registers for two query heads and the corresponding
// key tile. Extra tiles run independently for long head lists.
template <unsigned Half>
__device__ __forceinline__ void rotate_tile(Bf16 *data, cuda_style::RotaryHeads layout,
                                            std::size_t offset, float c, float s) {
  constexpr unsigned step = threads / Half;
  const unsigned first = blockIdx.y * (2 * step) + threadIdx.x / Half;
  const auto start = std::size_t(blockIdx.x) * layout.token_stride + offset + threadIdx.x % Half;
#pragma unroll
  for (unsigned i = 0; i < 2; ++i) {
    const unsigned head = first + i * step;
    if (head < layout.count) {
      auto *p = data + start + head * layout.head_stride;
      const float x = Caster<device>::Cast<float>(p[0]);
      const float y = Caster<device>::Cast<float>(p[Half]);
      p[0] = Caster<device>::Cast<Bf16>(x * c - y * s);
      p[Half] = Caster<device>::Cast<Bf16>(y * c + x * s);
    }
  }
}

template <unsigned Half>
__global__ void rotate_packed(const std::int64_t *positions, Bf16 *query, Bf16 *key,
                              const Bf16 *table, cuda_style::RotaryGeometry g) {
  const auto *row = table + positions[blockIdx.x] * g.cache_row_stride;
  const unsigned lane = threadIdx.x % Half;
  const float c = Caster<device>::Cast<float>(row[lane]);
  const float sine = Caster<device>::Cast<float>(row[Half + lane]);
  const float s = g.inverse ? -sine : sine;
  rotate_tile<Half>(query, g.query, g.offset, c, s);
  if (key)
    rotate_tile<Half>(key, g.key, g.offset, c, s);
}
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
        if constexpr (ListGet<0>(tag) == DataType::kBFloat16 &&
                      ListGet<1>(tag) == DataType::kBFloat16) {
          // Small rotations are launch-bound. Keep the original kernel below
          // 64K query pairs. Bound all factors before multiplying.
          if (geometry.is_neox && geometry.query.count <= 65535 && geometry.width <= 256 &&
              geometry.token_count * geometry.query.count * geometry.width >= 131072) {
            const auto tiled = [&](auto half_width) {
              constexpr unsigned half = decltype(half_width)::value;
              constexpr unsigned heads = 2 * threads / half;
              const dim3 grid(geometry.token_count, (geometry.query.count + heads - 1) / heads);
              rotate_packed<half><<<grid, threads, 0, cuda_stream>>>(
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
  if (const auto error = cudaPeekAtLastError(); error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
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
        if (!support)
          return support;
        int owner = -1;
        if (context.stream && (hipStreamGetDevice(context.stream, &owner) != 0 ||
                               owner != context.device.index()))
          return Support::No("DTK packed RoPE requires a stream on the active device");
        return hygon::qualify_current_device<Backend>(context, "RotaryEmbedding");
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
