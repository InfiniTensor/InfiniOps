#include <infini/ops/contracts/rotary_embedding.h>

#include "../../../common/cuda_style/rotary_embedding/packed_geometry.h"
#include "submission.h"
#include "torch/metax/c10.h"
#include "torch/tensor_.h"

#include <limits>

namespace infini::ops::metax {
namespace {
void apply_rotary(const at::Tensor &data, const at::Tensor &positions, const at::Tensor &cache,
                  const cuda_style::RotaryGeometry &geometry, const cuda_style::RotaryHeads &heads,
                  std::int64_t head_size) {
  const auto tokens = positions.numel();
  const auto width = static_cast<std::int64_t>(geometry.width);
  const auto offset = static_cast<std::int64_t>(geometry.offset);
  const auto half = width / 2;
  const auto view = data.as_strided({tokens, static_cast<std::int64_t>(heads.count), head_size},
                                    {heads.token_stride, heads.head_stride, 1});
  const auto rows = cache.index_select(0, positions.reshape({-1}));
  const auto cos = rows.slice(1, 0, half).unsqueeze(1).to(at::kFloat);
  auto sin = rows.slice(1, half, width).unsqueeze(1).to(at::kFloat);
  if (geometry.inverse)
    sin = -sin;

  const auto rotary = view.slice(2, offset, offset + width);
  if (geometry.is_neox) {
    const auto x = rotary.slice(2, 0, half).to(at::kFloat).clone();
    const auto y = rotary.slice(2, half, width).to(at::kFloat).clone();
    rotary.slice(2, 0, half).copy_(x * cos - y * sin);
    rotary.slice(2, half, width).copy_(y * cos + x * sin);
  } else {
    const auto x = rotary.slice(2, 0, width, 2).to(at::kFloat).clone();
    const auto y = rotary.slice(2, 1, width, 2).to(at::kFloat).clone();
    rotary.slice(2, 0, width, 2).copy_(x * cos - y * sin);
    rotary.slice(2, 1, width, 2).copy_(y * cos + x * sin);
  }
}
} // namespace

template <Device::Type DeviceType>
void submit_aten_rotary(int ordinal, const cuda_style::RotaryGeometry &geometry,
                        std::int64_t head_size, AtenRotaryView positions,
                        AtenRotaryView query, std::optional<AtenRotaryView> key,
                        AtenRotaryView cache) {
  if (!geometry.token_count)
    return;
  const auto view = [ordinal](AtenRotaryView tensor) {
    return ToAtenTensor<DeviceType>(const_cast<void *>(tensor.data), tensor.shape,
                                    tensor.strides, tensor.dtype, ordinal);
  };
  const auto at_positions = view(positions);
  const auto at_query = view(query);
  const auto at_cache = view(cache);
  apply_rotary(at_query, at_positions, at_cache, geometry, geometry.query, head_size);
  if (key)
    apply_rotary(view(*key), at_positions, at_cache, geometry, geometry.key, head_size);
}

template void submit_aten_rotary<Device::Type::kCpu>(
    int, const cuda_style::RotaryGeometry &, std::int64_t, AtenRotaryView, AtenRotaryView,
    std::optional<AtenRotaryView>, AtenRotaryView);
template void submit_aten_rotary<Device::Type::kMetax>(
    int, const cuda_style::RotaryGeometry &, std::int64_t, AtenRotaryView, AtenRotaryView,
    std::optional<AtenRotaryView>, AtenRotaryView);

namespace {
using Contract = contracts::RotaryEmbedding;

template <Device::Type DeviceType> class AtenRotaryPlan final : public sdk::Implementation<Contract> {
public:
  AtenRotaryPlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : geometry_(cuda_style::packed_rotary_geometry(
            args.positions, args.query, args.key, args.cos_sin_cache, attrs.head_size,
            attrs.rope_dim_offset, attrs.is_neox, attrs.inverse)) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    const auto ordinal = context.device.index();
    const auto view = [](const Tensor &tensor) -> AtenRotaryView {
      return {tensor.data(), tensor.shape(), tensor.strides(), tensor.dtype()};
    };
    const auto submit = [&] {
      std::optional<AtenRotaryView> key;
      if (args.key)
        key.emplace(view(*args.key));
      submit_aten_rotary<DeviceType>(ordinal, geometry_, attrs.head_size, view(args.positions),
                                    view(args.query), key, view(args.cos_sin_cache));
    };
    if constexpr (DeviceType == Device::Type::kMetax) {
      const typename C10<DeviceType>::StreamGuard guard{
          C10<DeviceType>::GetStreamFromExternal(context.stream, ordinal)};
      submit();
    } else {
      submit();
    }
  }

private:
  const cuda_style::RotaryGeometry geometry_;
};

Support qualify(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
  if (!args.positions.IsContiguous() || args.cos_sin_cache.stride(1) != 1)
    return Support::No("ATen RotaryEmbedding requires contiguous positions and cache columns");
  const auto contiguous_heads = [&](const Tensor &tensor) {
    if (tensor.stride(-1) != 1)
      return false;
    if (args.positions.ndim() == 1)
      return true;
    const auto stride = static_cast<Tensor::Size>(tensor.stride(1));
    const auto length = args.positions.size(1);
    return (!stride || length <= std::numeric_limits<Tensor::Size>::max() / stride) &&
           static_cast<Tensor::Size>(tensor.stride(0)) == length * stride;
  };
  if (!contiguous_heads(args.query) || (args.key && !contiguous_heads(*args.key)))
    return Support::No("ATen RotaryEmbedding requires contiguous head coordinates and uniform token strides");
  if (context.device.type() == Device::Type::kCpu && (context.device.index() != 0 || context.stream))
    return Support::No("ATen CPU execution requires device zero and a null stream");
  return Support::Yes();
}

template <Device::Type DeviceType> void add_route(sdk::Registry &registry, const char *physical_id) {
  const auto id = std::string(physical_id) + ":" + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash, qualify,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<AtenRotaryPlan<DeviceType>>(args, attrs);
      },
      DeviceType});
  if constexpr (DeviceType == Device::Type::kCpu)
    registry.set_default<Contract>(DeviceType, id);
}

struct metax_maca_aten_rotary_embedding final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_aten_rotary_embedding::publish(sdk::Registry &registry) {
  add_route<Device::Type::kCpu>(registry, "cpu.aten.rotary_embedding");
  add_route<Device::Type::kMetax>(registry, "metax.aten.rotary_embedding");
}
} // namespace
} // namespace infini::ops::metax

using metax_maca_aten_rotary_embedding = ::infini::ops::metax::metax_maca_aten_rotary_embedding;
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_aten_rotary_embedding)
