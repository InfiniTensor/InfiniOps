#include "qualification.h"
#include "submission.h"
#include "execution.h"
#include "../linked_torch/tensor_view.h"
#include "../../../common/cuda_style/rotary_embedding/packed_geometry.h"

namespace infini::ops::hygon::linked_torch {

void apply_packed_rotary(const at::Tensor &data, const at::Tensor &positions,
                         const at::Tensor &cache, const cuda_style::RotaryGeometry &geometry,
                         const cuda_style::RotaryHeads &heads, std::int64_t head_size) {
  const auto tokens = static_cast<int64_t>(geometry.token_count);
  const auto rot_dim = static_cast<int64_t>(geometry.width);
  const auto offset = static_cast<int64_t>(geometry.offset);
  const auto half = rot_dim / 2;
  const auto data_view = data.as_strided({tokens, static_cast<int64_t>(heads.count), head_size},
                                        {heads.token_stride, heads.head_stride, 1});
  const auto rows = cache.index_select(0, positions.reshape({-1}));
  const auto cos = rows.slice(1, 0, half).unsqueeze(1).to(at::kFloat);
  auto sin = rows.slice(1, half, rot_dim).unsqueeze(1).to(at::kFloat);
  if (geometry.inverse)
    sin = -sin;

  const auto rotary = data_view.slice(2, offset, offset + rot_dim);
  if (geometry.is_neox) {
    const auto x = rotary.slice(2, 0, half).to(at::kFloat).clone();
    const auto y = rotary.slice(2, half, rot_dim).to(at::kFloat).clone();
    rotary.slice(2, 0, half).copy_(x * cos - y * sin);
    rotary.slice(2, half, rot_dim).copy_(y * cos + x * sin);
  } else {
    const auto x = rotary.slice(2, 0, rot_dim, 2).to(at::kFloat).clone();
    const auto y = rotary.slice(2, 1, rot_dim, 2).to(at::kFloat).clone();
    rotary.slice(2, 0, rot_dim, 2).copy_(x * cos - y * sin);
    rotary.slice(2, 1, rot_dim, 2).copy_(y * cos + x * sin);
  }
}

} // namespace infini::ops::hygon::linked_torch

namespace {
using namespace infini::ops;
using Contract = contracts::RotaryEmbedding;
namespace torch_view = infini::ops::hygon::linked_torch;

class AtenRotaryPlan final : public sdk::Implementation<Contract> {
public:
  AtenRotaryPlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : geometry_(cuda_style::packed_rotary_geometry(
            args.positions, args.query, args.key, args.cos_sin_cache, attrs.head_size,
            attrs.rope_dim_offset, attrs.is_neox, attrs.inverse)) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    if (!geometry_.token_count)
      return;
    const c10::hip::HIPStreamGuard guard(torch_view::stream(context));
    torch_view::execute_packed_rotary_nonempty<false>(
        geometry_, attrs.head_size, args.key.has_value(),
        [&] { return torch_view::view(args.positions); },
        [&] { return torch_view::view(args.query); },
        [&] { return torch_view::view(args.cos_sin_cache); },
        [&] { return torch_view::view(*args.key); });
  }

private:
  cuda_style::RotaryGeometry geometry_;
};

struct hygon_dtk_aten_rotary_embedding final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_aten_rotary_embedding::publish(sdk::Registry &registry) {
  registry.add<Contract>({
      std::string("hygon.aten.rotary_embedding:") + Contract::hash, Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return torch_view::qualify_rotary_embedding(args);
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<AtenRotaryPlan>(args, attrs);
      }, Device::Type::kHygon});
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_aten_rotary_embedding)
