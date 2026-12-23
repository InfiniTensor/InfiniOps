#include "../../../../providers/hygon/dtk/rotary_embedding/qualification.h"
#include "../../../../providers/common/cuda_style/rotary_embedding/packed_geometry.h"

#include <array>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::RotaryEmbedding;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

void require_rejection(const sdk::Registry &registry, const Context &ctx,
                       const Contract::Args &args, const Contract::Attrs &attrs,
                       const char *reason) {
  require(static_cast<bool>(Contract::validate(ctx, args, attrs, false)),
          "case must reach provider qualification");
  require(!registry.can_prepare<Contract>(ctx, args, attrs),
          "unsupported layout was reported available");
  try {
    registry.prepare<Contract>(ctx, args, attrs);
  } catch (const std::invalid_argument &error) {
    require(std::string(error.what()) == reason, "unexpected rejection reason");
    return;
  }
  throw std::runtime_error("unsupported layout reached native preparation");
}

class SubmissionProbe final : public sdk::Kernel<Contract> {
public:
  explicit SubmissionProbe(int &submitted) : submitted_(submitted) {}
  void execute(const Context &, const Contract::Args &,
               const Contract::Attrs &) override {
    ++submitted_;
  }

private:
  int &submitted_;
};
} // namespace

int main() {
  try {
    constexpr auto device_type = Device::Type::kHygon;
    const Device device(device_type, 3);
    const Context ctx(device);
    std::array<int64_t, 2> position_storage{};
    std::array<float, 8> query_storage{}, key_storage{};
    std::array<float, 16> cache_storage{};
    const Tensor cache(cache_storage.data(), {4, 4}, DataType::kFloat32, device);
    const Contract::Attrs attrs{4, true, 0, false};
    int prepared = 0, submitted = 0;
    sdk::Provider<Contract> provider{
        "test.hygon.rotary.native-domain", Contract::hash,
        [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
          return hygon::qualify_rotary_embedding(args);
        },
        [&](const Context &, const Contract::Args &, const Contract::Attrs &) {
          ++prepared;
          return std::make_unique<SubmissionProbe>(submitted);
        }};
    provider.device = device_type;
    sdk::Registry registry;
    registry.add<Contract>(std::move(provider));
    registry.set_default<Contract>(device_type, "test.hygon.rotary.native-domain");
    registry.freeze();

    const Contract::Args packed{
        Tensor(position_storage.data(), {2, 1}, DataType::kInt64, device, {1, 1}),
        Tensor(query_storage.data(), {2, 1, 4}, DataType::kFloat32, device),
        Tensor(key_storage.data(), {2, 1, 4}, DataType::kFloat32, device), cache};
    require(static_cast<bool>(registry.can_prepare<Contract>(ctx, packed, attrs)),
            "packed input is supported");
    auto plan = registry.prepare<Contract>(ctx, packed, attrs);
    plan.run(ctx, packed);

    const Contract::Args column{
        Tensor(position_storage.data(), {2, 1}, DataType::kInt64, device, {1, 13}),
        packed.query, packed.key, cache};
    const Contract::Args row{
        Tensor(position_storage.data(), {1, 2}, DataType::kInt64, device, {27, 1}),
        Tensor(query_storage.data(), {1, 2, 4}, DataType::kFloat32, device),
        Tensor(key_storage.data(), {1, 2, 4}, DataType::kFloat32, device), cache};
    for (const auto &args : {column, row}) {
      require(!args.positions.IsContiguous(), "pinned RT rejects unpacked singleton strides");
      require_rejection(registry, ctx, args, attrs,
                        "pinned packed rotary requires contiguous positions and cache columns");
    }

    Contract::Args empty{Tensor(nullptr, {0}, DataType::kInt64, device, {1}),
                         Tensor(nullptr, {0, 4}, DataType::kFloat32, device, {4, 1}),
                         Tensor(nullptr, {0, 4}, DataType::kFloat32, device, {4, 1}), cache};
    require_rejection(registry, ctx, empty, attrs,
                      "Hygon RoPE with a key requires nonempty positions");
    require(prepared == 1 && submitted == 1, "rejections did not enter preparation");
    empty.key.reset();
    require(static_cast<bool>(registry.can_prepare<Contract>(ctx, empty, attrs)),
            "keyless empty input is supported");
    registry.prepare<Contract>(ctx, empty, attrs).run(ctx, empty);
    require(prepared == 2 && submitted == 2, "accepted layouts reached execution");
    const Tensor padded_query(query_storage.data(), {2, 1, 2, 4}, DataType::kFloat32,
                              device, {12, 12, 5, 1});
    const Tensor flat_key(key_storage.data(), {2, 1, 4}, DataType::kFloat32,
                          device, {7, 7, 1});
    const auto geometry = cuda_style::packed_rotary_geometry(
        packed.positions, padded_query, flat_key, packed.cos_sin_cache, 4, 0, false, true);
    require(geometry.token_count == 2 && geometry.width == 4 && geometry.cache_row_stride == 4,
            "packed positions and cache must retain their launch dimensions");
    require(geometry.query.count == 2 && geometry.query.token_stride == 12 &&
                geometry.query.head_stride == 5,
            "explicit head geometry must preserve padded token and head strides");
    require(geometry.key.count == 1 && geometry.key.token_stride == 7 &&
                geometry.key.head_stride == 4 && !geometry.is_neox && geometry.inverse,
            "flattened keys and operation attributes must retain the pinned launch geometry");
    std::cout << "HYGON_ROTARY_CONSTRUCTOR_DOMAIN_PASSED\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
