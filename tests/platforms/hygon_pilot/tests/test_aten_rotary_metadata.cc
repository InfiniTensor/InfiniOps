#include "../../../../providers/common/cuda_style/rotary_embedding/packed_geometry.h"
#include "../../../../providers/hygon/dtk/aten_rotary_embedding/qualification.h"

#include <iostream>
#include <stdexcept>

namespace {
using namespace infini::ops;
using Contract = contracts::RotaryEmbedding;

void require(bool test, const char *message) {
  if (!test)
    throw std::runtime_error(message);
}
} // namespace

int main() {
  const Device device(Device::Type::kHygon, 0);
  const Context context(device);
  const Tensor positions(nullptr, {2, 3}, DataType::kInt64, device);
  const Tensor cache(nullptr, {16, 4}, DataType::kFloat32, device, {8, 1});
  const Contract::Attrs attrs{8, false, 2, true};
  for (const auto dtype : {DataType::kFloat16, DataType::kBFloat16, DataType::kFloat32}) {
    const Tensor query(nullptr, {2, 3, 4, 8}, dtype, device, {144, 48, 12, 1});
    const Tensor key(nullptr, {2, 3, 16}, dtype, device, {60, 20, 1});
    const Contract::Args args{positions, query, key, cache};
    require(bool(Contract::validate(context, args, attrs, false)), "valid public rotary contract");
    require(bool(hygon::linked_torch::qualify_rotary_embedding(args)), "valid ATen token packing");
    const auto geometry = cuda_style::packed_rotary_geometry(
        positions, query, key, cache, attrs.head_size, attrs.rope_dim_offset, attrs.is_neox,
        attrs.inverse);
    require(geometry.token_count == 6 && geometry.width == 4 && geometry.offset == 2 &&
            !geometry.is_neox && geometry.inverse, "rotation mode or slice changed");
    require(geometry.query.count == 4 && geometry.query.token_stride == 48 &&
            geometry.query.head_stride == 12, "explicit query head packing changed");
    require(geometry.key.count == 2 && geometry.key.token_stride == 20 &&
            geometry.key.head_stride == 8, "flattened key head packing changed");

    const Tensor nonuniform_query(nullptr, {2, 3, 4, 8}, dtype, device, {145, 48, 12, 1});
    require(!hygon::linked_torch::qualify_rotary_embedding({positions, nonuniform_query, key, cache}),
            "unequal inter-batch stride must be rejected by the provider");
    const Tensor stepped_cache(nullptr, {16, 4}, dtype, device, {12, 2});
    require(!hygon::linked_torch::qualify_rotary_embedding({positions, query, key, stepped_cache}),
            "strided cache columns must be rejected by the provider");
    const Tensor wrong_positions(nullptr, {2, 3}, DataType::kInt32, device);
    require(!Contract::validate(context, {wrong_positions, query, key, cache}, attrs, false),
            "packed rotary must require int64 positions");
  }
  const Tensor single_batch(nullptr, {3}, DataType::kInt64, device);
  const Tensor flat_query(nullptr, {3, 16}, DataType::kFloat32, device);
  const Contract::Attrs neox{8, true, 0, false};
  require(bool(Contract::validate(context, {single_batch, flat_query, std::nullopt, cache},
                                  neox, false)), "NEOX forward without a key is valid");
  const auto geometry = cuda_style::packed_rotary_geometry(
      single_batch, flat_query, std::nullopt, cache, neox.head_size, neox.rope_dim_offset,
      neox.is_neox, neox.inverse);
  require(geometry.token_count == 3 && geometry.query.count == 2 && geometry.is_neox &&
          !geometry.inverse && geometry.offset == 0, "NEOX forward geometry changed");
  std::cout << "HYGON_ATEN_ROTARY_METADATA_PASSED\n";
}
