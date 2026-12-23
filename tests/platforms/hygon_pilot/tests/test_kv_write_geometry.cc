#include "../../../../providers/common/cuda_style/kv_write/geometry.h"

#include <array>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
struct Coordinates {
  unsigned x, y;
};
Coordinates blockIdx{}, threadIdx{};
}

#define __global__
#include "native/cuda/ops/reshape_and_cache_flash/kernel.cuh"
#undef __global__

namespace {
using namespace infini::ops;
using Contract = contracts::ReshapeAndCacheFlash;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

template <class Storage>
void simulate(const cuda_style::KvWriteGeometry &g, const Contract::Args &a) {
  constexpr unsigned block_size = 128;
  for (blockIdx.y = 0; blockIdx.y < g.tokens; ++blockIdx.y)
    for (blockIdx.x = 0; blockIdx.x < g.heads; ++blockIdx.x)
      for (threadIdx.x = 0; threadIdx.x < block_size; ++threadIdx.x)
        ReshapeAndCacheFlashKernel<Storage, block_size>(
            static_cast<Storage *>(const_cast<void *>(a.key_cache.data())),
            static_cast<Storage *>(const_cast<void *>(a.value_cache.data())),
            static_cast<const Storage *>(a.key.data()), static_cast<const Storage *>(a.value.data()),
            static_cast<const std::int64_t *>(a.slot_mapping.data()), g.width, g.block,
            g.key_token, g.value_token, g.key_head, g.value_head, g.key_cache_block,
            g.value_cache_block, g.key_cache_head, g.value_cache_head, g.key_cache_page,
            g.value_cache_page);
}
template <class Storage>
void check_geometry(DataType dtype, Storage key_base, Storage value_base, Storage guard) {
  const Device device(Device::Type::kHygon, 0);
  const Context context(device);
  std::vector<Storage> key(36), value(42), key_cache(58, guard), value_cache(75, guard);
  for (std::size_t i = 0; i < key.size(); ++i)
    key[i] = static_cast<Storage>(key_base + i);
  for (std::size_t i = 0; i < value.size(); ++i)
    value[i] = static_cast<Storage>(value_base + i);
  const auto original_key = key, original_value = value;
  std::array<std::int64_t, 4> slots{3, -1, 0, 99};
  const Contract::Args args{
      Tensor(key.data(), {3, 2, 3}, dtype, device, {13, 5, 1}),
      Tensor(value.data(), {3, 2, 3}, dtype, device, {16, 6, 1}),
      Tensor(slots.data(), {3}, DataType::kInt64, device),
      Tensor(key_cache.data(), {2, 2, 2, 3}, dtype, device, {31, 13, 5, 1}),
      Tensor(value_cache.data(), {2, 2, 2, 3}, dtype, device, {47, 19, 6, 1})};
  require(bool(Contract::validate(context, args, {}, true)), "padded cache write is legal");
  require(cuda_style::packed_kv_write_layout(args), "padded head axes stay contiguous");
  require(cuda_style::bounded_kv_write_grid(args), "small cache write fits the grid");
  const auto layout = cuda_style::kv_write_geometry(args);
  simulate<Storage>(layout, args);
  auto expected_key = std::vector<Storage>(key_cache.size(), guard);
  auto expected_value = std::vector<Storage>(value_cache.size(), guard);
  for (std::size_t h = 0; h < 2; ++h)
    for (std::size_t d = 0; d < 3; ++d) {
      expected_key[44 + h * 5 + d] = key[h * 5 + d];
      expected_key[h * 5 + d] = key[26 + h * 5 + d];
      expected_value[66 + h * 6 + d] = value[h * 6 + d];
      expected_value[h * 6 + d] = value[32 + h * 6 + d];
    }
  require(key_cache == expected_key && value_cache == expected_value,
          "only live mapped positions may change in the pitched caches");
  require(key == original_key && value == original_value &&
              slots == std::array<std::int64_t, 4>{3, -1, 0, 99},
          "the kernel preserves inputs and ignores slots beyond the bound view");

  slots = {-1, 2, -1, 99};
  simulate<Storage>(layout, args);
  for (std::size_t h = 0; h < 2; ++h)
    for (std::size_t d = 0; d < 3; ++d) {
      expected_key[31 + h * 5 + d] = key[13 + h * 5 + d];
      expected_value[47 + h * 6 + d] = value[16 + h * 6 + d];
    }
  require(key_cache == expected_key && value_cache == expected_value,
          "a reused layout rereads the current slot values");

  const auto with_slots = [&](Tensor::Size length, Tensor::Stride stride) {
    return Contract::Args{args.key, args.value,
        Tensor(nullptr, {length}, DataType::kInt64, device, {stride}),
        args.key_cache, args.value_cache};
  };
  const auto strided_slots = with_slots(3, 2);
  require(bool(Contract::validate(context, strided_slots, {}, false)),
          "common KV write contract accepts nonnegative slot strides");
  require(!cuda_style::packed_kv_write_layout(strided_slots),
          "CUDA-style launchers require contiguous slots");
  require(cuda_style::bounded_kv_write_grid(with_slots(65535, 1)),
          "last CUDA grid row is admitted");
  require(!cuda_style::bounded_kv_write_grid(with_slots(65536, 1)),
          "oversized grid is rejected");
}
} // namespace

int main() {
  check_geometry(DataType::kFloat32, 1.f, -42.f, -99.f);
  check_geometry<std::uint16_t>(DataType::kFloat16, 0x3c00, 0xbc00, 0x4000);
  check_geometry<std::uint16_t>(DataType::kBFloat16, 0x3f80, 0xbf80, 0x4000);
  std::cout << "HYGON_KV_WRITE_GEOMETRY_AND_PINNED_KERNEL_SIMULATION_PASSED\n";
}
