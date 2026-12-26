#include <infini/ops/contracts/reshape_and_cache_flash.h>
#include "../ascend_common/device_fixture.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using Cache = contracts::ReshapeAndCacheFlash;
using Word = std::uint16_t;
constexpr auto dtype = DataType::kBFloat16;
constexpr std::size_t row = 8 * 128, page = 256;

// Offsets and padding are in elements. Compare the complete storage, including
// both guard regions, to detect writes outside the one requested slot.
void exercise(Device device, Tensor::Stride pitch, Tensor::Stride gap) {
  Stream first, other;
  Context ctx(device), second(device);
  ctx.stream = first.value;
  second.stream = other.value;
  const auto &registry = sdk::global_registry();
  const auto stride = static_cast<Tensor::Stride>(row) + gap;
  const std::vector<Word> initial(2 * page * stride + 32, 0x55aa);
  std::vector<Word> key(row + 32), value(row + 32);
  const Word bits[] = {0, 0x8000, 0x7f80, 0xff80, 0x7fc5, 0x7f81, 1, 0x8001};
  for (std::size_t i = 0; i < key.size(); ++i) {
    key[i] = i % 16 < 8 ? bits[i % 8] : Word(i);
    value[i] = Word(~key[i]);
  }
  std::vector<std::int64_t> slot{std::numeric_limits<std::int64_t>::min()};
  Buffer<Word> k(first.value, key), v(first.value, value);
  Buffer<Word> kc(first.value, initial), vc(first.value, initial);
  Buffer<std::int64_t> slots(first.value, slot);
  auto view = [&](Buffer<Word> &buf, bool cache, std::size_t offset) {
    auto *ptr = static_cast<Word *>(buf.view(device, {1}, dtype).data()) + offset;
    if (cache)
      return Tensor(ptr, {2, page, 8, 128}, dtype, device,
                    {stride * Tensor::Stride(page), stride, 128, 1});
    return Tensor(ptr, {1, 8, 128}, dtype, device, {pitch, 128, 1});
  };
  Cache::Args original{view(k, false, 0), view(v, false, 0),
                       slots.view(device, {1}, DataType::kInt64),
                       view(kc, true, 0), view(vc, true, 0)};
  auto plan = registry.prepare<Cache>(ctx, original, {});
  require(!plan.capture_safe(), "padded or unqualified KV plan advertised capture");
  require(plan.workspace_size_in_bytes() == 0, "unexpected KV workspace");
  kc.compare(initial);
  vc.compare(initial);
  plan.run(ctx, original);
  check(rt::StreamSynchronize(first.value), "negative slot");
  kc.compare(initial);
  vc.compare(initial);
  slots.compare(slot);

  Buffer<Word> fresh_k(other.value, value), fresh_v(other.value, key);
  Buffer<Word> fresh_kc(other.value, initial), fresh_vc(other.value, initial);
  Buffer<std::int64_t> fresh_slots(other.value, slot);
  Cache::Args live{view(fresh_k, false, 1), view(fresh_v, false, 1),
                   fresh_slots.view(device, {1}, DataType::kInt64),
                   view(fresh_kc, true, 1), view(fresh_vc, true, 1)};
  auto alias = live;
  alias.value_cache.data() = alias.key_cache.data();
  require(!registry.can_prepare<Cache>(second, alias, {}), "cache alias accepted");
  require(!plan.run_if_supported(ctx, alias, {}), "rebound cache alias accepted");
  alias.value_cache.data() = live.value_cache.data();
  alias.key.data() = alias.key_cache.data();
  require(!plan.run_if_supported(ctx, alias, {}), "input/cache alias accepted");

  auto expected_k = initial, expected_v = initial;
  auto write = [&](auto &active, std::int64_t id) {
    std::vector<std::int64_t> update{id};
    check(rt::MemcpyAsync(live.slot_mapping.data(), update.data(), sizeof(id),
                          rt::kMemcpyHostToDevice, other.value), "update slot");
    active.run(second, live);
    check(rt::StreamSynchronize(other.value), "write cache");
    const auto dst = 1 + id * stride;
    std::copy_n(value.begin() + 1, row, expected_k.begin() + dst);
    std::copy_n(key.begin() + 1, row, expected_v.begin() + dst);
    fresh_kc.compare(expected_k);
    fresh_vc.compare(expected_v);
    fresh_slots.compare(update);
  };
  // CANN 9.1 binds plans to the preparing stream. Reprepare explicitly there.
  if (plan.provider_id().find("pilot.ascend.cann91.") == 0) {
    bool rejected = false;
    try {
      plan.run(second, live);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "bound plan accepted a foreign stream");
    auto rebound = registry.prepare<Cache>(second, original, {});
    write(rebound, 2 * page - 1);
    write(rebound, 0);
  } else {
    write(plan, 2 * page - 1);
    write(plan, 0);
  }
  fresh_k.compare(value);
  fresh_v.compare(key);
  k.compare(key);
  v.compare(value);
  kc.compare(initial);
  vc.compare(initial);
  slots.compare(slot);
  std::cout << "PASS " << plan.provider_id() << " pitch=" << pitch << " gap=" << gap << '\n';
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "pass device ordinal");
    auto device = select_device(std::stoi(argv[1]));
    exercise(device, 6144, 0);
    exercise(device, 7168, 7);
  } catch (const std::exception &error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return 1;
  }
}
