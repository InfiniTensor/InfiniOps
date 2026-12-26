#include "../cambricon_common/device.h"
#include <infini/ops/contracts/argmax.h>

#include <cstdint>
#include <vector>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Contract = contracts::Argmax;

template <class Word>
void check_vocab(DataType dtype, Word infinity) {
  constexpr std::size_t n = 151936;
  constexpr Word sign = Word(1) << (sizeof(Word) * 8 - 1);
  const Device device(Device::Type::kCambricon, 0);
  Queue first, second;
  Context ctx(device);
  ctx.stream = first.value;
  Buffer a((n + 2) * sizeof(Word)), b(a.bytes), y(24), z(24);
  auto args = [&](Buffer &in, Buffer &out) {
    return Contract::Args{
        Tensor(static_cast<Word *>(in.data) + 1, {1, n}, dtype, device),
        Tensor(static_cast<int64_t *>(out.data) + 1, {1}, DataType::kInt64, device)};
  };
  const auto &registry = sdk::global_registry();
  require(!registry.can_prepare<Contract>(ctx, args(a, a), {-1, false}, {}),
          "overlap accepted");
  auto plan = registry.prepare<Contract>(ctx, args(a, y), {-1, false});
  require(plan.provider_id().find("pilot.cambricon.argmax.0:") == 0, "wrong provider");
  std::vector<Word> data(n + 2, sign | infinity);
  data.front() = data.back() = infinity + 1;
  auto run = [&](bool rebind, int64_t expected) {
    auto &in = rebind ? b : a;
    auto &out = rebind ? z : y;
    auto queue = rebind ? second.value : first.value;
    ctx.stream = queue;
    std::vector<int64_t> guards{23, -1, 42};
    in.put(data);
    out.put(guards);
    plan.run(ctx, args(in, out));
    check(cnrtQueueSync(queue));
    guards[1] = expected;
    require(guards == out.get<int64_t>(), "index or output guard changed");
    require(data == in.get<Word>(), "input changed");
  };
  auto *v = data.data() + 1;
  run(false, 0);
  v[16383] = sign | 2;
  v[n - 1] = sign | 1;
  run(true, n - 1);
  v[8191] = sign;
  v[8192] = 0;
  run(false, 8191);
  v[n - 2] = 1;
  run(true, n - 2);
  v[31] = infinity - 2;
  v[16384] = v[n - 1] = infinity - 1;
  run(false, 16384);
  v[12] = v[13] = infinity;
  run(true, 12);
  v[n - 2] = sign | (infinity + 1);
  v[n - 1] = infinity + 3;
  run(false, n - 2);
  v[16383] = infinity + 1;
  v[16384] = sign | (infinity + 5);
  run(true, 16383);
}
} // namespace

int main() {
  use_isolated_card();
  check_vocab<uint16_t>(DataType::kBFloat16, 0x7f80);
  check_vocab<uint16_t>(DataType::kFloat16, 0x7c00);
  check_vocab<uint32_t>(DataType::kFloat32, 0x7f800000);
}
