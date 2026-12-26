// Standalone regression for the next PagedCausalDecode BANG provider.
#include "device.h"
#include <infini/ops/contracts/paged_causal_decode.h>

#include <algorithm>
#include <iostream>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Decode = contracts::PagedCausalDecode;
using Word = std::uint16_t;

void exercise(std::size_t heads, bool phbd) {
  const Device device(Device::Type::kCambricon, 0);
  constexpr auto bf = DataType::kBFloat16;
  constexpr auto i32 = DataType::kInt32;
  constexpr std::size_t page = 16 * 8 * 128;
  const auto elements = heads * 128;
  Buffer q((elements + 2) * 2), k((3 * page + 2) * 2), v(k.bytes), out(q.bytes);
  Buffer lengths(4), table(12);
  const Tensor::Strides strides = phbd ? Tensor::Strides{16384, 128, 2048, 1}
                                       : Tensor::Strides{16384, 1024, 128, 1};
  auto args = [&](int shift, Buffer &dst) -> Decode::Args {
    return {Tensor(static_cast<Word *>(q.data) + shift, {1, 1, heads, 128}, bf, device),
            Tensor(static_cast<Word *>(k.data) + shift, {3, 16, 8, 128}, bf, device, strides),
            Tensor(static_cast<Word *>(v.data) + shift, {3, 16, 8, 128}, bf, device, strides),
            Tensor(lengths.data, {1}, i32, device), Tensor(table.data, {1, 3}, i32, device),
            Tensor(static_cast<Word *>(dst.data) + shift, {1, 1, heads, 128}, bf, device)};
  };
  Queue first, second;
  Context ctx(device);
  ctx.stream = first.value;
  const auto &registry = sdk::global_registry();
  auto plan = registry.prepare<Decode>(ctx, args(0, out), {});
  require(plan.workspace_size_in_bytes() == 0, "unexpected workspace");
  for (int length : {0, 1, 16, 17, 32}) {
    for (int shift : {0, 1}) {
      std::vector<int> count{length}, ids{2, 0, -1};
      std::vector<Word> query(elements + 2, 0), keys(k.bytes / 2, 0);
      std::vector<Word> values(keys.size(), 0x7fc1), poison(query.size(), 0xdead);
      // A nonzero logit on just the final token selects that token exactly.
      // All dead values are NaN, including the physical gap between pages.
      for (std::size_t h = 0; h < heads; ++h) query[shift + h * 128] = 0x4300;
      for (int t = 0; t < length; ++t) {
        for (int g = 0; g < 8; ++g) {
          const auto row = shift + ids[t / 16] * page + (t % 16) * strides[1] + g * strides[2];
          if (t == length - 1) keys[row] = 0x4300;
          for (int d = 0; d < 128; ++d)
            values[row + d] = Word(0x3800 + 32 * t + 4 * g + d % 4);
        }
      }
      q.put(query);
      k.put(keys);
      v.put(values);
      lengths.put(count);
      table.put(ids);
      out.put(poison);
      ctx.stream = shift ? second.value : first.value;
      plan.run(ctx, args(shift, out));
      check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
      for (std::size_t h = 0; h < heads; ++h) {
        const auto group = h / (heads / 8);
        for (int d = 0; d < 128; ++d)
          poison[shift + h * 128 + d] = length ? Word(0x3800 + 32 * (length - 1) + 4 * group + d % 4) : 0;
      }
      require(out.get<Word>() == poison, "decode value or guard");
      require(q.get<Word>() == query && k.get<Word>() == keys && v.get<Word>() == values &&
              lengths.get<int>() == count && table.get<int>() == ids, "decode changed input");
    }
  }
  bool rejected = false;
  try {
    plan.run(ctx, args(0, q));
  } catch (const std::exception &) {
    rejected = true;
  }
  require(rejected, "accepted query/output alias");
}
} // namespace

int main() try {
  cambricon_test::use_isolated_card();
  for (auto heads : {16, 40})
    for (bool phbd : {false, true}) exercise(heads, phbd);
  std::cout << "BF16 paged decode regression passed\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
