#include "device.h"
#include <infini/ops/contracts/rotary_embedding.h>

#include <iostream>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Rope = contracts::RotaryEmbedding;
using Word = std::uint16_t;
constexpr auto bf16 = DataType::kBFloat16;
constexpr int seq = 67, width = 128, pitch = 192, offset = 13;

// A logical BSHD view over BHSD storage. Neither the padding nor the
// unrotated coordinates may be overwritten, even at the last token.
struct Heads {
  int count;
  std::vector<Word> input;
  Buffer buffer;

  explicit Heads(int heads)
      : count(heads), input(heads * seq * pitch + 3), buffer(input.size() * sizeof(Word)) {}

  Tensor view(Device device, int shift) {
    return Tensor(static_cast<Word *>(buffer.data) + shift, {1, seq, std::size_t(count), pitch},
                  bf16, device, {count * seq * pitch, pitch, seq * pitch, 1});
  }

  void reset(int seed) {
    for (std::size_t i = 0; i < input.size(); ++i)
      input[i] = 0x3f00 + (i * 37 + seed) % 251;
    buffer.put(input);
  }

  void verify(const std::vector<std::int64_t> &ids, bool neox, bool inverse, int shift) {
    auto expected = input;
    for (int h = 0; h < count; ++h) {
      for (int s = 0; s < seq; ++s) {
        if (!ids[s]) continue;
        const int start = shift + (h * seq + s) * pitch + offset;
        for (int i = 0; i < width / 2; ++i) {
          const int x = start + (neox ? i : 2 * i), y = x + (neox ? width / 2 : 1);
          expected[x] = input[y] ^ (inverse ? 0 : 0x8000);
          expected[y] = input[x] ^ (inverse ? 0x8000 : 0);
        }
      }
    }
    require(buffer.get<Word>() == expected, "wrong pair, phase, guard or head stride");
  }
};

void run(Device device, bool neox, bool inverse) {
  Queue first, second;
  Heads query(32), key(8), other_query(32), other_key(8);
  std::vector<std::int64_t> ids(seq);
  std::vector<Word> cache(2 * width + 7, 0x4040);
  // Identity and quarter turn, with a non-contiguous packed cache.
  for (int i = 0; i < width; ++i) {
    cache[i] = i < width / 2 ? 0x3f80 : 0;
    cache[width + 7 + i] = i < width / 2 ? 0 : 0x3f80;
  }
  Buffer positions(seq * sizeof(std::int64_t)), table(cache.size() * sizeof(Word));
  table.put(cache);
  auto args = [&](Heads &q, Heads &k, int shift) {
    return Rope::Args{Tensor(positions.data, {1, seq}, DataType::kInt64, device),
                      q.view(device, shift), k.view(device, shift),
                      Tensor(table.data, {2, width}, bf16, device, {width + 7, 1})};
  };
  Context ctx(device);
  ctx.stream = first.value;
  auto plan = sdk::global_registry().prepare<Rope>(
      ctx, args(query, key, 0), {pitch, neox, offset, inverse});
  for (int shift : {0, 1}) {
    auto &q = shift ? other_query : query;
    auto &k = shift ? other_key : key;
    q.reset(11 + shift);
    k.reset(23 + shift);
    for (int i = 0; i < seq; ++i) ids[i] = (i + shift) % 2;
    positions.put(ids);
    ctx.stream = shift ? second.value : first.value;
    plan.call(ctx, args(q, k, shift));
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    require(positions.get<std::int64_t>() == ids && table.get<Word>() == cache,
            "modified read-only RoPE argument");
    q.verify(ids, neox, inverse, shift);
    k.verify(ids, neox, inverse, shift);
  }
}
} // namespace

int main() {
  use_isolated_card();
  Device device(Device::Type::kCambricon, 0);
  infini::rt::set_runtime_device_type(device.type());
  for (bool neox : {false, true})
    for (bool inverse : {false, true})
      run(device, neox, inverse);
  std::cout << "Cambricon packed RoPE passed\n";
}
