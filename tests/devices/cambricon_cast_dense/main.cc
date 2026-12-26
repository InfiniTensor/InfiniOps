#include "device.h"
#include <infini/ops/contracts/cast.h>

#include <algorithm>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Word = std::uint32_t;
using HalfWord = std::uint16_t;

Word sample(std::size_t i, Word seed) {
  constexpr Word edge[] = {
      0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x00800000, 0x7f7fffff, 0xff7fffff,
      0x7f800000, 0xff800000, 0x7f800001, 0xff800001, 0x7fc00000, 0xffffffff};
  if (i < std::size(edge)) return edge[i];
  i -= std::size(edge);
  // For every retained word, test just below, at, and just above the tie.
  if (i < 3 * 65536) return (Word(i) << 16) | (0x7fff + Word(i / 65536));
  return Word(i) * 2654435761u + Word(i >> 16) * 71u + seed;
}

HalfWord reference(Word bits) {
  // Match the MLU590 CNNL Cast encoding, including both signs of NaN.
  if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7f81;
  const Word high = bits >> 16, low = bits & 0xffff;
  const bool up = low > 0x8000 || (low == 0x8000 && (high & 1));
  return static_cast<HalfWord>(high + up);
}

// Bound host storage even for the full 1 GiB source.
template <typename T, typename Expected>
void transfer(Buffer &buffer, bool initialize, Expected expected) {
  const auto count = buffer.bytes / sizeof(T);
  std::vector<T> chunk(std::min<std::size_t>(1 << 20, count));
  for (std::size_t start = 0; start < count; start += chunk.size()) {
    const auto n = std::min(chunk.size(), count - start);
    auto *ptr = static_cast<T *>(buffer.data) + start;
    if (initialize) {
      for (std::size_t j = 0; j < n; ++j) chunk[j] = expected(start + j);
      check(cnrtMemcpy(ptr, chunk.data(), n * sizeof(T), cnrtMemcpyHostToDev));
    } else {
      check(cnrtMemcpy(chunk.data(), ptr, n * sizeof(T), cnrtMemcpyDevToHost));
      for (std::size_t j = 0; j < n; ++j)
        if (chunk[j] != expected(start + j))
          throw std::runtime_error("unexpected " + std::to_string(sizeof(T) * 8) +
                                   "-bit word at " + std::to_string(start + j));
    }
  }
}

void verify(const Tensor::Shape &shape) {
  const Device dev(Device::Type::kCambricon, 0);
  std::size_t n = 1;
  for (auto dim : shape) n *= dim;
  constexpr std::size_t padding = 512;
  Buffer x((n + padding) * sizeof(Word)), y((n + padding) * sizeof(HalfWord));
  Queue q, other;
  Context ctx(dev);
  ctx.stream = q.value;
  auto bind = [&](std::size_t a, std::size_t b) -> contracts::Cast::Args {
    return {Tensor(static_cast<Word *>(x.data) + a, shape, DataType::kFloat32, dev),
            Tensor(static_cast<HalfWord *>(y.data) + b, shape, DataType::kBFloat16, dev)};
  };
  auto args = bind(128, 256);
  auto plan = functional::prepare_cast_args(ctx, args);
  require(plan.workspace_size_in_bytes() == 0, "unexpected workspace");
  require(plan.provider_id() == std::string("cambricon.cnnl.cast:") + contracts::Cast::hash,
          "unexpected dense Cast provider");
  std::cout << "n=" << n << " provider=" << plan.provider_id() << std::endl;
  auto run = [&](Queue &queue, std::size_t a, std::size_t b) {
    auto input = [&](std::size_t j) -> Word {
      return j < a || j >= a + n ? 0xdeadbeef : sample(j - a, Word(a + b));
    };
    constexpr HalfWord sentinel = 0x55aa;
    transfer<Word>(x, true, input);
    transfer<HalfWord>(y, true, [=](std::size_t) { return sentinel; });
    ctx.stream = queue.value;
    plan.run(ctx, bind(a, b));
    check(cnrtQueueSync(queue.value));
    transfer<Word>(x, false, input);
    transfer<HalfWord>(y, false, [&](std::size_t j) {
      return j < b || j >= b + n ? sentinel : reference(input(j - b + a));
    });
    std::cout << "PASS offsets (bytes) " << a * 4 << ' ' << b * 2 << std::endl;
  };
  run(q, 128, 256);
  run(other, 1, 3);
  auto alias = Tensor(x.data, shape, DataType::kBFloat16, dev);
  require(!functional::can_prepare_cast(ctx, {bind(0, 0).input, alias}),
          "accepted mixed-dtype alias");
}
} // namespace

int main() {
  try {
    cambricon_test::use_isolated_card();
    infini::rt::set_runtime_device_type(infini::rt::Device::Type::kCambricon);
    verify({63});
    verify({64});
    verify({65});
    for (auto n : {4194303, 4194304, 4194305, 8388609})
      verify({static_cast<std::size_t>(n)});
    verify({1, 16, 4096, 4096});
    std::cout << "PASS dense Cast RNE, NaNs, guards and stream rebinding\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
