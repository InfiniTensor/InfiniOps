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

// Two live plans with equal counts but different ranks and opposite directions.
// Check each intermediate: a round trip alone can mask a stale descriptor.
void verify_chain(const Tensor::Shape &shape) {
  const Device dev(Device::Type::kCambricon, 0);
  std::size_t n = 1;
  for (auto d : shape) n *= d;
  constexpr std::size_t pad = 32;
  Buffer x((n + pad) * sizeof(Word)), y((n + pad) * sizeof(HalfWord)), z(x.bytes);
  Queue first, second;
  Context ctx(dev);
  ctx.stream = first.value;
  using Args = contracts::Cast::Args;
  auto fp = [&](Buffer &b, std::size_t off) {
    return Tensor(static_cast<Word *>(b.data) + off, shape, DataType::kFloat32, dev);
  };
  auto bf = [&](Buffer &b, std::size_t off) {
    return Tensor(static_cast<HalfWord *>(b.data) + off, {n}, DataType::kBFloat16, dev);
  };
  auto down = functional::prepare_cast_args(ctx, {fp(x, 0), bf(y, 0)});
  auto up = functional::prepare_cast_args(ctx, {bf(y, 0), fp(z, 0)});
  const auto id = std::string("cambricon.cnnl.cast:") + contracts::Cast::hash;
  require(down.provider_id() == id && up.provider_id() == id, "unexpected chain provider");
  require(!down.workspace_size_in_bytes() && !up.workspace_size_in_bytes(), "chain workspace");

  if (n) {
    auto reject = [&](const Args &bad) {
      try {
        up.run(ctx, bad);
      } catch (const std::invalid_argument &) {
        return;
      }
      throw std::runtime_error("accepted invalid widening rebind");
    };
    reject({fp(x, 0), bf(y, 0)});
    reject({bf(y, 0), Tensor(z.data, {n}, DataType::kFloat32, dev)});
    for (auto off : {0, 1}) {
      const Args overlap{bf(x, off), fp(x, 0)};
      require(!functional::can_prepare_cast(ctx, overlap), "accepted overlap");
      reject(overlap);
    }
    const auto same = fp(x, 0);
    require(bool(contracts::Cast::validate(ctx, {same, same}, {}, true)), "rejected exact alias");
  }

  for (std::size_t i : {0, 1, 2}) {
    ctx.stream = i == 1 ? second.value : first.value;
    const auto a = i, b = 3 * i, c = 5 * i;
    auto &src = i == 1 ? z : x;
    auto &dst = i == 1 ? x : z;
    std::vector<Word> input(n + pad, 0xdeadbeef), expected(n + pad, 0xfeedface);
    std::vector<HalfWord> middle(n + pad, 0x5aa5);
    for (std::size_t j = 0; j < n; ++j) {
      input[a + j] = sample(j, Word(71 * i));
      // Include all raw BF16 NaNs in the independent widening pass.
      const HalfWord bits = i == 2 ? HalfWord(j) : reference(input[a + j]);
      middle[b + j] = bits;
      expected[c + j] = (bits & 0x7fff) > 0x7f80 ? 0x7f800001 : Word(bits) << 16;
    }
    auto initial = middle;
    auto poison = expected;
    for (std::size_t j = 0; j < n; ++j) {
      if (i != 2) initial[b + j] ^= 0xffff;
      poison[c + j] = ~expected[c + j];
    }
    src.put(input);
    y.put(initial);
    dst.put(poison);
    if (i != 2) down.run(ctx, {fp(src, a), bf(y, b)});
    up.run(ctx, {bf(y, b), fp(dst, c)});
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    require(src.get<Word>() == input, "chain input changed");
    require(y.get<HalfWord>() == middle, "chain intermediate mismatch");
    require(dst.get<Word>() == expected, "chain output mismatch");
  }
  std::cout << "PASS chain n=" << n << " provider=" << id << std::endl;
}
} // namespace

int main() {
  try {
    cambricon_test::use_isolated_card();
    infini::rt::set_runtime_device_type(infini::rt::Device::Type::kCambricon);
    verify_chain({1, 0, 4096});
    verify_chain({1, 315, 4096});
    verify_chain({1, 315, 32, 128});
    verify_chain({1, 315, 8, 128});
    verify_chain({1, 32, 315, 315});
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
