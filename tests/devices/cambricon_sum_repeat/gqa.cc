#include "device.h"
#include <infini/ops/contracts/sum.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Sum = contracts::Sum;

template <class Word> Word encode(float v) {
  std::uint32_t bits;
  std::memcpy(&bits, &v, sizeof(bits));
  if constexpr (sizeof(Word) == 2)
    return static_cast<Word>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
  else
    return bits;
}

template <class Word> float decode(Word x) {
  const auto bits = std::uint32_t(x) << (sizeof(Word) == 2 ? 16 : 0);
  float v;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

float gradient(std::size_t i, int lane) {
  // Scaled cancellation, ties on both sides of an even BF16 mantissa,
  // a nonzero fourth lane, and sparse signed low bits.
  constexpr float probes[][4] = {
      {1.f, -1.f, 0x1p-25f, 0x1p-25f}, {1.f, 0x1p-23f, -1.f, 0x1p-24f},
      {1.f, -1.f, 0x1p-9f, 0x1p-9f}, {1.f, 0x1p-8f, 0.f, 0.f},
      {0x1.02p0f, 0x1p-8f, 0.f, 0.f}, {-0.f, -0.f, -0.f, -0.f},
      {0.f, 0.f, 0.f, -0x1p-30f}, {0x1p-24f, 1.f, 0x1p-24f, -1.f}};
  const auto k = i % 97;
  if (k < sizeof(probes) / sizeof(probes[0])) return probes[k][lane] * 0x1p-15f;
  if ((i * 13 + lane * 11) % 31 != 0) return 0.f;
  return std::ldexp(float(int(i % 511) - 255), -28 - int(i % 32));
}

template <class Word> void run(Context ctx, std::size_t tokens, bool key) {
  constexpr auto dtype = sizeof(Word) == 2 ? DataType::kBFloat16 : DataType::kFloat32;
  const auto n = tokens * 128;
  const auto t = static_cast<std::int64_t>(tokens);
  const auto plane = t * 128;
  // Backward through attention returns V in [T,128] and K in [128,T] storage.
  const Tensor::Strides strides{16 * plane, 4 * plane, plane, key ? 1 : 128, key ? t : 1};
  const Sum::Attrs attrs{std::vector<std::int64_t>{2}, true};
  Buffer x((16 * n + 256) * sizeof(Word)), y((4 * n + 256) * sizeof(Word));
  auto bind = [&](std::size_t offset, Word *dst) {
    return Sum::Args{Tensor(static_cast<Word *>(x.data) + offset, {1, 4, 4, tokens, 128},
                            dtype, ctx.device, strides),
                     Tensor(dst, {1, 4, 1, tokens, 128}, dtype, ctx.device)};
  };
  auto *out = static_cast<Word *>(y.data);
  auto plan = functional::prepare_sum_args(ctx, bind(128, out + 128), attrs);
  require(plan.provider_id() == std::string("cambricon.cnnl.sum:") + Sum::hash, "GQA provider");
  Buffer work(plan.workspace_size_in_bytes());
  ctx.workspace = work.data;
  ctx.workspace_size_in_bytes = work.bytes;
  Queue other;
  for (std::size_t pass : {0, 1}) {
    const auto offset = 128 + pass, start = 128 - pass;
    if (pass) ctx.stream = other.value;
    std::vector<Word> input(16 * n + 256, 0xdead), output(4 * n + 256, 0xfeed);
    auto expected = output;
    for (std::size_t i = 0; i < 4 * n; ++i) {
      const auto j = i % n;
      const auto col = key ? j % 128 * tokens + j / 128 : j;
      float v[4];
      for (int lane = 0; lane < 4; ++lane) {
        const auto bits = encode<Word>(gradient(i + pass * 17, lane));
        input[offset + (i / n * 4 + lane) * n + col] = bits;
        v[lane] = decode(bits);
      }
      expected[start + i] = encode<Word>((v[0] + v[2]) + (v[1] + v[3]));
    }
    x.put(input);
    y.put(output);
    for (int delta : {0, 1})
      require(!plan.run_if_supported(ctx, bind(offset, static_cast<Word *>(x.data) + offset + delta),
                                     attrs), "GQA accepted overlapping output");
    plan.run(ctx, bind(offset, out + start));
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    require(x.get<Word>() == input, "GQA input overwritten");
    require(y.get<Word>() == expected, "GQA ordered sum or output guard mismatch");
  }
}
} // namespace

void check_gqa(infini::ops::Context ctx) {
  for (bool key : {false, true})
    for (std::size_t tokens : {316, 327, 330, 357}) {
      run<std::uint16_t>(ctx, tokens, key);
      run<std::uint32_t>(ctx, tokens, key);
    }
}
