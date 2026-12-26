#include <infini/ops/contracts/silu_and_mul_staged.h>
#include "../ascend_common/device_fixture.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using Op = contracts::SiluAndMulStaged;
static_assert(Op::version == 2);
using Word = std::uint16_t;
using Words = std::vector<Word>;
constexpr auto bf = DataType::kBFloat16;
constexpr Word poison = 0x55aa;

Words packed(std::size_t rows, std::size_t width, std::size_t offset, unsigned seed) {
  Words data(3 * rows * width + 64, 0xa5a5);
  for (std::size_t i = 0; i < rows * width; ++i) {
    auto pos = offset + i + i / width * width;
    // Both permutations cover every BF16 encoding, including signaling NaNs.
    data[pos] = Word(i + seed);
    data[pos + width] = Word((i + seed) * 40503u + 1);
  }
  return data;
}

Words reference(const Context &ctx) {
  // Repack identical pairs into narrow rows on the same provider so that
  // Exp, signed zero and exceptional results follow its actual FP32 rules.
  const auto input = packed(256, 256, 0, 0);
  Buffer<Word> x(ctx.stream, input), y(ctx.stream, Words(65536, poison));
  Op::Args args{x.view(ctx.device, {256, 512}, bf), y.view(ctx.device, {256, 256}, bf)};
  sdk::global_registry().prepare<Op>(ctx, args, {}).run(ctx, args);
  auto result = y.read();
  x.compare(input);
  return result;
}

void exercise(const Context &a, const Context &b, const Words &ref,
              std::size_t rows, std::size_t width) {
  auto &reg = sdk::global_registry();
  auto n = rows * width;
  Words blank(n + 64, poison);
  auto input = packed(rows, width, 16, 0);
  Buffer<Word> x(a.stream, input), y(a.stream, blank);
  auto addr = [&](const Buffer<Word> &buf) {
    return static_cast<Word *>(buf.view(a.device, {1}, bf).data());
  };
  auto args = [&](Word *in, Word *out) {
    return Op::Args{Tensor(in, {rows, 2 * width}, bf, a.device),
                    Tensor(out, {rows, width}, bf, a.device)};
  };
  auto *p = addr(x) + 16, *q = addr(y) + 16;
  auto valid = args(p, q);
  auto plan = reg.prepare<Op>(a, valid, {});
  if (n) {
    require(plan.provider_id() == "ascend.ascendc.silu_and_mul_staged.v2", "provider");
    require(!plan.workspace_size_in_bytes(), "unexpected workspace");
    for (auto offset : {std::size_t(0), n, 2 * n - 16, 2 * n - 1})
      require(!plan.run_if_supported(a, args(p, p + offset), {}), "alias accepted");
    require(!plan.run_if_supported(a, args(p, p - 16), {}), "preceding alias accepted");
    require(!plan.run_if_supported(a, args(p + 1, q), {}), "misaligned input");
    require(!plan.run_if_supported(a, args(p, q + 1), {}), "misaligned output");
    require(!plan.run_if_supported(b, valid, {}), "wrong stream");
    check(rt::StreamSynchronize(b.stream), "second stream");
    x.compare(input);
    y.compare(blank);
  }
  auto verify = [&](const Words &out, unsigned seed, std::size_t start) {
    Words expected = blank;
    for (std::size_t i = 0; i < n; ++i) expected[start + i] = ref[Word(i + seed)];
    require(out == expected, "BF16 output or guard");
  };
  plan.run(a, valid);
  verify(y.read(), 0, 16);
  auto changed = packed(rows, width, 32, 31337);
  Buffer<Word> u(a.stream, changed), v(a.stream, blank);
  auto rebound = args(addr(u) + 32, addr(v) + 32);
  plan.run(a, rebound);
  verify(v.read(), 31337, 32);
  u.compare(changed);
  verify(y.read(), 0, 16);
  x.compare(input);

  // Rebind just one operand at a time and restore the original pair.
  plan.run(a, args(p, addr(v) + 32));
  verify(v.read(), 0, 32);
  plan.run(a, args(addr(u) + 32, q));
  verify(y.read(), 31337, 16);
  plan.run(a, valid);
  verify(y.read(), 0, 16);
  verify(v.read(), 0, 32);
  x.compare(input);
  u.compare(changed);

  // BF16(SiLU(0.5)) * 1.5 rounds to 0x3eee. A single rounding gives 0x3eef.
  for (std::size_t i = 0; i < n; ++i) {
    auto pos = i + i / width * width;
    changed[pos] = 0x3f00;
    changed[pos + width] = 0x3fc0;
  }
  Buffer<Word> s(b.stream, changed), t(b.stream, blank);
  auto other = args(addr(s), addr(t));
  reg.prepare<Op>(b, other, {}).run(b, other);
  std::fill_n(blank.begin(), n, 0x3eee);
  t.compare(blank);
  s.compare(changed);
  std::cout << "PASS " << rows << "x" << width << " " << plan.provider_id() << std::endl;
}

// Use this provider's FP32 result with unit multiplier as the pre-rounding
// reference. For these bounded inputs all products and intermediates are
// normal, so the host conversion only needs round-to-nearest-even.
Word round_normal(float x, DataType dtype) {
  std::uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  const auto exponent = (bits >> 23) & 255u;
  require(exponent > 112 && exponent < 142, "outside normal conversion domain");
  if (dtype == bf)
    return Word((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
  const auto magnitude = (bits & 0x7fffffffu) - (112u << 23);
  return Word(((bits >> 16) & 0x8000u) |
              ((magnitude + 0xfffu + ((magnitude >> 13) & 1u)) >> 13));
}

float expand_normal(Word x, DataType dtype) {
  std::uint32_t bits = std::uint32_t(x) << 16;
  if (dtype == DataType::kFloat16)
    bits = (bits & 0x80000000u) | ((std::uint32_t(x & 0x7fff) << 13) + (112u << 23));
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

void check_stages(const Context &ctx, DataType dtype) {
  constexpr std::size_t rows = 23, width = 3072, n = rows * width;
  auto &reg = sdk::global_registry();
  std::vector<float> unit(2 * n, 1.f);
  Words input(2 * n), expected(n + 16, poison);
  for (std::size_t i = 0; i < n; ++i) {
    auto pos = i + i / width * width;
    float gate = (0.5f + float(i % 192) / 128) * (i & 256 ? -1.f : 1.f);
    float value = (1.f + float((i / 192 + 17 * i) % 128) / 128) * (i & 512 ? -1.f : 1.f);
    input[pos] = round_normal(gate, dtype);
    input[pos + width] = round_normal(value, dtype);
    unit[pos] = expand_normal(input[pos], dtype);
  }
  Buffer<float> ref_x(ctx.stream, unit), ref_y(ctx.stream, std::vector<float>(n, -7.f));
  constexpr auto fp = DataType::kFloat32;
  Op::Args ref{ref_x.view(ctx.device, {rows, 2 * width}, fp),
               ref_y.view(ctx.device, {rows, width}, fp)};
  reg.prepare<Op>(ctx, ref, {}).run(ctx, ref);
  auto activation = ref_y.read();
  ref_x.compare(unit);
  std::size_t witnesses = 0;
  for (std::size_t i = 0; i < n; ++i) {
    auto value = expand_normal(input[i + i / width * width + width], dtype);
    auto rounded = expand_normal(round_normal(activation[i], dtype), dtype);
    expected[i] = round_normal(rounded * value, dtype);
    witnesses += expected[i] != round_normal(activation[i] * value, dtype);
  }
  require(witnesses > 0, "test fails to distinguish single rounding");
  Buffer<Word> x(ctx.stream, input), y(ctx.stream, Words(n + 16, poison));
  Op::Args args{x.view(ctx.device, {rows, 2 * width}, dtype),
                y.view(ctx.device, {rows, width}, dtype)};
  auto plan = reg.prepare<Op>(ctx, args, {});
  plan.run(ctx, args);
  y.compare(expected);
  x.compare(input);
  std::cout << "PASS 23x3072 " << (dtype == bf ? "BF16" : "FP16")
            << " single-rounding mismatches " << witnesses << std::endl;
}
} // namespace

int main() {
  try {
    auto device = select_device(0);
    Stream first, second;
    Context a(device), b(device);
    a.stream = first.value;
    b.stream = second.value;
    auto ref = reference(a);
    check_stages(a, bf);
    check_stages(b, DataType::kFloat16);
    exercise(a, b, ref, 0, 256);
    exercise(a, b, ref, 3, 0);
    for (unsigned width : {3072, 9728, 12288, 17408})
      for (unsigned rows : {1, 11, 23, 64}) exercise(a, b, ref, rows, width);
    for (unsigned rows = 10; rows <= 32; ++rows) {
      if (rows == 11 || rows == 23) continue;
      exercise(a, b, ref, rows, 17408);
      if (rows >= 19) exercise(a, b, ref, rows, 9728);
    }
    for (unsigned width : {9472, 9984, 17152, 17664}) exercise(a, b, ref, 23, width);
    for (unsigned rows : {2, 31, 32, 63, 65}) exercise(a, b, ref, rows, 2304);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
