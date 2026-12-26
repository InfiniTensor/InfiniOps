#include "device.h"
#include <infini/ops/contracts/sum.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Word = std::uint16_t;
using Op = contracts::Sum;

float unpack(Word x) {
  const std::uint32_t bits = std::uint32_t(x) << 16;
  float v;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

Word pack(float v) {
  std::uint32_t bits;
  std::memcpy(&bits, &v, sizeof(v));
  return static_cast<Word>((bits + 0x7fffu + ((bits >> 16) & 1)) >> 16);
}

Word sample(std::size_t i, int j) {
  constexpr Word special[][4] = {
      {0x8000, 0x8000, 0x8000, 0x8000},  // no initial +0
      {0x4c00, 0xcc00, 0x3f80, 0},       // distinguishes (a+c)+(b+d) from a left fold
      {0x4380, 0xc380, 0x3f80, 0},       // no BF16 rounding of intermediate sums
      {0x3f80, 0x3b80, 0, 0}, {0x3f81, 0x3b80, 0, 0},
      {1, 1, 1, 1}, {0x80, 0x807f, 0, 0}, {0x7f7f, 0x7f7f, 0, 0},
      {0xff80, 1, 0xff80, 0}, {0x7f80, 0xff80, 0, 0}, {0x7fc1, 0, 0, 0}};
  const auto k = i % 31;
  if (k < sizeof(special) / sizeof(special[0])) return special[k][j];
  return pack(float(int((i * 47 + j * 19) % 253) - 126) / 32.f);
}

void run(Context ctx, int repeats, std::size_t tokens, bool keep, bool pitched = false) {
  const std::size_t width = repeats == 2 ? 256 : 128;
  const bool triples = repeats == 3;
  const std::size_t outer = triples ? tokens * 16 : 4;
  const std::size_t n = triples ? width : tokens * width;
  const std::size_t step = n + pitched;
  const std::size_t guard = keep ? 128 : 129;
  std::vector<Word> x(guard + outer * repeats * step + 128, 0xfedc);
  std::vector<Word> y(guard + outer * n + 128, 0xfeed);
  for (std::size_t i = 0; i < outer * n; ++i) {
    for (int j = 0; j < repeats; ++j)
      x[guard + (i / n * repeats + j) * step + i % n] = sample(i, j);
  }
  Buffer in(x.size() * 2), out(y.size() * 2);
  in.put(x);
  out.put(y);
  constexpr auto dtype = DataType::kBFloat16;
  Tensor::Shape shape = triples ? Tensor::Shape{1, tokens, 16, 3, width}
                                : Tensor::Shape{1, 4, std::size_t(repeats), tokens, width};
  const int axis = triples ? 3 : 2;
  Tensor::Shape reduced;
  Tensor::Strides strides(shape.size());
  std::int64_t pitch = 1;
  for (int d = 4; d >= 0; --d) {
    if (d == axis && pitched) ++pitch;
    strides[d] = pitch;
    pitch *= shape[d];
  }
  for (int d = 0; d < 5; ++d)
    if (d != axis || keep) reduced.push_back(d == axis ? 1 : shape[d]);
  Tensor input(static_cast<Word *>(in.data) + guard, shape, dtype, ctx.device, strides);
  Tensor output(static_cast<Word *>(out.data) + guard, reduced, dtype, ctx.device);
  const Op::Attrs attrs{std::vector<std::int64_t>{keep ? axis : axis - 5}, keep};
  auto plan = functional::prepare_sum(ctx, input, output, attrs);
  require(plan.provider_id() == "cambricon.cnnl.sum:" + std::string(Op::hash), "unexpected Sum provider");
  Buffer work(plan.workspace_size_in_bytes());
  ctx.workspace = work.data;
  ctx.workspace_size_in_bytes = work.bytes;
  plan.run(ctx, {input, output});
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  require(in.get<Word>() == x, "modified input");
  const auto got = out.get<Word>();
  for (std::size_t pos = 0; pos < got.size(); ++pos) {
    if (pos < guard || pos >= guard + outer * n) {
      require(got[pos] == y[pos], "overwritten guard");
      continue;
    }
    const auto i = pos - guard;
    const float a = unpack(sample(i, 0)), b = unpack(sample(i, 1));
    const float left = repeats == 2 ? a : a + unpack(sample(i, 2));
    const float right = repeats == 4 ? b + unpack(sample(i, 3)) : b;
    const float ref = left + right;
    require(std::isnan(ref) ? std::isnan(unpack(got[pos])) : got[pos] == pack(ref), "Sum mismatch");
  }
}
} // namespace

void check_gqa(infini::ops::Context ctx);

int main() try {
  use_isolated_card();
  const Device d(Device::Type::kCambricon, 0);
  infini::rt::set_runtime_device_type(d.type());
  Queue q;
  Context ctx(d);
  ctx.stream = q.value;
  check_gqa(ctx);
  for (int repeats : {2, 4}) {
    for (std::size_t t : {15, 16, 255, 256, 257, 316, 327, 330, 362, 407, 511, 512, 513}) {
      run(ctx, repeats, t, true);
      run(ctx, repeats, t, false);
    }
    run(ctx, repeats, 327, false, true);
  }
  for (std::size_t t : {127, 128, 136, 143, 159, 160, 161, 192, 224, 249, 262, 264, 265}) {
    run(ctx, 3, t, true);
    run(ctx, 3, t, false);
  }
  run(ctx, 3, 249, false, true);
  std::cout << "Cambricon repeated head Sum passed\n";
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
