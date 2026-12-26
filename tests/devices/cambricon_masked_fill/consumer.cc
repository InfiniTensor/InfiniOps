#include "device.h"
#include <infini/ops/contracts/masked_fill_scalar.h>

#include <algorithm>
#include <cstring>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Op = contracts::MaskedFillScalar;
using Word = std::uint32_t;
using Byte = unsigned char;
constexpr auto fp = DataType::kFloat32;
constexpr auto boolean = DataType::kBool;

void check_rows(Context &ctx, std::size_t rows, std::size_t width, bool expand,
                std::ptrdiff_t step, double value, bool prepare_alias) {
  constexpr std::size_t pad = 3;
  constexpr Word words[] = {0x7f800000u, 0xff800000u, 0x7f800001u, 0xffc12345u,
                            0x80000000u, 0u, 1u, 0x80000001u, 0x7f7fffffu, 0xff7fffffu};
  auto n = rows * width;
  std::vector<Word> input(n + 2 * pad);
  for (std::size_t i = 0; i < input.size(); ++i) input[i] = words[i % 10];
  std::vector<Byte> mask(rows * step + 2 * pad, 0xff);
  for (std::size_t i = 0; i < rows; ++i) mask[pad + i * step] = (i % 3 == 1 || i + 1 == rows) ? 1 : 0;
  Buffer x(input.size() * sizeof(Word)), y(x.bytes), m(mask.size());
  Tensor src(static_cast<Word *>(x.data) + pad, {rows, width}, fp, ctx.device);
  Tensor dst(static_cast<Word *>(y.data) + pad, {rows, width}, fp, ctx.device);
  Tensor flags(static_cast<Byte *>(m.data) + pad, {rows, expand ? width : 1}, boolean,
               ctx.device, {step, expand ? 0 : 1});
  auto plan = sdk::global_registry().prepare<Op>(ctx, {src, flags, prepare_alias ? src : dst}, {value});
  require(plan.provider_id() == "cambricon.cnnl.masked_fill_scalar:" + std::string(Op::hash),
          "wrong MaskedFill provider");
  Buffer workspace(plan.workspace_size_in_bytes());
  Context run = ctx;
  run.workspace = workspace.data;
  run.workspace_size_in_bytes = workspace.bytes;
  const float scalar = static_cast<float>(value);
  Word bits;
  std::memcpy(&bits, &scalar, sizeof(bits));
  for (bool alias : {prepare_alias, !prepare_alias}) {
    x.put(input);
    std::vector<Word> expected(input.size(), 0xdeadbeefu);
    y.put(expected);
    if (alias) expected = input;
    if (alias && rows > 2) mask[pad + 2 * step] = 0x80;
    m.put(mask);
    plan.run(run, {src, flags, alias ? src : dst});
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    for (std::size_t i = 0; i < n; ++i)
      expected[pad + i] = mask[pad + (i / width) * step] ? bits : input[pad + i];
    require((alias ? x : y).get<Word>() == expected, "output bits or guards differ");
    require(m.get<Byte>() == mask, "mask modified");
    if (!alias) require(x.get<Word>() == input, "disjoint input modified");
    for (std::size_t i = 0; i < rows; ++i) mask[pad + i * step] = !mask[pad + i * step];
  }
  std::cout << "PASS rows=" << rows << " width=" << width << " expanded=" << expand
            << " step=" << step << " value=" << value << " alias_first=" << prepare_alias
            << " workspace=" << workspace.bytes << std::endl;
}

// Tensor shape alone cannot distinguish a packed row mask from one
// reused across heads. The latter must preserve its zero outer stride.
void check_heads(Context &ctx, bool shared) {
  constexpr std::size_t heads = 8, rows = 17, width = 4096;
  std::vector<Word> input(heads * rows * width, 0xff812345u);
  std::vector<Byte> mask(shared ? rows : heads * rows);
  for (std::size_t i = 0; i < mask.size(); ++i) mask[i] = i % 2;
  Buffer x(input.size() * sizeof(Word)), m(mask.size());
  x.put(input);
  m.put(mask);
  Tensor src(x.data, {1, heads, rows, width}, fp, ctx.device);
  Tensor flags(m.data, {1, heads, rows, width}, boolean, ctx.device,
               {0, shared ? 0 : static_cast<std::ptrdiff_t>(rows), 1, 0});
  Op::Args args{src, flags, src};
  auto plan = sdk::global_registry().prepare<Op>(ctx, args, {});
  Buffer workspace(plan.workspace_size_in_bytes());
  Context run = ctx;
  run.workspace = workspace.data;
  run.workspace_size_in_bytes = workspace.bytes;
  plan.run(run, args);
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  for (std::size_t i = 0; i < input.size(); ++i)
    if (mask[(i / width) % mask.size()]) input[i] = 0;
  require(x.get<Word>() == input && m.get<Byte>() == mask, "head broadcast mismatch");
  std::cout << "PASS shared=" << shared << " workspace=" << workspace.bytes << std::endl;
}

void check_aliases(Context &ctx) {
  Buffer x(2 * 4096 * sizeof(Word) + sizeof(Word)), m(2);
  Tensor src(x.data, {2, 4096}, fp, ctx.device);
  Tensor partial(static_cast<Word *>(x.data) + 1, {2, 4096}, fp, ctx.device);
  Tensor flags(m.data, {2, 1}, boolean, ctx.device);
  Tensor overlap(x.data, {2, 1}, boolean, ctx.device);
  const auto &registry = sdk::global_registry();
  require(!registry.can_prepare<Op>(ctx, {src, flags, partial}, {}), "partial alias accepted");
  require(!registry.can_prepare<Op>(ctx, {src, overlap, src}, {}), "mask alias accepted");
  auto plan = registry.prepare<Op>(ctx, {src, flags, src}, {});
  bool rejected = false;
  try {
    plan.run(ctx, {src, overlap, src});
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "mask alias accepted when rebinding");
}
} // namespace

int main() try {
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Queue queue;
  Context ctx(Device(Device::Type::kCambricon, 0));
  ctx.stream = queue.value;
  check_aliases(ctx);
  check_heads(ctx, false);
  check_heads(ctx, true);
  for (auto rows : {1, 15, 16, 17, 31, 32, 33, 511, 512, 513, 4095, 4096, 4097}) {
    check_rows(ctx, rows, 4096, false, 1, 0.0, true);
    check_rows(ctx, rows, 4096, true, 1, 0.0, false);
  }
  check_rows(ctx, 33, 4096, false, 2, 0.0, true);
  check_rows(ctx, 33, 4096, false, 1, -0.0, false);
  check_rows(ctx, 33, 4096, false, 1, 3.5, true);
  for (auto width : {4095, 4097}) check_rows(ctx, 33, width, false, 1, 0.0, true);
  std::cout << "MaskedFill PASS\n";
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
