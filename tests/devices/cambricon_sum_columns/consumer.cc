#include "device.h"
#include <infini/ops/contracts/sum.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <utility>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Op = contracts::Sum;
using Word = std::uint32_t;

// A row gap forces the independent CNNL Copy + Reduce path with the
// same logical matrix. Compare raw words, including NaN and zero signs.
void compare(Context ctx, std::size_t rows, std::size_t cols, bool batched, bool keep) {
  constexpr Word guard = 0xdeda1122;
  constexpr auto dtype = DataType::kFloat32;
  const auto &reg = sdk::global_registry();
  Tensor::Shape shape{rows, cols}, result{cols};
  Tensor::Strides strides{static_cast<std::int64_t>(cols + 1), 1};
  if (batched) {
    shape = {1, rows, cols};
    strides = {static_cast<std::int64_t>(rows * (cols + 1)), strides[0], 1};
  }
  if (keep) result = {1, cols};
  if (batched) result = keep ? Tensor::Shape{1, 1, cols} : Tensor::Shape{1, cols};
  Op::Attrs attrs{std::vector<std::int64_t>{keep ? -2 : int(batched)}, keep};

  std::vector<Word> dense(rows * cols + 2, guard), padded(rows * (cols + 1), guard);
  std::vector<Word> expected(cols + 2, guard), actual(cols + 2, guard);
  std::mt19937 gen(592);
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t j = 0; j < cols; ++j) {
      Word value = (gen() & 0x83ffffffu) + 0x3c000000u;
      switch (j % 16) {
      case 0: value = 0x80000000; break;
      case 1: value = r == 0 ? 0x7f800000 : r == rows - 1 ? 0xff800000 : 0; break;
      case 2: value = r == rows - 1 ? 0x7f800123 : 0; break;
      case 3: value = r == 0 ? 0xffc000ef : 1; break;
      case 4: value = gen() & 0x807fffff; break;
      case 5: value = 0x7f7fffff; break;
      case 6: value = r == j % rows ? 0x71000000 : r == (j + 47) % rows ? 0xf1000000 : 0x3f800000; break;
      case 7: value = r == rows - 1 ? 0x3f800000 : 0; break;
      }
      dense[1 + r * cols + j] = padded[r * (cols + 1) + j] = value;
    }
  }

  Buffer x(dense.size() * 4), p(padded.size() * 4), y(actual.size() * 4), ref(y.bytes);
  x.put(dense);
  p.put(padded);
  y.put(actual);
  ref.put(expected);
  Op::Args a{Tensor(static_cast<Word *>(x.data) + 1, shape, dtype, ctx.device),
             Tensor(static_cast<Word *>(y.data) + 1, result, dtype, ctx.device)};
  Op::Args b{Tensor(p.data, shape, dtype, ctx.device, strides),
             Tensor(static_cast<Word *>(ref.data) + 1, result, dtype, ctx.device)};
  auto fast = reg.prepare<Op>(ctx, a, attrs);
  auto copy = reg.prepare<Op>(ctx, b, attrs);
  require(fast.provider_id() == std::string("cambricon.cnnl.sum:") + Op::hash &&
              copy.provider_id() == fast.provider_id(), "unexpected Sum provider");
  require(copy.workspace_size_in_bytes() >= rows * cols * 4, "missing packed input");
  Buffer workspace(std::max(copy.workspace_size_in_bytes(), fast.workspace_size_in_bytes()));
  ctx.workspace = workspace.data;
  ctx.workspace_size_in_bytes = copy.workspace_size_in_bytes();
  copy.run(ctx, b);
  ctx.workspace_size_in_bytes = fast.workspace_size_in_bytes();
  if (ctx.workspace_size_in_bytes) {
    Context short_ctx = ctx;
    --short_ctx.workspace_size_in_bytes;
    bool rejected = false;
    try {
      fast.run(short_ctx, a);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "accepted short Sum workspace");
  }
  fast.run(ctx, a);
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  expected = ref.get<Word>();
  actual = y.get<Word>();
  require(actual.front() == guard && actual.back() == guard, "output overrun");
  require(actual == expected, "column sum differs from CNNL");
  require(actual[8] == 0x3f800000, "last row omitted");
  require(x.get<Word>() == dense && p.get<Word>() == padded, "modified input");
  require(!reg.can_prepare<Op>(ctx, a, {std::vector<std::int64_t>{-4}, keep}), "invalid axis");
  std::cout << "PASS " << rows << 'x' << cols << " batched=" << batched << " keep=" << keep << '\n';
}
} // namespace

int main() try {
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Queue queue;
  Context ctx(Device(Device::Type::kCambricon, 0));
  ctx.stream = queue.value;
  for (auto [rows, cols] : std::vector<std::pair<int, int>>{
           {1025, 1024}, {4096, 1152}, {1024, 1024}, {4097, 1152},
           {255, 2560}, {256, 2560}, {289, 2560}, {330, 2560}, {362, 2560},
           {327, 4096}, {355, 4096}, {479, 4096}, {480, 4096}, {481, 4096}}) {
    compare(ctx, rows, cols, false, false);
    compare(ctx, rows, cols, true, true);
  }
  std::cout << "Cambricon column Sum passed\n";
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
