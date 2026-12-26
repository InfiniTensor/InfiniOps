#include "device.h"
#include <infini/ops/contracts/sum.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Sum = contracts::Sum;
using Word = std::uint16_t;

constexpr std::size_t rows = 4096, cols = 1152;
constexpr auto dtype = DataType::kBFloat16;

// A physical last-axis sum on the same bytes can change the tree and
// the sign of zero. Use the logical, dense axis-0 Sum as the oracle.
Word sample(std::size_t r, std::size_t c, std::mt19937 &rng) {
  switch (c % 13) {
  case 0: return 0x8000;
  case 1: return r == c ? 0x7000 : r == c + 2 ? 0xf000 : 0x3f80;
  case 2: return r == 0 ? 0x7f80 : r == rows - 1 ? 0xff80 : 0;
  case 3: return r == c ? 0xffc1 : r == 2048 ? 0x7f81 : 0;
  case 4: return r & 1 ? 0x7f7f : 0xff7f;
  case 5: return rng() & 0x807f;
  case 6: return r == rows - 1 ? 0x3f80 : 0;
  case 7: return r == 0 ? 0x3f81 : r == 1376 ? 0x3b80 : 0;
  case 8: return rng();
  default: return (rng() & 0x8fff) + 0x3800;
  }
}

void compare(Context ctx, bool keep) {
  const Tensor::Shape shape = keep ? Tensor::Shape{1, cols} : Tensor::Shape{cols};
  const Sum::Attrs attrs{std::vector<std::int64_t>{keep ? 0 : -2}, keep};
  Buffer x((rows * cols + 256) * sizeof(Word)), dense(x.bytes);
  Buffer y((cols + 256) * sizeof(Word)), ref(y.bytes);
  auto bind = [&](std::size_t offset, Word *out) {
    return Sum::Args{Tensor(static_cast<Word *>(x.data) + offset, {rows, cols}, dtype,
                            ctx.device, {1, rows}),
                     Tensor(out, shape, dtype, ctx.device)};
  };
  auto *out = static_cast<Word *>(y.data);
  const Sum::Args oracle{Tensor(dense.data, {rows, cols}, dtype, ctx.device),
                         Tensor(static_cast<Word *>(ref.data) + 128, shape, dtype, ctx.device)};
  auto plan = functional::prepare_sum_args(ctx, bind(128, out + 128), attrs);
  auto baseline = functional::prepare_sum_args(ctx, oracle, attrs);
  require(plan.provider_id() == std::string("cambricon.cnnl.sum:") + Sum::hash &&
              plan.provider_id() == baseline.provider_id(), "unexpected provider");
  Buffer work(std::max(plan.workspace_size_in_bytes(), baseline.workspace_size_in_bytes()));
  ctx.workspace = work.data;
  Queue other;
  auto first = ctx.stream;
  std::mt19937 rng(143);
  for (std::size_t shift : {0, 1, 3}) {
    ctx.stream = shift == 1 ? other.value : first;
    const auto start = 128 + shift, dst = 128 - shift;
    std::vector<Word> input(rows * cols + 256, 0xdead), packed(input);
    std::vector<Word> blank(cols + 256, 0xfeed), expected(blank);
    for (std::size_t c = 0; c < cols; ++c) {
      for (std::size_t r = 0; r < rows; ++r) {
        const auto value = sample(r, c, rng);
        input[start + c * rows + r] = packed[r * cols + c] = value;
      }
    }
    x.put(input);
    dense.put(packed);
    y.put(blank);
    ref.put(blank);
    ctx.workspace_size_in_bytes = baseline.workspace_size_in_bytes();
    baseline.run(ctx, oracle);
    ctx.workspace_size_in_bytes = plan.workspace_size_in_bytes();
    for (int delta : {0, 1})
      require(!plan.run_if_supported(ctx, bind(start, static_cast<Word *>(x.data) + start + delta),
                                     attrs), "Sum accepted overlapping output");
    plan.run(ctx, bind(start, out + dst));
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    const auto gold = ref.get<Word>();
    require(gold[128] == 0x8000 && gold[128 + 6] == 0x3f80, "zero sign or final row");
    std::copy_n(gold.begin() + 128, cols, expected.begin() + dst);
    require(y.get<Word>() == expected, "Sum tree or output guard mismatch");
    require(x.get<Word>() == input && dense.get<Word>() == packed, "Sum modified input");
    std::cout << "PASS transpose 4096x1152 keep=" << keep << " shift=" << shift
              << " workspace=" << plan.workspace_size_in_bytes() << '\n';
  }
}
} // namespace

int main() try {
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Queue queue;
  Context ctx(Device(Device::Type::kCambricon, 0));
  ctx.stream = queue.value;
  compare(ctx, true);
  compare(ctx, false);
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
