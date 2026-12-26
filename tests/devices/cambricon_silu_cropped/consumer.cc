// Next SDK with cambricon/bang/activations and the BANG strided SiLU backward leaf.
#include "device.h"
#include <infini/ops/contracts/silu.h>
#include <infini/ops/contracts/silu_backward.h>

#include <algorithm>
#include <iostream>
#include <limits>
#include <type_traits>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Word = std::uint16_t;
using Forward = contracts::Silu;
using Backward = contracts::SiluBackward;
const Device device(Device::Type::kCambricon, 0);
// Full-native SDKs can default to CNNL for dense gradients.
const Policy strided{"cambricon_bang.cambricon.activation.silu_backward.strided"};
constexpr auto bf16 = DataType::kBFloat16;

// Rank two uses the original strided kernels. A dense copy would select
// different arithmetic, particularly for gradients close to underflow.
template <class Op>
void compare(int rows, int width, int gap, bool transpose, int grad_gap = 0, int step = 1) {
  constexpr bool backward = std::is_same_v<Op, Backward>;
  const int pitch = width + gap, n = rows * width;
  const int row_step = transpose ? step : width * step + grad_gap;
  const int col_step = transpose ? rows * step + grad_gap : step;
  const int grad_size = (rows - 1) * row_step + (width - 1) * col_step + 1;
  const Word guard = 0x5a31;
  std::vector<Word> x(rows * pitch + 2, guard), dy(grad_size + 2, guard), init(n + 2, guard);
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < width; ++j) {
      const auto k = unsigned(i * width + j);
      x[1 + i * pitch + j] = Word(k);
      dy[1 + i * row_step + j * col_step] = Word(k * 40503u + 133u);
    }
  }
  // In the strided kernel, dy * sigmoid rounds before the final factor.
  x[1] = 0xc23f;
  dy[1] = 0x1f80;
  x[2] = 0x7f80;
  dy[1 + col_step] = 0x3f80;
  Buffer input(2 * x.size()), grad(2 * dy.size()), ref(2 * init.size()), out(2 * init.size());
  input.put(x);
  grad.put(dy);
  ref.put(init);
  out.put(init);
  Queue first, second;
  Context ctx(device);
  ctx.stream = first.value;
  const auto &registry = sdk::global_registry();
  auto args = [&](Buffer &dest, bool batched) -> typename Op::Args {
    auto view = [&](Buffer &buf, int rs, int cs) {
      auto *ptr = static_cast<Word *>(buf.data) + 1;
      if (batched)
        return Tensor(ptr, {1, std::size_t(rows), std::size_t(width)}, bf16, device,
                      {int(buf.bytes / 2) - 2, rs, cs});
      return Tensor(ptr, {std::size_t(rows), std::size_t(width)}, bf16, device, {rs, cs});
    };
    auto a = view(input, pitch, 1), y = view(dest, width, 1);
    if constexpr (backward)
      return {view(grad, row_step, col_step), a, y};
    else
      return {a, y};
  };
  auto small = args(ref, false), full = args(out, true);
  const Policy policy = backward ? strided : Policy{};
  if constexpr (backward) {
    // Numeric::domain limits each accepted leaf to 2^22 elements.
    if (n > (1 << 22)) {
      require(!registry.can_prepare<Op>(ctx, full, {}, policy), "accepted oversized gradient");
      return;
    }
  }
  auto baseline = registry.prepare<Op>(ctx, small, {}, policy);
  auto plan = registry.prepare<Op>(ctx, full, {}, policy);
  const std::string expected_id = backward ? strided.provider_id
                                           : std::string("pilot.cambricon.silu.0:") + Op::hash;
  require(baseline.provider_id() == expected_id && plan.provider_id() == expected_id, "wrong route");
  require(!registry.can_prepare<Op>(ctx, args(input, true), {}, policy), "accepted overlapping output");
  if constexpr (backward)
    require(!registry.can_prepare<Op>(ctx, args(grad, true), {}, policy), "accepted gradient alias");
  Buffer ws(std::max(baseline.workspace_size_in_bytes(), plan.workspace_size_in_bytes()));
  ctx.workspace = ws.data;
  ctx.workspace_size_in_bytes = ws.bytes;
  baseline.run(ctx, small);
  plan.run(ctx, full);
  check(cnrtQueueSync(first.value));
  const auto expected = ref.get<Word>();
  require(expected.front() == guard && expected.back() == guard, "reference overwrote padding");
  if constexpr (backward) {
    require(expected[1] == 0x8033, "gradient multiplication order changed");
    require(expected[2] == 0x7fc0, "noncanonical NaN");
  }
  require(out.get<Word>() == expected, "cropped SiLU mismatch");
  ref.put(init);
  ctx.stream = second.value;
  plan.run(ctx, args(ref, true));
  check(cnrtQueueSync(second.value));
  require(ref.get<Word>() == expected && out.get<Word>() == expected, "rebind mismatch");
  require(input.get<Word>() == x && grad.get<Word>() == dy, "input or crop padding changed");
  if constexpr (!backward) {
    // Exact alias retains the crop pitch and must not take the dense-output path.
    Forward::Args alias{full.input, full.input};
    auto inplace = registry.prepare<Forward>(ctx, alias, {});
    Buffer scratch(inplace.workspace_size_in_bytes());
    ctx.workspace = scratch.data;
    ctx.workspace_size_in_bytes = scratch.bytes;
    inplace.run(ctx, alias);
    check(cnrtQueueSync(second.value));
    for (int i = 0; i < rows; ++i)
      std::copy_n(expected.data() + 1 + i * width, width, x.data() + 1 + i * pitch);
    require(input.get<Word>() == x, "in-place crop or padding mismatch");
  }
}
// Probe metadata only. The two read-only operands may share a base.
// Keep output below that base so that spans cannot cause alias rejection.
void check_stride_bounds() {
  Buffer storage(2 * 32 * 64 + 2);
  auto view = [&](int rs, int cs) {
    return Tensor(static_cast<Word *>(storage.data) + 32 * 64, {1, 32, 64}, bf16, device,
                  {0, rs, cs});
  };
  Tensor out(storage.data, {1, 32, 64}, bf16, device);
  Queue queue;
  Context ctx(device);
  ctx.stream = queue.value;
  auto accepts = [&](int input_pitch, int grad_pitch) {
    Backward::Args a{view(1, grad_pitch), view(input_pitch, 1), out};
    return sdk::global_registry().can_prepare<Backward>(ctx, a, {}, strided);
  };
  // Numeric::domain checks the final element offset before narrowing.
  constexpr auto last = std::numeric_limits<int>::max() / 2;
  constexpr int x_limit = (last - 63) / 31;
  constexpr int dy_limit = (last - 31) / 63;
  require(bool(accepts(x_limit, dy_limit)), "valid maximum stride rejected");
  require(!accepts(x_limit + 1, 32), "input offset exceeds byte limit");
  require(!accepts(67, dy_limit + 1), "gradient offset exceeds byte limit");
  require(!accepts(67, last + 1), "gradient byte stride overflow");
}
} // namespace

int main() {
  use_isolated_card();
  check_stride_bounds();
  auto exercise = [](int rows, int width, int gap) {
    compare<Forward>(rows, width, gap, false);
    compare<Backward>(rows, width, gap, false);
    compare<Backward>(rows, width, gap, true);
  };
  for (int width : {63, 64, 119, 139, 145, 147, 174, 220, 340, 355, 512, 513, 537, 561, 639, 1023, 1024, 1025})
    exercise(65, width, 3);
  exercise(31, 119, 1);
  exercise(32, 119, 17);
  exercise(513, 129, 3);
  exercise(10240, 340, 3);
  exercise(129, 513, 7);
  compare<Forward>(10240, 561, 3, false);
  exercise(4096, 561, 3);
  exercise(4096, 1024, 3);
  compare<Backward>(10240, 561, 3, true);
  compare<Backward>(65, 537, 3, true, 7);
  compare<Backward>(65, 561, 1, false, 5);
  for (int rows : {33, 63, 65, 10239, 10241}) {
    compare<Backward>(rows, 147, 3, true, 7);
    compare<Backward>(rows, 147, 1, false, 5);
  }
  // Neither gradient dimension is contiguous. Stay on the scalar path.
  compare<Backward>(65, 145, 3, true, 7, 2);
  compare<Backward>(65, 145, 3, false, 7, 2);
  std::cout << "Cropped BF16 SiLU forward and backward passed\n";
}
