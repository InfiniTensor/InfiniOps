#include "device.h"
#include <infini/ops/contracts/cat.h>

#include <algorithm>
#include <cstring>
#include <iostream>
#include <numeric>
#include <vector>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Cat = contracts::Cat;
using Bytes = std::vector<unsigned char>;

void matrix(const Context& ctx, DataType type, std::size_t rows,
            const std::vector<std::size_t>& widths, std::size_t gap,
            bool overlap = false, std::size_t step = 1) {
  const auto cols = std::accumulate(widths.begin(), widths.end(), std::size_t{0});
  const auto unit = Tensor(nullptr, {1}, type, ctx.device).element_size();
  const auto input_size = (2 + rows * (cols * step + gap * widths.size())) * unit;
  const auto output_size = (2 + rows * cols) * unit;
  Buffer a(input_size), b(input_size), x(output_size), y(output_size);
  Bytes first(input_size), second(input_size), empty(output_size, 0xa7);
  for (std::size_t i = 0; i < first.size(); ++i) {
    first[i] = (19 * i + i / 271) & 255;
    second[i] = first[i] ^ 0xff;
  }
  // Both quiet/signaling NaNs, signed zeros, infinities and subnormals.
  const std::uint32_t words[] = {0, 0x80000000, 0x7f800000, 0xff800000,
                                 0x7fc12345, 0x7faa0001, 0x00010001, 0x7f7fffff};
  for (std::size_t i = 0; i < 8 && (i + 2) * unit <= first.size(); ++i) {
    const auto bits = words[i] >> (32 - unit * 8);
    std::memcpy(first.data() + (i + 1) * unit, &bits, unit);
  }
  a.put(first);
  b.put(second);
  x.put(empty);
  y.put(empty);
  auto expected = empty, other = empty;
  auto bind = [&](Buffer& src, Buffer& dst, const Bytes& raw, Bytes& reference) {
    Cat::Args args{{}, Tensor(static_cast<unsigned char*>(dst.data) + unit,
                              {rows, cols}, type, ctx.device)};
    std::size_t start = 1, col = 0;
    for (auto w : widths) {
      const auto allocation = w * step + gap;
      const auto pitch = overlap ? (args.inputs.size() % 2 ? w / 2 : 0) : allocation;
      args.inputs.emplace_back(static_cast<unsigned char*>(src.data) + start * unit,
                               Tensor::Shape{rows, w}, type, ctx.device,
                               Tensor::Strides{std::ptrdiff_t(pitch), std::ptrdiff_t(step)});
      for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t k = 0; k < w; ++k)
          std::copy_n(raw.data() + (start + r * pitch + k * step) * unit, unit,
                      reference.data() + (1 + r * cols + col + k) * unit);
      start += rows * allocation;
      col += w;
    }
    return args;
  };
  const auto one = bind(a, x, first, expected);
  const auto two = bind(b, y, second, other);
  {
    auto plan = sdk::global_registry().prepare<Cat>(ctx, one, {-1});
    require(!plan.workspace_size_in_bytes(), "unexpected workspace");
    plan.run(ctx, one);
    plan.run(ctx, two);
  }
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  require(x.get<unsigned char>() == expected && y.get<unsigned char>() == other,
          "payload, guard or rebind mismatch");
  require(a.get<unsigned char>() == first && b.get<unsigned char>() == second,
          "modified input");
}

void bindings(const Context& ctx) {
  const auto& registry = sdk::global_registry();
  Buffer src(64), dst(64);
  std::vector<std::uint16_t> input(32);
  std::iota(input.begin(), input.end(), 0x7f80);
  src.put(input);
  auto view = [&](void* p, std::size_t n) {
    return Tensor(p, {8, n}, DataType::kBFloat16, ctx.device);
  };
  const auto a = view(src.data, 2), out = view(dst.data, 4);
  Cat::Args args{{a, a}, out};
  auto plan = registry.prepare<Cat>(ctx, args, {1});
  auto reject = [&](const Cat::Args& bad) {
    try {
      plan.run(ctx, bad);
    } catch (const std::invalid_argument&) {
      return;
    }
    throw std::runtime_error("accepted invalid binding");
  };
  reject({{a, view(dst.data, 2)}, out});
  reject({{a, view(nullptr, 2)}, out});
  reject({{a, Tensor(src.data, {8, 2}, DataType::kBFloat16, ctx.device, {0, 1})}, out});
  reject({{view(src.data, 4)}, out});
  reject({{view(src.data, 1), view(src.data, 3)}, out});
  require(!registry.can_prepare<Cat>(ctx, args, {2}), "bad axis");
  require(!registry.can_prepare<Cat>(ctx, {{}, out}, {1}), "empty list");
  require(!registry.can_prepare<Cat>(ctx, {{a}, out}, {1}), "wrong width");
  const auto mixed = Tensor(src.data, {8, 2}, DataType::kFloat32, ctx.device);
  require(!registry.can_prepare<Cat>(ctx, {{mixed, a}, out}, {1}), "mixed dtype");
  plan.run(ctx, args);
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  auto values = dst.get<std::uint16_t>();
  for (std::size_t i = 0; i < values.size(); ++i)
    require(values[i] == input[i / 4 * 2 + i % 2], "repeated read");
}
}  // namespace

int main() {
  using namespace infini::ops;
  using namespace cambricon_test;
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Queue queue;
  Context ctx(Device(Device::Type::kCambricon, 0));
  ctx.stream = queue.value;
  bindings(ctx);
  for (auto type : {DataType::kFloat32, DataType::kBFloat16}) {
    for (auto count : {2, 59, 60, 61, 120, 121, 461}) {
      std::vector<std::size_t> widths(count, 17);
      widths.insert(widths.begin() + 1, 0);
      widths.push_back(0);
      matrix(ctx, type, 8, widths, 5);
    }
    const auto tile = 131072 / Tensor(nullptr, {1}, type, ctx.device).element_size();
    matrix(ctx, type, 8, {1, tile - 1, tile, tile + 1, 9 * tile + 3}, 0);
    matrix(ctx, type, 8, {tile + 1, tile + 129, tile + 257}, 5);
    matrix(ctx, type, 8, {2 * tile + 1, 2 * tile + 129, 0, 3 * tile - 1}, 3);
    matrix(ctx, type, 8, {2 * tile - 1, 2 * tile, 3 * tile, 4 * tile - 1, 4 * tile}, 0);
    matrix(ctx, type, 8, {tile + 1, 13, 0, 2 * tile + 5, 1}, 0, true);
    matrix(ctx, type, 8, {31, 1, 29}, 1, false, 2);
    matrix(ctx, type, 8, {0, 0}, 0);
    matrix(ctx, type, 8, {0, 5, 0}, 3);
    matrix(ctx, type, 7, {7, 3}, 0);
  }
  matrix(ctx, DataType::kUInt8, 8, {1, 3}, 2);
  std::cout << "CAT_ROWS_PASS rebind guards tails pitches broadcast overlap extremes empty repeated fallback rejection\n";
}
