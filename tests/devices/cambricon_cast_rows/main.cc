#include "device.h"
#include "tail_probe.h"
#include <infini/ops/contracts/cast.h>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace cambricon_test;

void verify_nram_guards() {
  using namespace tail_probe;
  Buffer output(tile * words * sizeof(std::uint16_t));
  Queue queue;
  launch(static_cast<std::uint16_t *>(output.data), queue.value);
  check(cnrtGetLastError());
  check(cnrtQueueSync(queue.value));
  const auto actual = output.get<std::uint16_t>();
  for (unsigned n = 1; n <= tile; ++n) {
    const unsigned end = prefix + ((n + 63) / 64) * 64;
    for (unsigned j = 0; j < words; ++j) {
      const bool filled = n % 64 && j >= end - 64 && j < end;
      if (actual[(n - 1) * words + j] != (filled ? 0 : sentinel))
        throw std::runtime_error("NRAM fill mismatch at length " + std::to_string(n) +
                                 ", word " + std::to_string(j));
    }
  }
  std::cout << "PASS NRAM sentinels for lengths 1..4096\n";
}

void verify(std::size_t width, std::size_t step = 1) {
  const Device dev(Device::Type::kCambricon, 0);
  const std::size_t rows = 8, pitch = width + 13;
  const std::size_t count = rows * width;
  std::vector<std::uint16_t> input(count * step + 2);
  std::vector<std::uint32_t> guard(rows * pitch + 4, 0xdeadbeefu);
  Buffer x(input.size() * 2), y(guard.size() * 4), x2(x.bytes), y2(y.bytes);
  Queue q, q2;
  Context ctx(dev);
  ctx.stream = q.value;
  auto bind = [&](Buffer &src, Buffer &dst) -> contracts::Cast::Args {
    return {Tensor(static_cast<std::uint16_t *>(src.data) + 1, {rows, width},
                   DataType::kBFloat16, dev, {std::ptrdiff_t(width * step), std::ptrdiff_t(step)}),
            Tensor(static_cast<std::uint32_t *>(dst.data) + 3, {rows, width},
                   DataType::kFloat32, dev, {std::ptrdiff_t(pitch), 1})};
  };
  auto first = bind(x, y);
  auto plan = functional::prepare_cast_args(ctx, first);
  require(!plan.workspace_size_in_bytes(), "expected workspace-free Cast");
  std::cout << "width=" << width << " step=" << step << " provider=" << plan.provider_id() << '\n';
  auto run = [&](Buffer &src, Buffer &dst, Queue &queue, unsigned seed) {
    // Sweep all BF16 bit patterns, then vary successive blocks to catch
    // stale reads when a core reuses its NRAM slots.
    for (std::size_t i = 0; i < input.size(); ++i)
      input[i] = static_cast<std::uint16_t>(i + seed + 193 * (i / 65536));
    src.put(input);
    dst.put(guard);
    ctx.stream = queue.value;
    plan.run(ctx, bind(src, dst));
    check(cnrtQueueSync(queue.value));
    require(src.get<std::uint16_t>() == input, "input changed");
    auto expected = guard;
    for (std::size_t i = 0; i < count; ++i)
      expected[3 + i / width * pitch + i % width] = std::uint32_t(input[i * step + 1]) << 16;
    auto actual = dst.get<std::uint32_t>();
    for (std::size_t j = 0; j < actual.size(); ++j) {
      const bool nan = expected[j] != 0xdeadbeefu && (expected[j] & 0x7fffffffu) > 0x7f800000u;
      require(nan ? (actual[j] & 0x7fffffffu) > 0x7f800000u : actual[j] == expected[j],
              "unexpected conversion, tail overwrite or damaged guard");
    }
  };
  run(x, y, q, 0);
  run(x2, y2, q2, 97);
  Context missing(dev);
  require(!functional::can_prepare_cast(missing, first), "accepted missing queue");
  const Tensor alias(y.data, {rows, width}, DataType::kBFloat16, dev, {std::ptrdiff_t(width), 1});
  require(!functional::can_prepare_cast(ctx, {alias, first.out}), "accepted partial alias");
  const Tensor overlap(y.data, {rows, width}, DataType::kFloat32, dev, {0, 1});
  require(!functional::can_prepare_cast(ctx, {first.input, overlap}), "accepted overlapping rows");
}

void check_domain() {
  const Device dev(Device::Type::kCambricon, 0);
  Queue queue;
  Context ctx(dev);
  ctx.stream = queue.value;
  // Metadata only. All these views exceed the scalar element limit.
  constexpr std::size_t width = 4194304;
  constexpr std::ptrdiff_t max_pitch = (INT32_MAX / 2) - (width - 1);
  const Tensor x(nullptr, {2, width}, DataType::kBFloat16, dev, {width, 1});
  const Tensor y(nullptr, {2, width}, DataType::kFloat32, dev, {max_pitch, 1});
  require(bool(functional::can_prepare_cast(ctx, {x, y})), "rejected last legal offset");
  const Tensor over(nullptr, {2, width}, DataType::kFloat32, dev, {max_pitch + 1, 1});
  require(!functional::can_prepare_cast(ctx, {x, over}), "accepted oversized span");
  const Tensor gaps(nullptr, {2, width}, DataType::kFloat32, dev, {2 * width + 1, 2});
  require(!functional::can_prepare_cast(ctx, {x, gaps}), "accepted strided columns");
  const Tensor padded(nullptr, {2, width}, DataType::kBFloat16, dev, {width + 1, 1});
  require(!functional::can_prepare_cast(ctx, {padded, y}), "accepted padded input");
  const Tensor flat(nullptr, {2 * width}, DataType::kBFloat16, dev, {1});
  require(!functional::can_prepare_cast(ctx, {flat, y}), "accepted unmatched shapes");
  const Tensor half(nullptr, {2, width}, DataType::kFloat16, dev, {width, 1});
  require(!functional::can_prepare_cast(ctx, {half, y}), "accepted FP16 input");
}
} // namespace

int main() {
  try {
    cambricon_test::use_isolated_card();
    infini::rt::set_runtime_device_type(infini::rt::Device::Type::kCambricon);
    verify_nram_guards();
    check_domain();
    verify(65, 2); // Existing scalar fallback.
    for (auto width : {1, 63, 64, 65, 512, 2049, 4031, 4032, 4033, 4093, 4094, 4095,
                       4096, 4097, 8129, 8190, 8191, 8192, 32767, 32768, 32769,
                       131072, 163840, 524287, 524288, 524289, 528383, 557056})
      verify(width);
    std::cout << "PASS pitched Cast, guards, streams and rebinding\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
