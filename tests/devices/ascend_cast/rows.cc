#include <infini/ops/contracts/cast.h>
#include "../ascend_common/device_fixture.h"

#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using Args = contracts::Cast::Args;
constexpr auto bf = DataType::kBFloat16;
constexpr auto fp = DataType::kFloat32;
const Policy rows{"ascend_vector.ascend.conversion.cast.rows"};
const Policy dense{std::string("pilot.ascend.cast.0:") + contracts::Cast::hash};

struct Case {
  size_t width, pitch, xoff, yoff;
  std::vector<uint16_t> source;
  std::vector<uint32_t> expected;
  Buffer<uint16_t> input;
  Buffer<uint32_t> output;
  Args args;

  static std::vector<uint16_t> values(size_t width, size_t skip) {
    std::vector<uint16_t> data(skip + 8 * width + 32, 0xdead);
    // An odd multiplier enumerates every BF16 bit pattern in 65536 elements.
    for (size_t i = 0; i < 8 * width; ++i)
      data[skip + i] = uint16_t(i * 40503u + skip);
    return data;
  }

  Case(const Context &c, size_t w, size_t p, size_t x, size_t y)
      : width(w), pitch(p), xoff(x), yoff(y), source(values(w, x)),
        expected(y + 8 * p + 16, 0xdeadbeef),
        input(static_cast<rt::Stream>(c.stream), source),
        output(static_cast<rt::Stream>(c.stream), expected),
        args{input.view(c.device, {8, w}, bf),
             Tensor(static_cast<uint32_t *>(output.view(c.device, {8, w}, fp).data()) + y,
                    {8, w}, fp, c.device, {ptrdiff_t(p), 1})} {
    args.input.data() = static_cast<uint16_t *>(args.input.data()) + x;
  }

  void verify(const Case &producer) {
    input.compare(source);
    auto actual = output.read();
    for (size_t r = 0; r < 8; ++r) {
      for (size_t j = 0; j < width; ++j) {
        const uint32_t bits = uint32_t(producer.source[producer.xoff + r * width + j]) << 16;
        const size_t index = yoff + r * pitch + j;
        if ((bits & 0x7fffffff) > 0x7f800000)
          require((actual[index] & 0x7fffffff) > 0x7f800000, "NaN lost");
        else
          require(actual[index] == bits, "wrong BF16 expansion");
        actual[index] = 0xdeadbeef;
      }
    }
    require(actual == expected, "row gap or guard overwritten");
  }
};

void run(const Context &c, const Context &other, size_t width, size_t pitch) {
  Case first(c, width, pitch, 16, 8), second(c, width, pitch, 17, 11);
  auto plan = functional::prepare_cast_args(c, first.args, {}, rows);
  require(plan.provider_id() == rows.provider_id && !plan.workspace_size_in_bytes() &&
          !plan.capture_safe(), "wrong pitched Cast plan");
  require(!functional::can_prepare_cast(c, first.args, {}, dense), "pitched view flattened");
  plan.run(c, first.args);
  plan.run(c, second.args);
  check(rt::StreamSynchronize(static_cast<rt::Stream>(c.stream)), "finish two submissions");
  first.verify(first);
  second.verify(second);

  // Independently change both bindings and the stream. Distinct data at
  // each offset makes stale source or destination bindings observable.
  plan.run(other, {first.args.input, second.args.out});
  plan.run(other, {second.args.input, first.args.out});
  check(rt::StreamSynchronize(static_cast<rt::Stream>(other.stream)), "finish rebound Cast");
  first.verify(second);
  second.verify(first);
  plan.run(c, first.args);
  plan.run(c, second.args);
  first.verify(first);
  second.verify(second);

  auto reject = [&](const Context &ctx, Args bad) {
    require(!plan.run_if_supported(ctx, bad, {}), "bad rebind submitted");
  };
  auto bad = first.args;
  bad.out.data() = bad.input.data();
  reject(c, bad);
  bad.out.data() = static_cast<uint16_t *>(bad.input.data()) + 2;
  reject(c, bad);
  reject(c, {first.args.input, Tensor(first.args.out.data(), {8, width}, fp, c.device,
                                      {ptrdiff_t(pitch - 1), 1})});
  reject(Context(c.device), first.args);
  first.verify(first);
  second.verify(second);
}

void bounds(const Context &c) {
  auto reject = [&](size_t n, size_t width, ptrdiff_t pitch, ptrdiff_t step) {
    Args args{Tensor(nullptr, {n, width}, bf, c.device),
              Tensor(nullptr, {n, width}, fp, c.device, {pitch, step})};
    require(!functional::can_prepare_cast(c, args, {}, rows), "wrong row domain");
  };
  reject(7, 16, 24, 1);
  reject(9, 16, 24, 1);
  reject(8, 16, 16, 1);
  reject(8, 16, 15, 1);
  reject(8, 16, 40, 2);
  reject(8, 16, ptrdiff_t(UINT32_MAX / 8) + 1, 1);
  reject(8, 0, 16, 1);
}
} // namespace

int main(int argc, char **argv) try {
  require(argc == 2, "usage: ascend_cast_rows isolated-index");
  Context c(select_device(std::stoi(argv[1]))), other(c.device);
  Stream a, b;
  c.stream = a.value;
  other.stream = b.value;
  bounds(c);
  for (size_t w : {1, 15, 16, 17, 512, 8191, 8192, 8193, 65537, 2097152}) {
    run(c, other, w, w + 8);
    run(c, other, w, w + 13);
    std::cout << "PASS width=" << w << std::endl;
  }
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
