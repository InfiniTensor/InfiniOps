#include "device.h"
#include <infini/ops/contracts/cast.h>

#include <iostream>
#include <type_traits>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Cast = contracts::Cast;
using BF = std::uint16_t;
using FP = std::uint32_t;

constexpr std::size_t rows = 8;

// These are MLU590 provider fingerprints, not portable NaN requirements.
// A vector widening can match CNNL but change an existing strided result.
FP widen(BF word, bool pitched) {
  if (!pitched && (word & 0x7fff) > 0x7f80) return 0x7f800001;
  return FP(word) << 16;
}

BF narrow(FP word, bool pitched) {
  if ((word & 0x7fffffff) > 0x7f800000) return pitched ? 0x7fc0 : 0x7f81;
  const auto low = word & 0xffff;
  const auto high = word >> 16;
  return BF(high + (low > 0x8000 || (low == 0x8000 && (high & 1))));
}

template <class In, class Out>
void verify(std::size_t width, bool pitched) {
  constexpr bool widening = std::is_same_v<In, BF>;
  constexpr auto bf = DataType::kBFloat16, fp = DataType::kFloat32;
  const auto pitch = width + (pitched ? 13 : 0);
  const Device dev(Device::Type::kCambricon, 0);
  Queue first, other;
  Context ctx(dev);
  ctx.stream = first.value;
  Buffer x((rows * width + 16) * sizeof(In)), y((rows * pitch + 16) * sizeof(Out));
  Buffer x2(x.bytes), y2(y.bytes);
  auto bind = [&](Buffer &src, Buffer &dst, std::size_t a, std::size_t b) -> Cast::Args {
    return {Tensor(static_cast<In *>(src.data) + a, {rows, width}, widening ? bf : fp, dev),
            Tensor(static_cast<Out *>(dst.data) + b, {rows, width}, widening ? fp : bf,
                   dev, {std::ptrdiff_t(pitch), 1})};
  };
  const auto args = bind(x, y, 0, 0);
  auto plan = functional::prepare_cast_args(ctx, args);
  require(!plan.workspace_size_in_bytes(), "unexpected workspace");
  if (!pitched)
    require(plan.provider_id() == std::string("cambricon.cnnl.cast:") + Cast::hash,
            "unexpected dense provider");
  std::cout << "width=" << width << " pitch=" << pitch << " widening=" << widening
            << " provider=" << plan.provider_id() << std::endl;

  auto run = [&](Buffer &src, Buffer &dst, Queue &q, std::size_t a, std::size_t b) {
    ctx.stream = q.value;
    const auto bound = bind(src, dst, a, b);
    std::vector<In> input(src.bytes / sizeof(In), In(0xa55a));
    std::vector<Out> expected(dst.bytes / sizeof(Out), Out(0x5aa5));
    for (std::size_t i = 0; i < rows * width; ++i) {
      const auto j = b + i / width * pitch + i % width;
      const auto word = BF(i + a * 97);
      if constexpr (widening) {
        input[a + i] = BF(word + 193 * (i >> 16));
        expected[j] = widen(input[a + i], pitched);
      } else {
        // Every retained high word below, at and above the rounding tie.
        constexpr FP edges[] = {0, 0x80000000, 1, 0x80000001, 0x7f800000,
                                0xff800000, 0x7f7fffff, 0xff7fffff};
        input[a + i] = i < 3 * 65536 ? (FP(word) << 16) | FP(0x7fff + i / 65536)
                                     : edges[i % 8];
        expected[j] = narrow(input[a + i], pitched);
      }
    }
    src.put(input);
    std::vector<Out> initial(expected.size(), Out(0x5aa5));
    for (std::size_t i = 0; i < rows * width; ++i) {
      const auto j = b + i / width * pitch + i % width;
      initial[j] = Out(~expected[j]);
    }
    dst.put(initial);
    plan.run(ctx, bound);
    check(cnrtQueueSync(q.value));
    require(src.get<In>() == input, "input or input guard modified");
    const auto actual = dst.get<Out>();
    for (std::size_t j = 0; j < actual.size(); ++j) {
      if (actual[j] == expected[j]) continue;
      std::cerr << "storage index " << j << std::hex << " expected 0x" << expected[j]
                << " actual 0x" << actual[j] << std::dec << std::endl;
      throw std::runtime_error("conversion or guard mismatch");
    }
  };
  run(x, y, first, 0, 0);
  run(x2, y2, other, 1, 3);

  if (!width) return;
  // Check both selection and reuse with the same metadata but aliased data.
  Buffer shared(x.bytes + y.bytes);
  for (auto offset : {0, 1}) {
    auto bad = bind(shared, shared, 0, offset);
    require(!functional::can_prepare_cast(ctx, bad), "accepted mixed-dtype overlap");
    try {
      plan.run(ctx, bad);
    } catch (const std::invalid_argument &) {
      continue;
    }
    throw std::runtime_error("accepted overlapping rebind");
  }
  require(bool(Cast::validate(ctx, {args.input, args.input}, {}, true)),
          "contract rejected exact same-dtype alias");
  Tensor overlapping(y.data, {rows, width}, args.out.dtype(), dev, {0, 1});
  require(!functional::can_prepare_cast(ctx, {args.input, overlapping}), "overlapping rows");
}
} // namespace

int main() try {
  require(std::getenv("INFINIOPS_TEST_CAMBRICON_PCI"), "set the approved physical PCI address");
  use_isolated_card();
  infini::rt::set_runtime_device_type(infini::rt::Device::Type::kCambricon);
  verify<BF, FP>(0, false);
  for (bool pitched : {false, true}) {
    for (auto width : {16, 63, 64, 65, 512, 4095, 4096, 4097, 8193, 131072})
      verify<BF, FP>(width, pitched);
    verify<FP, BF>(24577, pitched);
  }
  std::cout << "PASS Cast panels, all BF16 codes, RNE neighbors, guards, streams and rebind\n";
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
