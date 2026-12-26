#include <infini/ops/contracts/cat.h>
#include "../ascend_common/device_fixture.h"

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using Cat = contracts::Cat;
using Word = std::uint16_t;
constexpr auto bf16 = DataType::kBFloat16;
const Policy candidate{"ascend_aclnn.ascend.movement.cat.strided_pair"};

std::vector<Word> pattern(std::size_t n, unsigned seed) {
  std::vector<Word> v(n);
  // Every BF16 encoding, including NaN payloads, in each 65536-word cycle.
  for (std::size_t i = 0; i < n; ++i)
    v[i] = static_cast<Word>(31 * i + seed);
  return v;
}

void exercise(Device d, std::size_t n, std::size_t h, std::size_t w,
              std::size_t left, std::size_t right, bool swap) {
  Stream first, second;
  Context x(d), y(d);
  x.stream = first.value;
  y.stream = second.value;
  const auto rows = n * h * w, pitch = left + right;
  const Tensor::Strides strides{long(h * w * pitch), long(swap ? pitch : w * pitch),
                                long(swap ? h * pitch : pitch), 1};
  auto bind = [&](Word *a, Word *b, Word *out) -> Cat::Args {
    return {{Tensor(a, {n, h, w, left}, bf16, d),
             Tensor(b, {n, h, w, right}, bf16, d, strides)},
            Tensor(out, {n, h, w, pitch}, bf16, d)};
  };
  const auto meta = bind(nullptr, nullptr, nullptr);
  auto &registry = sdk::global_registry();
  const Cat::Attrs attrs{swap ? 3 : -1};
  require(!registry.can_prepare<Cat>(Context(d), meta, attrs, candidate), "missing stream");
  require(!registry.can_prepare<Cat>(x, meta, {-5}, candidate), "bad axis");
  Cat::Args dense{{meta.inputs[0], Tensor(nullptr, {n, h, w, right}, bf16, d)}, meta.out};
  require(!registry.can_prepare<Cat>(x, dense, attrs, candidate), "dense right accepted");
  require(bool(registry.can_prepare<Cat>(x, dense, attrs)), "dense fallback missing");
  auto baseline = registry.prepare_fixed<Cat>(x, meta, attrs);
  const bool composed = registry.is_composed<Cat>(baseline.provider_id(), d.type());
  require(baseline.provider_id() != candidate.provider_id, "candidate became the default");
  require(registry.can_replace<Cat>(x, meta, attrs, candidate, true) == !composed,
          "unexpected replacement eligibility");
  auto plan = registry.prepare_for<Cat>(x, meta, attrs, sdk::Use::Cached, candidate);
  require(plan.provider_id() == candidate.provider_id && !plan.capture_safe(), "wrong plan");
  for (std::size_t pad : {0, 1, 3}) {
    auto &ctx = pad == 1 ? y : x;
    auto a = pattern(rows * left + pad + 11, pad + 7);
    auto b = pattern(rows * pitch + pad + 11, pad + 29);
    std::vector<Word> ref(b.size(), 0xa55a);
    Buffer<Word> lhs(ctx.stream, a), rhs(ctx.stream, b), out(ctx.stream, ref);
    auto ptr = [&](const Buffer<Word> &buf) {
      return static_cast<Word *>(buf.view(d, {1}, bf16).data()) + pad;
    };
    auto args = bind(ptr(lhs), ptr(rhs), ptr(out));
    for (std::size_t i = 0; i < rows; ++i) {
      const auto r = swap ? (i / (h * w) * h * w + (i % w) * h + i / w % h) : i;
      for (std::size_t j = 0; j < pitch; ++j)
        ref[pad + i * pitch + j] = j < left ? a[pad + i * left + j]
                                             : b[pad + r * pitch + j - left];
    }
    auto reject = [&](Cat::Args bad) {
      require(!plan.run_if_supported(ctx, bad, attrs), "invalid binding executed");
    };
    reject(bind(ptr(lhs), ptr(rhs), ptr(rhs) + 1));
    reject(bind(ptr(lhs), ptr(rhs), ptr(lhs)));
    reject(bind(ptr(lhs), ptr(rhs), reinterpret_cast<Word *>(
        reinterpret_cast<char *>(ptr(out)) + 1)));
    reject({{args.inputs[1], args.inputs[0]}, args.out});
    plan.call(ctx, args);
    lhs.compare(a);
    rhs.compare(b);
    out.compare(ref);

    // Read/read aliasing is legal. Both inputs now reference the same base
    // address but use their original, different strides.
    for (std::size_t i = 0; i < rows; ++i)
      for (std::size_t j = 0; j < left; ++j)
        ref[pad + i * pitch + j] = b[pad + i * left + j];
    plan.call(ctx, bind(ptr(rhs), ptr(rhs), ptr(out)));
    rhs.compare(b);
    out.compare(ref);
  }
  std::cout << "PASS rows=" << rows << " widths=" << left << "+" << right
            << " swap=" << swap << std::endl;
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "pass device index");
    auto d = select_device(std::stoi(argv[1]));
    for (bool swap : {false, true}) {
      exercise(d, 2, 2, 2, 1, 2, swap);
      exercise(d, 3, 5, 7, 33, 17, swap);
      exercise(d, 1, 4, 316, 128, 128, swap);
      exercise(d, 1, 8, 256, 128, 128, swap);
      exercise(d, 1, 3, 2, 2047, 2049, swap);
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
