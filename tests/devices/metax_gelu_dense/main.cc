#include "../metax_device_fixture.h"
#include <infini/ops/contracts/gelu.h>
#include <infini/ops/contracts/gelu_backward.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <type_traits>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Word = std::uint16_t;
constexpr auto bf16 = DataType::kBFloat16;
constexpr Word guard = 0x5aa5;

struct Storage {
  std::vector<Word> host;
  std::unique_ptr<void, decltype(&mcFree)> ptr{nullptr, mcFree};
  explicit Storage(size_t n) : host(n + 32, guard) {
    void *p = nullptr;
    check(mcMalloc(&p, bytes()));
    ptr.reset(p);
  }
  size_t bytes() const { return host.size() * sizeof(Word); }
  Word *at(size_t i) const { return static_cast<Word *>(ptr.get()) + i; }
  void upload() const { check(mcMemcpy(ptr.get(), host.data(), bytes(), mcMemcpyHostToDevice)); }
  std::vector<Word> read() const {
    auto v = host;
    check(mcMemcpy(v.data(), ptr.get(), bytes(), mcMemcpyDeviceToHost));
    return v;
  }
};

bool nan_word(Word w) { return (w & 0x7fff) > 0x7f80; }

template<class Op>
void test(const Context &first, const Context &second, size_t rows, size_t cols) {
  constexpr bool backward = std::is_same_v<Op, contracts::GeluBackward>;
  const auto &reg = sdk::global_registry();
  const std::string base = backward ? "metax.maca.gelu_backward:" : "pilot.metax.gelu.0:";
  const Policy variant{backward ? "metax_maca.metax.activation.gelu_backward.dense_bf16"
                                : "metax_maca.metax.activation.gelu.dense_bf16"};
  const size_t n = rows * cols;
  Storage x(n + rows), g(n + rows), y(n + rows);
  const Tensor::Shape shape{1, rows, cols};
  const auto view = [&](const Storage &s, size_t offset = 8, DataType dtype = bf16) {
    return Tensor(s.at(offset), shape, dtype, first.device);
  };
  const auto args = [](Tensor input, Tensor grad, Tensor output) -> typename Op::Args {
    if constexpr (backward) return {grad, input, output};
    else return {input, output};
  };
  const auto a = args(view(x), view(g), view(y));
  auto ref = reg.prepare<Op>(first, a, {});
  require(ref.provider_id() == base + Op::hash, "variant replaced default");
  if (reg.has_selector<Op>(first.device.type()))
    require(reg.is_tuning_variant<Op>(variant.provider_id), "missing tuning variant");
  require(reg.can_replace<Op>(first, a, {}, variant, true), "variant ineligible");
  auto plan = reg.prepare<Op>(first, a, {}, variant);
  require(plan.provider_id() == variant.provider_id && !plan.workspace_size_in_bytes(), "route");
  require(!reg.can_prepare<Op>(first, a, {true}, variant), "accepted tanh");
  require(!plan.run_if_supported(first, a, {true}), "changed mode");
  auto none = first;
  none.stream = nullptr;
  require(!reg.can_prepare<Op>(none, a, {}, variant) && !plan.run_if_supported(none, a, {}),
          "null stream");

  if (n == 65536) {
    const auto reject = [&](const typename Op::Args &bad) {
      require(!reg.can_prepare<Op>(first, bad, {}, variant), "invalid prepare");
      require(!plan.run_if_supported(first, bad, {}), "invalid rebind");
    };
    reject(args(view(x), view(g), view(x)));
    reject(args(view(x), view(g), view(x, 9)));
    if constexpr (backward) reject(args(view(x), view(g), view(g)));
    const auto pitched = [&](Storage &s) {
      return Tensor(s.at(8), shape, bf16, first.device, {0, long(cols + 1), 1});
    };
    const auto reject_layout = [&](const typename Op::Args &bad) {
      require(bool(Op::validate(first, bad, {}, true)), "invalid test layout");
      reject(bad);
    };
    reject_layout(args(pitched(x), view(g), view(y)));
    reject_layout(args(view(x), view(g), pitched(y)));
    if constexpr (backward) reject_layout(args(view(x), pitched(g), view(y)));
    constexpr auto half = DataType::kFloat16;
    reject(args(view(x, 8, half), view(g, 8, half), view(y, 8, half)));
    mcCtx_t primary{}, alternate{};
    check(mcCtxGetCurrent(&primary));
    check(mcCtxCreate(&alternate, 0, first.device.index()));
    {
      Stream stream;
      auto foreign = first;
      foreign.stream = stream.value;
      require(!plan.run_if_supported(foreign, a, {}), "changed context");
      check(mcCtxSetCurrent(primary));
      require(!reg.can_prepare<Op>(foreign, a, {}, variant), "foreign stream");
      require(!plan.run_if_supported(foreign, a, {}), "foreign rebind");
      check(mcCtxSetCurrent(alternate));
    }
    check(mcCtxDestroy(alternate));
    check(mcCtxSetCurrent(primary));
    check(mcGetLastError());
  }

  // Vary each address independently and return to the aligned path on stream A.
  for (int pass = 0; pass < (n == 65536 ? 5 : 1); ++pass) {
    const auto &ctx = pass % 2 ? second : first;
    const size_t xo = 8 + (pass == 1), go = 8 + (pass == 2), yo = 8 + (pass == 3);
    for (size_t i = 0; i < n; ++i) {
      // Sweep all BF16 inputs, then sweep gradients with a fixed finite input.
      const bool sweep_grad = backward && pass == 2;
      x.host[xo + i] = sweep_grad ? Word(0xbf80) : Word(i + 31 * pass);
      g.host[go + i] = sweep_grad ? Word(i) : Word(0x3f00 + i % 256 + (i % 2 ? 0x8000 : 0));
    }
    x.upload();
    g.upload();
    y.upload();
    const auto bound = args(view(x, xo), pass == 4 ? view(x, xo) : view(g, go), view(y, yo));
    ref.run(ctx, bound);
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    const auto gold = y.read();
    y.upload();
    plan.run(ctx, bound);
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    const auto actual = y.read();
    require(x.read() == x.host && g.read() == g.host, "input mutation");
    for (size_t i = 0; i < actual.size(); ++i) {
      if (i < yo || i >= yo + n)
        require(actual[i] == guard && gold[i] == guard, "output guard");
      else
        require(actual[i] == gold[i] || (nan_word(actual[i]) && nan_word(gold[i])), "BF16 result");
    }
  }
  std::cout << variant.provider_id << " 1x" << rows << "x" << cols << " passed\n";
}
} // namespace

int main() try {
  check(mcSetDevice(0));
  const Device device(Device::Type::kMetax, 0);
  infini::rt::set_runtime_device_type(device.type());
  Stream a, b;
  Context first(device), second(device);
  first.stream = a.value;
  second.stream = b.value;
  for (size_t n : {0, 7, 8, 9, 2049}) {
    test<contracts::Gelu>(first, second, 1, n);
    test<contracts::GeluBackward>(first, second, 1, n);
  }
  test<contracts::Gelu>(first, second, 256, 256);
  test<contracts::GeluBackward>(first, second, 256, 256);
  // Compare against the existing specialized backward default as well.
  test<contracts::GeluBackward>(first, second, 4096, 4304);
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
