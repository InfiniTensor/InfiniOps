#include "../metax_device_fixture.h"
#include <infini/ops/contracts/gelu_backward.h>
#include <infini/ops/local_providers.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Op = contracts::GeluBackward;
using Word = std::uint16_t;
constexpr auto bf16 = DataType::kBFloat16;
constexpr Word guard = 0x5aa5;
unsigned launches{}, last_grid{};
bool fail_launch{};
mcStream_t last_stream{};
} // namespace

extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **, size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args,
                                            size_t bytes, mcStream_t stream) {
  ++launches;
  last_grid = grid.x;
  last_stream = stream;
  if (fail_launch) block.x = 0;
  return __real_mcLaunchKernel(fn, grid, block, args, bytes, stream);
}

namespace {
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

void exercise(const sdk::Registry &reg, const Context &ctx, const Context &other,
              size_t rows, size_t width, long gp, long xp, bool tanh, bool shared) {
  const size_t n = rows * width;
  Storage g(rows * std::max(gp, xp)), x(rows * xp), y(n + rows), dg(n), dx(n), dy(n);
  const bool matrix = width == 257;
  const auto shape = matrix ? Tensor::Shape{rows, width} : Tensor::Shape{1, rows, width};
  const auto view = [&](const Storage &s, size_t offset, long pitch) {
    if (matrix) return Tensor(s.at(offset), shape, bf16, ctx.device, {pitch, 1});
    return Tensor(s.at(offset), shape, bf16, ctx.device, {0, pitch, 1});
  };
  const auto flat = [&](const Storage &s) {
    return Tensor(s.at(8), shape, bf16, ctx.device);
  };
  const Op::Args dense{flat(dg), flat(dx), flat(dy)};
  const Op::Args split{view(g, 8, gp), view(x, 8, xp), flat(y)};
  const Op::Attrs attrs{tanh};
  auto ref = reg.prepare<Op>(ctx, dense, attrs);
  auto plan = reg.prepare<Op>(ctx, split, attrs);
  require(ref.provider_id() == std::string("metax.maca.gelu_backward:") + Op::hash, "default");
  require(plan.provider_id().find("gelu_backward.rows") != std::string::npos, "domain");
  require(!plan.workspace_size_in_bytes(), "unexpected workspace");
  require(!reg.can_prepare<Op>(ctx, split, attrs, {ref.provider_id()}), "pinned miss");
  require(!reg.can_prepare<Op>(ctx, dense, attrs, {plan.provider_id()}), "dense intercepted");
  const auto before = launches;
  const auto reject = [&](const Op::Args &bad) {
    require(!reg.can_prepare<Op>(ctx, bad, attrs), "invalid prepare");
    require(!plan.run_if_supported(ctx, bad, attrs), "invalid rebind");
  };
  reject({split.grad_output, split.input, view(g, 8, width)});
  reject({split.grad_output, split.input, view(x, 9, width)});
  reject({split.grad_output, split.input, view(y, 8, 0)});
  reject({view(g, 8, width - 1), split.input, flat(y)});
  reject({split.grad_output, split.input, Tensor(y.at(8), shape, DataType::kFloat16, ctx.device)});
  require(!plan.run_if_supported(ctx, dense, attrs), "stride change");
  require(!plan.run_if_supported(ctx, split, {!tanh}), "attribute change");
  Context none(ctx.device);
  none.stream = nullptr;
  require(!plan.run_if_supported(none, split, attrs), "null stream");
  if (!matrix) {
    reject({Tensor(g.at(8), shape, bf16, ctx.device, {0, 1, long(rows)}), split.input, flat(y)});
    reject({split.grad_output, split.input, view(y, 8, width + 1)});
  }
  require(launches == before, "rejection launched");

  if (width == 256) {
    mcCtx_t primary{}, alternate{};
    check(mcCtxGetCurrent(&primary));
    check(mcCtxCreate(&alternate, 0, ctx.device.index()));
    {
      Stream stream;
      auto foreign = ctx;
      foreign.stream = stream.value;
      require(!plan.run_if_supported(foreign, split, attrs), "changed context");
      check(mcCtxSetCurrent(primary));
      require(!reg.can_prepare<Op>(foreign, split, attrs), "foreign prepare");
      require(!plan.run_if_supported(foreign, split, attrs), "foreign execution");
      check(mcCtxSetCurrent(alternate));
    }
    check(mcCtxDestroy(alternate));
    check(mcCtxSetCurrent(primary));
    check(mcGetLastError());
    y.upload();
    fail_launch = true;
    bool failed = false;
    try { plan.run_if_supported(ctx, split, attrs); }
    catch (const std::runtime_error &) { failed = true; }
    fail_launch = false;
    require(failed && launches == before + 1 && mcGetLastError() != mcSuccess, "launch failure");
    require(y.read() == y.host, "failed submission wrote output");
  }

  for (unsigned pass = 0; pass < 2; ++pass) {
    const auto &current = pass ? other : ctx;
    const size_t off = 8 + pass;
    const auto &input = shared ? g : x;
    const Op::Args args{view(g, off, gp), view(input, 8 + 2 * pass, xp),
                        Tensor(y.at(8 + 3 * pass), shape, bf16, ctx.device)};
    for (size_t i = 0; i < n; ++i) {
      g.host[off + i / width * gp + i % width] = width == 257 ? Word(i) : Word(0x3f80 + i % 64);
      x.host[8 + 2 * pass + i / width * xp + i % width] = width == 257 ? Word(0x3f80) : Word(i);
    }
    // Sweep all BF16 bit patterns on the large case, including both signs
    // of zero, infinities, NaNs, and finite values whose FP32 square overflows.
    for (size_t i = 0; i < n; ++i) {
      dg.host[8 + i] = g.host[off + i / width * gp + i % width];
      dx.host[8 + i] = input.host.at(8 + 2 * pass + i / width * xp + i % width);
    }
    for (auto *s : {&g, &x, &y, &dg, &dx, &dy}) s->upload();
    ref.run(current, dense);
    const auto count = launches;
    plan.run(current, args);
    require(launches == count + 1 && last_stream == current.stream, "submission");
    check(mcStreamSynchronize(static_cast<mcStream_t>(current.stream)));
    auto expect = y.host;
    const auto gold = dy.read();
    for (size_t i = 0; i < n; ++i) {
      expect[8 + 3 * pass + i] = gold[8 + i];
      if (tanh && dx.host[8 + i] == 0x7f7f)
        require(gold[8 + i] == dg.host[8 + i], "positive saturation");
      if (tanh && dx.host[8 + i] == 0xff7f)
        require(gold[8 + i] == 0, "negative saturation");
    }
    const auto actual = y.read();
    if (actual != expect) {
      unsigned count = 0;
      for (size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] == expect[i]) continue;
        if (++count <= 12)
          std::cerr << "width=" << width << " tanh=" << tanh << " pass=" << pass
                    << " index=" << i << " expected=" << expect[i] << " actual=" << actual[i] << '\n';
      }
      std::cerr << "mismatches=" << count << '\n';
      throw std::runtime_error("gradient bits or canary");
    }
    require(g.read() == g.host && x.read() == x.host, "pitched input mutation");
    require(dg.read() == dg.host && dx.read() == dx.host, "dense input mutation");
  }
}

void vision(const sdk::Registry &reg, const Context &ctx, const Context &other, bool tanh) {
  constexpr size_t n = 4096 * 4304;
  const Tensor::Shape shape{1, 4096, 4304};
  Storage g(n), x(n), y(n);
  const auto view = [&](const Storage &s, size_t off) {
    return Tensor(s.at(off), shape, bf16, ctx.device);
  };
  const Op::Attrs attrs{tanh};
  const Op::Args aligned{view(g, 8), view(x, 8), view(y, 8)};
  auto plan = reg.prepare<Op>(ctx, aligned, attrs);
  require(plan.provider_id() == std::string("metax.maca.gelu_backward:") + Op::hash, "dense id");
  require(!plan.workspace_size_in_bytes(), "dense workspace");
  const auto before = launches;
  for (const auto &output : {view(g, 8), view(x, 8), view(g, 9), view(x, 9)}) {
    const Op::Args bad{aligned.grad_output, aligned.input, output};
    require(!reg.can_prepare<Op>(ctx, bad, attrs), "dense alias prepare");
    require(!plan.run_if_supported(ctx, bad, attrs), "dense alias rebind");
  }
  require(!plan.run_if_supported(ctx, aligned, {!tanh}), "dense attribute change");
  require(launches == before, "dense rejection launched");

  mcDeviceProp_t prop{};
  int version = 0;
  check(mcRuntimeGetVersion(&version));
  check(mcGetDeviceProperties(&prop, 0));
  const bool packed = version == 3050 && std::strcmp(prop.name, "MetaX C500") == 0;
  std::vector<Word> gold;
  // Misalign only the output to obtain the original scalar result. Sweep all
  // BF16 patterns independently and reuse this plan with each pointer shifted.
  for (unsigned pass = 0; pass < 7; ++pass) {
    const auto &current = pass % 2 ? other : ctx;
    const bool shared = pass >= 5;
    const size_t go = 8 + (pass == 2), xo = 8 + (pass == 3);
    const size_t yo = 8 + (pass == 0 || pass == 5);
    const Op::Args args{view(g, go), view(shared ? g : x, xo), view(y, yo)};
    for (size_t i = 0; i < n; ++i) {
      g.host[go + i] = (i < 65536 && !shared) ? Word(0x3f80) : Word(i * 37);
      x.host[xo + i] = (i >= 65536 && i < 131072) ? Word(0x3f80) : Word(i);
    }
    for (auto *s : {&g, &x, &y}) s->upload();
    const auto count = launches;
    plan.run(current, args);
    check(mcStreamSynchronize(static_cast<mcStream_t>(current.stream)));
    require(launches == count + 1 && last_stream == current.stream, "dense stream");
    const bool fast = packed && go == 8 && xo == 8 && yo == 8;
    require(last_grid == (fast ? n / (8 * 256) : 65535), "dense launch grid");
    const auto actual = y.read();
    if (yo == 9) gold.assign(actual.begin() + yo, actual.begin() + yo + n);
    auto expected = y.host;
    std::copy(gold.begin(), gold.end(), expected.begin() + yo);
    require(actual == expected, "dense result or canary");
    require(g.read() == g.host && x.read() == x.host, "dense input mutation");
  }
  std::cout << "Dense vision passed, tanh=" << tanh << " packed=" << packed << '\n';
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
  sdk::Registry registry;
  sdk::register_local_providers(registry);
  registry.freeze();
  for (bool tanh : {false, true}) {
    vision(registry, first, second, tanh);
    exercise(registry, first, second, 256, 256, 512, 264, tanh, false);
    exercise(registry, first, second, 256, 257, 259, 257, tanh, false);
    exercise(registry, first, second, 3, 13, 13, 17, tanh, false);
    exercise(registry, first, second, 5, 16, 24, 32, tanh, true);
  }
  std::cout << "MetaX GeluBackward rows passed, launches=" << launches << '\n';
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
