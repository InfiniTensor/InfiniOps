#include "../metax_device_fixture.h"
#include <infini/ops/contracts/gated_activation.h>
#include <infini/ops/contracts/gated_activation_backward.h>
#include <infini/ops/contracts/gelu.h>
#include <infini/ops/contracts/gelu_backward.h>
#include <infini/ops/contracts/mul.h>
#include <infini/ops/contracts/silu.h>
#include <infini/ops/contracts/silu_backward.h>
#include <infini/ops/local_providers.h>

#include <cstdint>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using F = contracts::GatedActivation;
using B = contracts::GatedActivationBackward;
using Word = std::uint16_t;
constexpr auto bf16 = DataType::kBFloat16;
unsigned launches{};
mcStream_t last_stream{};
} // namespace

extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **, size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args,
                                            size_t bytes, mcStream_t stream) {
  ++launches;
  last_stream = stream;
  return __real_mcLaunchKernel(fn, grid, block, args, bytes, stream);
}

namespace {
struct Storage {
  std::vector<Word> host;
  std::unique_ptr<void, decltype(&mcFree)> ptr{nullptr, mcFree};
  explicit Storage(size_t n) : host(n + 32, 0x5aa5) {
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

// The independent reference uses the installed SDK's original dense providers,
// including both BF16 temporaries. Compare signed zeros and NaN payloads too.
template<class Op>
void submit(const Context &ctx, const typename Op::Args &args, typename Op::Attrs attrs = {}) {
  auto plan = sdk::global_registry().prepare<Op>(ctx, args, attrs);
  plan.run(ctx, args);
}

void reject(const sdk::Registry &reg, const Context &ctx, F::Args f, const B::Args &b,
            sdk::Plan<F> &forward, sdk::Plan<B> &backward, int act) {
  const auto count = launches;
  auto bad = [&](const F::Args &args) {
    require(!reg.can_prepare<F>(ctx, args, {act}), "invalid forward prepare");
    require(!forward.run_if_supported(ctx, args, {act}), "invalid forward rebind");
  };
  bad({f.gate, f.up, f.gate});
  bad({f.gate, f.up, Tensor(f.y.data(), f.y.shape(), bf16, ctx.device, Tensor::Strides{0, 1})});
  bad({f.gate, f.up, Tensor(f.y.data(), f.y.shape(), DataType::kFloat16, ctx.device)});
  bad({f.gate, Tensor(f.up.data(), {1, 1}, bf16, ctx.device), f.y});
  const Tensor empty(nullptr, {0, 2}, bf16, ctx.device);
  bad({empty, empty, empty});
  const Tensor null(nullptr, f.gate.shape(), bf16, ctx.device);
  require(bool(reg.can_prepare<B>(ctx, {null, b.gate, b.up, null, null}, {act})), "gradient query");
  require(!forward.run_if_supported(ctx, {null, f.up, f.y}, {act}), "missing gate");
  require(!backward.run_if_supported(ctx, {b.dy, b.gate, b.up, b.dgate, null}, {act}), "missing dup");
  for (const auto &overlap : {b.dgate, b.gate, b.dy}) {
    const B::Args args{b.dy, b.gate, b.up, b.dgate, overlap};
    require(!reg.can_prepare<B>(ctx, args, {act}), "overlapping backward prepare");
    require(!backward.run_if_supported(ctx, args, {act}), "overlapping backward rebind");
  }
  require(!reg.can_prepare<F>(ctx, f, {2}) && !reg.can_prepare<B>(ctx, b, {-1}), "bad mode");
  require(!forward.run_if_supported(ctx, f, {1 - act}) &&
          !backward.run_if_supported(ctx, b, {1 - act}), "changed mode");
  Context none(ctx.device);
  none.stream = nullptr;
  require(!forward.run_if_supported(none, f, {act}) &&
          !backward.run_if_supported(none, b, {act}), "missing stream");
  mcCtx_t primary{}, alternate{};
  check(mcCtxGetCurrent(&primary));
  check(mcCtxCreate(&alternate, 0, ctx.device.index()));
  {
    Stream other;
    Context foreign = ctx;
    foreign.stream = other.value;
    require(!forward.run_if_supported(foreign, f, {act}) &&
            !backward.run_if_supported(foreign, b, {act}), "changed context");
    check(mcCtxSetCurrent(primary));
    require(!reg.can_prepare<F>(foreign, f, {act}) && !reg.can_prepare<B>(foreign, b, {act}),
            "foreign stream prepare");
    require(!forward.run_if_supported(foreign, f, {act}) &&
            !backward.run_if_supported(foreign, b, {act}), "foreign stream run");
    check(mcCtxSetCurrent(alternate));
  }
  check(mcCtxDestroy(alternate));
  check(mcCtxSetCurrent(primary));
  check(mcGetLastError());
  require(count == launches, "rejection launched");
}

void exercise(const sdk::Registry &reg, const Context &first, const Context &second,
              int act, size_t rows, size_t cols, bool split, bool strided) {
  const size_t n = rows * cols, pitch = (strided || split) ? 2 * cols : cols;
  Storage x(2*n), u(2*n), dy(2*n), y(2*n), dg(2*n), du(2*n);
  Storage gx(n), gu(n), gd(n), activation(n), da(n), ry(n), rg(n), ru(n);
  const auto dense = [&](const Storage &s) {
    return Tensor(s.at(8), {rows, cols}, bf16, first.device);
  };
  auto matrix = [&](const Storage &s, size_t offset, size_t step) {
    return Tensor(s.at(offset), {rows, cols}, bf16, first.device, {long(pitch), long(step)});
  };
  const size_t step = strided ? 2 : 1;
  auto forward_args = [&](size_t off) {
    return F::Args{matrix(x, off, step), matrix(split ? x : u, off + (split ? cols : 0), step),
                   matrix(y, off, step)};
  };
  auto backward_args = [&](size_t off, size_t shift = 0) {
    const auto f = forward_args(off);
    return B::Args{matrix(dy, off, step), f.gate, f.up, matrix(dg, off, step),
                   matrix(split ? dg : du, off + (split ? cols : shift), step)};
  };
  auto forward = reg.prepare<F>(first, forward_args(8), {act});
  auto backward = reg.prepare<B>(first, backward_args(8), {act});
  require(forward.provider_id() == "metax.maca.gated_activation" &&
          backward.provider_id() == "metax.maca.gated_activation_backward", "wrong providers");
  require(!forward.workspace_size_in_bytes() && !backward.workspace_size_in_bytes(), "workspace");
  if (cols == 256 && !split)
    reject(reg, first, forward_args(8), backward_args(8), forward, backward, act);

  // Repeat the up and dy sweeps without shifting pointers, so both
  // directions of the dense pack path also see all BF16 encodings.
  const size_t trials = !act && !split && !strided && cols % 2048 == 0 ? 6 : 4;
  for (size_t trial = 0; trial < trials; ++trial) {
    const size_t pass = trial < 4 ? trial : trial - 3;
    const Context &ctx = pass == 1 ? second : first;
    const size_t off = trial == 1 ? 9 : 8;
    auto pos = [&](size_t i) { return off + i / cols * pitch + i % cols * step; };
    auto other = [&](size_t i) { return pos(i) + (split ? cols : 0); };
    for (size_t i = 0; i < n; ++i) {
      // Sweep every BF16 bit pattern in turn in gate, up and dy. The other
      // operand values exercise both rounding points with non-power-of-two factors.
      // Finally set up = dy = 1 so y and dup expose the rounded activation directly.
      x.host[pos(i)] = gx.host[8+i] = (pass == 0 || pass == 3) ? Word(i) : Word(0xbf00 + i % 288);
      (split ? x : u).host[other(i)] = gu.host[8+i] =
          pass == 3 ? Word(0x3f80) : pass == 1 ? Word(i) : Word(0x3f01 + i % 173);
      dy.host[pos(i)] = gd.host[8+i] =
          pass == 3 ? Word(0x3f80) : pass == 2 ? Word(i) : Word(0xbf03 + i % 127);
    }
    for (auto *s : {&x, &u, &dy, &gx, &gu, &gd, &y, &dg, &du}) s->upload();
    check(mcDeviceSynchronize());
    if (act) submit<contracts::Gelu>(ctx, {dense(gx), dense(activation)}, {true});
    else submit<contracts::Silu>(ctx, {dense(gx), dense(activation)});
    submit<contracts::Mul>(ctx, {dense(activation), dense(gu), dense(ry)});
    submit<contracts::Mul>(ctx, {dense(gd), dense(gu), dense(da)});
    submit<contracts::Mul>(ctx, {dense(gd), dense(activation), dense(ru)});
    if (act) submit<contracts::GeluBackward>(ctx, {dense(da), dense(gx), dense(rg)}, {true});
    else submit<contracts::SiluBackward>(ctx, {dense(da), dense(gx), dense(rg)});
    check(mcDeviceSynchronize());

    const auto count = launches;
    forward.run(ctx, forward_args(off));
    require(launches == count + 1 && last_stream == ctx.stream, "forward launch");
    // Rebind only dup on an otherwise packable call, then restore alignment.
    const size_t shift = !split && trial == 2 ? 1 : 0;
    backward.run(ctx, backward_args(off, shift));
    require(launches == count + 2 && last_stream == ctx.stream, "backward launch");
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    auto ey = y.host, eg = dg.host, eu = du.host;
    const auto gy = ry.read(), gg = rg.read(), gup = ru.read();
    for (size_t i = 0; i < n; ++i) {
      ey[pos(i)] = gy[8+i];
      eg[pos(i)] = gg[8+i];
      (split ? eg : eu)[other(i) + shift] = gup[8+i];
    }
    require(x.read() == x.host && u.read() == u.host && dy.read() == dy.host, "input mutation");
    const auto compare = [&](const char *name, const Storage &s, const std::vector<Word> &gold) {
      const auto actual = s.read();
      if (actual == gold) return;
      size_t count = 0;
      for (size_t i = 0; i < gold.size(); ++i)
        if (actual[i] != gold[i] && ++count <= 8)
          std::cerr << name << " act=" << act << " width=" << cols << " pass=" << pass
                    << " index=" << i << " expected=" << gold[i] << " actual=" << actual[i] << '\n';
      throw std::runtime_error("output or canary mismatch: " + std::to_string(count));
    };
    compare("y", y, ey);
    compare("dgate", dg, eg);
    compare("dup", du, eu);
  }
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
  for (int act : {0, 1}) {
    exercise(registry, first, second, act, 256, 256, false, false);
    exercise(registry, first, second, act, 256, 256, true, false);
    exercise(registry, first, second, act, 256, 257, true, false);
    // Partial final row groups, both sides of the grouping boundary and
    // independently shifted rows in a single odd-width allocation.
    exercise(registry, first, second, act, 1025, 128, true, false);
    exercise(registry, first, second, act, 173, 384, false, false);
    exercise(registry, first, second, act, 131, 512, true, false);
    exercise(registry, first, second, act, 129, 520, false, false);
    exercise(registry, first, second, act, 7, 10241, true, false);
    exercise(registry, first, second, act, 3, 13, false, true);
    for (size_t tail = 1; tail <= 7; ++tail)
      exercise(registry, first, second, act, 1, 1024 + tail, false, false);
    exercise(registry, first, second, act, 65537, 1, false, false);
  }
  exercise(registry, first, second, 0, 33, 2048, false, false);
  exercise(registry, first, second, 0, 33, 12288, false, false);
  exercise(registry, first, second, 0, 33, 12288, true, false);
  std::cout << "MetaX gated activation passed: launches=" << launches << '\n';
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
