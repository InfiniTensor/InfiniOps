#include "reference.h"
#include <infini/ops/local_providers.h>
#include <limits>

namespace {
unsigned launches = 0;
bool inject = false;
mcStream_t last_stream{};
} // namespace

// Only the local provider's direct submissions pass through this wrapper.
// mcDNN is linked dynamically. Leave the production and timing paths alone.
extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **, size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args,
                                            size_t bytes, mcStream_t stream) {
  ++launches;
  last_stream = stream;
  if (inject) block = dim3(0);
  return __real_mcLaunchKernel(fn, grid, block, args, bytes, stream);
}

namespace {
using namespace softmax_test;

template<class T> struct Allocation {
  std::unique_ptr<void, decltype(&mcFree)> data{nullptr, mcFree};
  std::vector<T> initial;
  explicit Allocation(size_t n) : initial(n + 2, encode<T>(-39.f)) {
    void *p = nullptr;
    check(mcMalloc(&p, bytes()));
    data.reset(p);
  }
  size_t bytes() const { return initial.size() * sizeof(T); }
  T *ptr() const { return static_cast<T *>(data.get()); }
  void upload() const { check(mcMemcpy(ptr(), initial.data(), bytes(), mcMemcpyHostToDevice)); }
  std::vector<T> read() const {
    auto values = initial;
    check(mcMemcpy(values.data(), ptr(), bytes(), mcMemcpyDeviceToHost));
    return values;
  }
  void unchanged() const { require(!memcmp(read().data(), initial.data(), bytes()), "buffer changed"); }
};

template<class T>
void exercise(const sdk::Registry &reg, Context ctx, size_t w) {
  constexpr size_t n = 11;
  const bool direct = (256 <= w && w <= 1025) || w == 4096;
  Rows<T> rows(n, w, true);
  if (direct) {
    // A finite dot and two finite gradients whose difference can exceed
    // FLT_MAX. Both mathematical outputs fit the destination type.
    const float large = sizeof(T) == 4 ? std::numeric_limits<float>::max() : 0x1.fep127f;
    std::fill_n(rows.saved.begin()+8*w, w, T{});
    rows.saved[8*w] = encode<T>(0.75f);
    rows.saved[9*w-1] = encode<T>(0.25f);
    rows.grad[8*w] = encode<T>(large);
    rows.grad[9*w-1] = encode<T>(-large);
  }
  const auto view = [&](T *ptr) { return Tensor(ptr, {n,w}, rows.type, ctx.device); };
  Allocation<T> g(n*w), y(n*w), o(n*w);
  const Policy rows_policy{std::string("metax.maca.softmax_backward.rows:") + Op::hash};
  const Op::Args inputs{view(g.ptr()), view(y.ptr()), view(o.ptr())};
  require(bool(reg.can_prepare<Op>(ctx, inputs, {1}, rows_policy)) == direct, "row variant scope");
  auto fallback = reg.prepare<Op>(ctx, inputs, {1});
  require(fallback.provider_id() == std::string("metax.mcdnn.softmax_backward:") + Op::hash, "default backward");
  auto plan = reg.prepare<Op>(ctx, inputs, {1}, direct ? rows_policy : Policy{});
  require(!plan.workspace_size_in_bytes(), "workspace");
  require(!reg.can_prepare<Op>(ctx, {view(g.ptr()), view(y.ptr()), view(y.ptr())}, {1}), "alias");
  require(!plan.run_if_supported(ctx, {view(g.ptr()), view(y.ptr()), view(g.ptr()+1)}, {1}),
          "partial alias");
  const Op::Args args{view(g.ptr()), view(y.ptr()), view(o.ptr())};
  for (int axis : {-3, 0, 2})
    require(!reg.can_prepare<Op>(ctx, args, {axis}), "axis");
  require(!plan.run_if_supported(ctx, args, {-1}), "changed attributes");
  Tensor strided(g.ptr(), {n,w}, rows.type, ctx.device, {1, long(n)});
  require(!reg.can_prepare<Op>(ctx, {strided, args.output, args.grad_input}, {1}), "strided");
  Tensor mismatch(y.ptr(), {n,w-1}, rows.type, ctx.device);
  require(!reg.can_prepare<Op>(ctx, {args.grad_output, mismatch, args.grad_input}, {1}), "shape");

  if (w == 4096) {
    o.upload();
    check(mcDeviceSynchronize());
    mcCtx_t primary{}, alternate{};
    check(mcCtxGetCurrent(&primary));
    check(mcCtxCreate(&alternate, 0, ctx.device.index()));
    {
      Stream other;
      check(mcCtxSetCurrent(primary));
      auto foreign = ctx;
      foreign.stream = other.value;
      require(!reg.can_prepare<Op>(foreign, args, {1}), "foreign stream prepare");
      require(!plan.run_if_supported(foreign, args, {1}), "foreign stream execution");
      check(mcCtxSetCurrent(alternate));
    }
    check(mcCtxDestroy(alternate));
    check(mcCtxSetCurrent(primary));
    check(mcGetLastError());
    inject = true;
    bool rejected = false;
    try { plan.call(ctx, args); }
    catch (const std::runtime_error &) { rejected = true; }
    inject = false;
    require(rejected && mcGetLastError() != mcSuccess, "launch failure not propagated");
    o.unchanged();
    std::cout << "foreign stream and launch failure rejected" << std::endl;
  }

  for (size_t offset : {0, 1}) {
    if (offset) ctx.stream = nullptr;
    std::copy(rows.grad.begin(), rows.grad.end(), g.initial.begin()+offset);
    std::copy(rows.saved.begin(), rows.saved.end(), y.initial.begin()+offset);
    g.upload();
    y.upload();
    o.upload();
    check(mcDeviceSynchronize());
    launches = 0;
    plan.call(ctx, {view(g.ptr()+offset), view(y.ptr()+offset), view(o.ptr()+offset)});
    require(launches == unsigned(direct), "unexpected route");
    require(!direct || last_stream == ctx.stream, "wrong stream");
    check(mcStreamQuery(static_cast<mcStream_t>(ctx.stream)));
    g.unchanged();
    y.unchanged();
    auto values = o.read();
    if (offset) require(values.front() == o.initial.front(), "leading guard");
    require(values[n*w+offset] == o.initial.back(), "trailing guard");
    std::cout << "bytes=" << sizeof(T) << " width=" << w << " offset=" << offset
              << " launches=" << launches;
    rows.verify(values.data()+offset);
  }
}

// Two exactly representable probabilities straddle waves. Alternate normal
// and FP64 retry rows, and check the sign of every masked gradient.
template<class T>
void masked_tail(const sdk::Registry &reg, Context ctx, size_t w) {
  constexpr size_t n = 17;
  const size_t count = n*w;
  Allocation<T> g(count), y(count), o(count);
  const auto view = [&](T *p) { return Tensor(p, {n,w}, Rows<T>::type, ctx.device); };
  const Policy rows{std::string("metax.maca.softmax_backward.rows:") + Op::hash};
  const Op::Args aligned{view(g.ptr()), view(y.ptr()), view(o.ptr())};
  auto plan = reg.prepare<Op>(ctx, aligned, {-1}, rows);
  for (unsigned mask : {1u, 2u, 4u, 5u}) {
    const unsigned dg = mask & 1, dy = (mask >> 1) & 1, dx = mask >> 2;
    auto expected = o.initial;
    for (size_t r = 0; r < n; ++r) {
      const float scale = r % 2 ? 0x1p118f : 1.f;
      for (size_t j = 0; j < w; ++j) {
        const size_t i = r*w+j;
        const bool first = j == (w == 1025 ? 64 : 63), last = j == w-1;
        g.initial[dg+i] = encode<T>((first ? 4.f : last ? -2.f : 0.f) * scale);
        y.initial[dy+i] = encode<T>(first || last ? .5f : 0.f);
        // dot = scale, so masked columns multiply +0 by a negative value.
        expected[dx+i] = encode<T>((first ? 1.5f : last ? -1.5f : -0.f) * scale);
      }
    }
    // A single accumulator at stride 64 would lose the contribution at 64
    // before cancellation. The original per-thread order gives dot == 1.
    const size_t stride = w == 4096 ? 256 : 128;
    for (size_t j = 0; j < w; ++j) {
      const float grad = j == 0 ? 0x1p28f : j == stride ? -0x1p28f : j == 64 ? 4.f : 0.f;
      const float prob = (j == 0 || j == stride || j == 64 || j == w-1) ? .25f : 0.f;
      g.initial[dg+j] = encode<T>(grad);
      y.initial[dy+j] = encode<T>(prob);
      expected[dx+j] = encode<T>(prob * (grad - 1.f));
    }
    g.upload();
    y.upload();
    o.upload();
    check(mcDeviceSynchronize());
    auto bound = ctx;
    if (dy || dx) bound.stream = nullptr;
    launches = 0;
    plan.call(bound, {view(g.ptr()+dg), view(y.ptr()+dy), view(o.ptr()+dx)});
    require(launches == 1 && last_stream == bound.stream, "masked tail dispatch");
    check(mcStreamQuery(static_cast<mcStream_t>(bound.stream)));
    g.unchanged();
    y.unchanged();
    require(!memcmp(expected.data(), o.read().data(), o.bytes()), "masked tail bits or guards");
  }
  std::cout << "masked tail bytes=" << sizeof(T) << " width=" << w << " passed" << std::endl;
}

void half_fallback(const sdk::Registry &reg, const Context &ctx) {
  constexpr size_t w = 4096;
  Allocation<uint16_t> g(w), y(w), o(w);
  std::fill_n(g.initial.begin(), w, 0);
  std::fill_n(y.initial.begin(), w, 0);
  g.initial[0] = 0x3c00; // 1
  y.initial[0] = y.initial[w-1] = 0x3800; // 0.5
  g.upload();
  y.upload();
  o.upload();
  check(mcDeviceSynchronize());
  const auto view = [&](auto &a) { return Tensor(a.ptr(), {w}, DataType::kFloat16, ctx.device); };
  const Op::Args args{view(g), view(y), view(o)};
  launches = 0;
  reg.prepare<Op>(ctx, args, {-1}).call(ctx, args);
  require(!launches, "FP16 should use mcDNN");
  const auto out = o.read();
  require(out[0] == 0x3400 && out[w-1] == 0xb400, "FP16 fallback endpoints");
  for (size_t j = 1; j < w-1; ++j) require(!(out[j] & 0x7fff), "FP16 fallback zeros");
  std::cout << "FP16 fallback passed" << std::endl;
}

void empty(const sdk::Registry &reg, const Context &ctx) {
  Tensor zero(nullptr, {0,4096}, DataType::kFloat32, ctx.device);
  const Op::Args args{zero, zero, zero};
  launches = 0;
  reg.prepare<Op>(ctx, args, {-1}).call(ctx, args);
  require(!launches, "empty launch");
}
} // namespace

void check_completion(const infini::ops::sdk::Registry &, infini::ops::Context);

#ifdef INFINIOPS_TEST_METAX_SOFTMAX_BACKWARD_VISION
void check_vision(const infini::ops::sdk::Registry &, infini::ops::Context,
                  unsigned &, mcStream_t &);
#endif

int main() {
  using namespace softmax_test;
  int count = 0;
  check(mcGetDeviceCount(&count));
  require(count == 1, "isolate one MetaX device");
  check(mcSetDevice(0));
  infini::rt::set_runtime_device_type(Device::Type::kMetax);
  Stream s;
  Context ctx(Device(Device::Type::kMetax, 0));
  ctx.stream = s.value;
  sdk::Registry reg;
  sdk::register_local_providers(reg);
  reg.freeze();
  check_completion(reg, ctx);
#ifdef INFINIOPS_TEST_METAX_SOFTMAX_BACKWARD_VISION
  check_vision(reg, ctx, launches, last_stream);
#endif
  empty(reg, ctx);
  half_fallback(reg, ctx);
  for (size_t w : {1023, 1024, 1025, 4096}) {
    masked_tail<uint16_t>(reg, ctx, w);
    masked_tail<float>(reg, ctx, w);
  }
  for (size_t w : {255, 256, 316, 330, 360, 362, 384, 385, 577, 640, 641,
                   1024, 1025, 1026, 4095, 4096, 4097}) {
    exercise<uint16_t>(reg, ctx, w);
    exercise<float>(reg, ctx, w);
  }
}
