// Standalone co-installation test. Build as device code to exercise the
// existing DTK inline kernel without any external historical sources.
#include <cuda_runtime.h>
#include "tests/devices/cuda_eager_fixture.h"
#include "providers/common/cuda_style/copy/inline.cuh"
#include "providers/hygon/dtk/copy/head128.cuh"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Op = contracts::Copy;
using Word = std::uint16_t;
const Policy fast{"hygon.dtk.copy.repeat_heads"};
const Policy vendor{std::string("hygon.aten.copy:") + Op::hash};
const Op::Attrs attr{false};
constexpr auto bf = DataType::kBFloat16;

struct Storage {
  std::vector<Word> host;
  std::unique_ptr<void, decltype(&cudaFree)> gpu{nullptr, cudaFree};
  explicit Storage(size_t n) : host(n + 64, 0xcafe) {
    void *p = nullptr;
    checked(cudaMalloc(&p, bytes()));
    gpu.reset(p);
  }
  size_t bytes() const { return host.size() * sizeof(Word); }
  Word *ptr(size_t offset) { return static_cast<Word *>(gpu.get()) + offset; }
  void upload() { checked(cudaMemcpy(gpu.get(), host.data(), bytes(), cudaMemcpyHostToDevice)); }
  void verify(const std::vector<Word> &expected) const {
    std::vector<Word> got(host.size());
    checked(cudaMemcpy(got.data(), gpu.get(), bytes(), cudaMemcpyDeviceToHost));
    require(got == expected, "bit pattern or guard changed");
  }
};

struct Batch {
  size_t h, t, g, off;
  bool thd;
  Storage x, y, tmp;
  std::vector<Word> ref;

  Batch(size_t h, size_t t, bool thd, size_t off = 8, size_t g = 4)
      : h(h), t(t), g(g), off(off), thd(thd), x(h*t*128), y(h*g*t*128),
        tmp(h*t*128), ref(y.host) {
    for (size_t i = 0; i < h*t*128; ++i)
      x.host[i + off] = static_cast<Word>(i * 539 + off + i / 65536);
    for (size_t head = 0; head < h; ++head)
      for (size_t token = 0; token < t; ++token)
        for (size_t group = 0; group < g; ++group) {
          size_t src = thd ? token*h + head : head*t + token;
          size_t dst = (head*g + group)*t + token;
          std::copy_n(x.host.data() + off + src*128, 128, ref.data() + off + dst*128);
        }
    x.upload();
    reset();
  }
  void reset() {
    y.upload();
    checked(cudaStreamSynchronize(nullptr)); // finish all setup before nonblocking streams
  }
  void verify() { x.verify(x.host); y.verify(ref); }
  Op::Args args(Device d) {
    using S = Tensor::Stride;
    Tensor::Shape shape{1,h,g,t,128};
    return {Tensor(x.ptr(off), shape, bf, d,
                   {S(h*t*128), S(thd ? 128 : t*128), 0, S(thd ? h*128 : 128), 1}),
            Tensor(y.ptr(off), shape, bf, d)};
  }
};

void sync(Context ctx) { checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream))); }

void test(Context ctx, cudaStream_t other, size_t h, size_t t, bool thd) {
  auto &reg = sdk::global_registry();
  Batch first(h,t,thd), second(h,t,thd,16);
  auto stream = ctx.stream;
  for (auto &policy : {vendor, fast}) {
    auto plan = reg.prepare<Op>(ctx, first.args(ctx.device), attr, policy);
    require(plan.provider_id() == policy.provider_id, "provider mismatch");
    for (auto *p : {&first, &second, &first}) {
      ctx.stream = p == &first ? stream : other;
      p->reset();
      plan.run(ctx, p->args(ctx.device));
      sync(ctx);
      p->verify();
    }
    std::cout << "PASS " << h << " " << t << " " << thd << " " << plan.provider_id()
              << " rebind ABA 3/3" << std::endl;
  }
}


// A real four-dimensional clone shape from the same training profile.
// The D128 transpose remains outside the grouped-copy specialization.
void control(Context ctx) {
  constexpr size_t h = 32, t = 333;
  auto &reg = sdk::global_registry();
  Batch b(h, t, false, 8, 1);
  for (size_t i = 0; i < t; ++i)
    for (size_t j = 0; j < h; ++j)
      std::copy_n(b.x.host.data() + 8 + (j*t+i)*128, 128,
                  b.ref.data() + 8 + (i*h+j)*128);
  Op::Args a{Tensor(b.x.ptr(8), {1,t,h,128}, bf, ctx.device, {t*h*128,128,t*128,1}),
             Tensor(b.y.ptr(8), {1,t,h,128}, bf, ctx.device)};
  require(!reg.can_prepare<Op>(ctx,a,attr,fast), "D128 route shadowed");
  auto layout = movement::inline_copy_layout(a.input,a.out);
  require(layout && hygon::launch_head128(*layout,static_cast<cudaStream_t>(ctx.stream),a),
          "missing dev D128 route");
  sync(ctx);
  b.verify();
  b.reset();
  reg.prepare<Op>(ctx,a,attr,vendor).run(ctx,a);
  sync(ctx);
  b.verify();
  std::cout << "PASS 4D D128 existing transpose and vendor" << std::endl;
}

void fp32(Context ctx) {
  Storage x(2*19*35), y(2*19*33);
  auto ref = y.host;
  for (size_t i = 0; i < x.host.size(); ++i)
    x.host[i] = static_cast<Word>(i * 1777);
  for (size_t i = 0; i < 19; ++i)
    for (size_t j = 0; j < 33; ++j)
      std::copy_n(x.host.data() + 10 + 2*(35*i+j), 2, ref.data() + 10 + 2*(19*j+i));
  x.upload();
  y.upload();
  checked(cudaStreamSynchronize(nullptr));
  constexpr auto fp = DataType::kFloat32;
  Op::Args a{Tensor(x.ptr(10), {33,19}, fp, ctx.device, {1,35}),
             Tensor(y.ptr(10), {33,19}, fp, ctx.device)};
  auto &reg = sdk::global_registry();
  require(!reg.can_prepare<Op>(ctx,a,attr,fast), "FP32 accepted");
  reg.prepare<Op>(ctx,a,{true},vendor).run(ctx,a);
  sync(ctx);
  x.verify(x.host);
  y.verify(ref);
  std::cout << "PASS FP32 padded source transpose with nonblocking hint" << std::endl;
}

void negative(Context ctx) {
  auto &reg = sdk::global_registry();
  Batch first(8,333,true), shifted(8,333,true,9), fewer(8,333,true,8,2);
  Batch small(8,255,false), large(8,2049,true), odd(7,333,true);
  auto a = first.args(ctx.device), b = shifted.args(ctx.device);
  const auto d = ctx.device;
  auto plan = reg.prepare<Op>(ctx, a, attr, fast);
  auto native = reg.prepare<Op>(ctx, a, attr, vendor);
  for (auto item : {Op::Args{b.input,a.out}, Op::Args{a.input,b.out}, b}) {
    require(!plan.run_if_supported(ctx, item, attr), "misaligned packet");
    require(!reg.can_prepare<Op>(ctx, item, attr, fast), "prepared misaligned packet");
  }
  Context missing(d);
  require(!plan.run_if_supported(missing, a, attr), "missing stream");
  require(!native.run_if_supported(missing, a, attr), "vendor missing stream");
  Op::Args overlap{a.input, Tensor(first.x.ptr(9), a.out.shape(), bf, d)};
  for (auto *p : {&plan,&native})
    require(!p->run_if_supported(ctx, overlap, attr), "partial alias");
  Op::Args dense{a.out, a.out};
  require(!reg.can_prepare<Op>(ctx, dense, attr, fast), "dense group accepted");
  reg.prepare<Op>(ctx, dense, attr, vendor).run(ctx,dense);
  Op::Args bad{a.input, Tensor(first.y.ptr(8), a.out.shape(), DataType::kFloat32, d)};
  for (const auto &policy : {fast, vendor})
    require(!reg.can_prepare<Op>(ctx, bad, attr, policy), "implicit cast");
  Op::Args padded{a.input, Tensor(first.y.ptr(8), {1,8,4,333,128}, bf, d, {0,4*333*129,333*129,129,1})};
  for (const auto &policy : {fast, vendor})
    require(!reg.can_prepare<Op>(ctx, padded, attr, policy), "padded output");
  sync(ctx);
  first.x.verify(first.x.host);
  first.y.verify(first.y.host);
  shifted.y.verify(shifted.y.host);
  if (reg.has_default(Op::key, d.type())) {
    auto pref = reg.resolve_preference<Op>(ctx, fast);
    auto select = [&](const auto &) { return &pref; };
    require(!reg.can_replace<Op>(ctx, a, attr, fast), "retained replacement");
    auto now = reg.try_prepare_preferred<Op>(ctx, a, attr, select, true);
    require(now && now->provider_id() == fast.provider_id, "aligned immediate preference");
    auto retained = reg.prepare_preferred<Op>(ctx, a, attr, select);
    require(retained.provider_id() != fast.provider_id &&
            retained.run_if_supported(ctx, b, attr), "unaligned default rebind");
    sync(ctx);
    shifted.verify();
    shifted.reset();
  }
  for (auto *p : {&shifted,&fewer,&small,&large,&odd}) {
    auto args = p->args(d);
    require(!reg.can_prepare<Op>(ctx, args, attr, fast), "unexpected match");
    reg.prepare<Op>(ctx,args,attr,vendor).run(ctx,args);
    sync(ctx);
    p->verify();
  }
  std::cout << "PASS stream, offset, overlap, alias, group, dtype, padded destination, fallback\n";
}
} // namespace

int main(int argc, char **argv) try {
  int count = 0;
  checked(cudaGetDeviceCount(&count));
  require(count == 1, "single device required");
  checked(cudaSetDevice(0));
  Stream s, other;
  Context ctx(Device(Device::Type::kHygon, 0));
  ctx.stream = s.handle;
  std::cout << "streams " << s.handle << " " << other.handle << std::endl;
  std::string mode = argc > 1 ? argv[1] : "test";
  for (bool thd : {true,false}) {
    test(ctx, other.handle, 8, 333, thd);
    test(ctx, other.handle, 8, 498, thd);
    if (mode == "test") {
      test(ctx, other.handle, 4, 317, thd);
      test(ctx, other.handle, 16, 513, thd);
      test(ctx, other.handle, 8, 256, thd);
      test(ctx, other.handle, 8, 2048, thd);
    }
  }
  if (mode == "test") {
    negative(ctx);
    control(ctx);
    fp32(ctx);
  }
  std::cout << "PASS " << mode << std::endl;
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
