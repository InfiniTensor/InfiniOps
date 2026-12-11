// Public installed SDK only. Shared spatial suites own independent math
// goldens; this program checks old/new bit identity and execution protocols.
#include "lm_nvidia_fixture.h"
#include <cstring>
#include <string_view>
#if __has_include(<infini/ops/contracts/pad_constant.h>)
#include <infini/ops/functional.h>
#define INFINIOPS_TEST_MODERN_SPATIAL 1
#endif
using namespace infini::ops;
using namespace lm_nvidia_test;
namespace {
template <class T> bool bits(const std::vector<T> &a, const std::vector<T> &b) {
  return a.size() == b.size() && (a.empty() || !std::memcmp(a.data(), b.data(), a.size() * sizeof(T)));
}
template <class Key, class... Args>
void old_call(Stream &stream, const Args &...args) {
  Handle handle;
  handle.set_stream(stream.value);
  Key::Call(handle, configuration<Key>(), args...);
  stream.sync();
}
template <class T> void operators(Stream &s) {
  const std::vector<float> input{-.75f, -.5f, -.25f, 0, .25f, .5f};
  Buffer<T> x(s, host_values<T>(input)), pad(s, 24), resize(s, 15), w(s, host_values<T>({.5f, -.25f})),
      bias(s, host_values<T>({.125f})), conv(s, 5);
  const auto src = x.view({2, 3}), padded = pad.view({4, 6}),
      image = x.view({1, 1, 2, 3}), resized = resize.view({1, 1, 3, 5}),
      sequence = x.view({1, 1, 6}), weight = w.view({1, 1, 2}), convolved = conv.view({1, 1, 5});
  const std::optional<Tensor> b{bias.view({1})};
  old_call<Pad>(s, src, std::vector<int64_t>{1, 2, 1, 1}, std::string("constant"), std::optional<double>{-.5}, padded);
  const auto old_pad = pad.download();
  old_call<Convolution>(s, sequence, weight, b, std::vector<int64_t>{1}, std::vector<int64_t>{0},
      std::vector<int64_t>{1}, false, std::vector<int64_t>{0}, int64_t{1}, convolved);
  const auto old_conv = conv.download();
  old_call<UpsampleBilinear2d>(s, image, std::vector<int64_t>{3, 5}, false, std::optional<double>{}, std::optional<double>{}, resized);
  const auto old_resize = resize.download();
#ifdef INFINIOPS_TEST_MODERN_SPATIAL
  using P = contracts::PadConstant;
  using C = contracts::Convolution;
  using R = contracts::ResizeBilinear2d;
  Context ctx(src.device()); ctx.stream = s.value;
  const P::Attrs pa{{1, 2, 1, 1}, -.5};
  const C::Attrs ca{{1}, {0}, {1}, 1};
  auto pp = functional::prepare_pad_constant_args(ctx, {src, padded}, pa);
  auto cp = functional::prepare_convolution_args(ctx, {sequence, weight, b, convolved}, ca);
  auto rp = functional::prepare_resize_bilinear2d_args(ctx, {image, resized});
  require(pp.capture_safe() && cp.capture_safe() && rp.capture_safe(), "spatial capture capability changed");
  require(!pp.workspace_size_in_bytes() && !cp.workspace_size_in_bytes() && !rp.workspace_size_in_bytes(),
          "spatial execution unexpectedly requires workspace");
  pad.poison(); conv.poison(); resize.poison();
  pp.run(ctx, {src, padded}); cp.run(ctx, {sequence, weight, b, convolved}); rp.run(ctx, {image, resized});
  require(bits(pad.download(), old_pad) && bits(conv.download(), old_conv) && bits(resize.download(), old_resize),
          "modern spatial output differs from the pinned old entry");
  Buffer<T> rx(s, host_values<T>(input)), rw(s, host_values<T>({.5f, -.25f})), rb(s, host_values<T>({.125f})),
      rout(s, 24), rconv(s, 5), rresize(s, 15);
  pp.run(ctx, {rx.view({2, 3}), rout.view({4, 6})});
  cp.run(ctx, {rx.view({1, 1, 6}), rw.view({1, 1, 2}), rb.view({1}), rconv.view({1, 1, 5})});
  rp.run(ctx, {rx.view({1, 1, 2, 3}), rresize.view({1, 1, 3, 5})});
  require(bits(rout.download(), old_pad) && bits(rconv.download(), old_conv) && bits(rresize.download(), old_resize),
          "spatial plans retained prepared tensor addresses");
  auto changed = input; for (auto &v : changed) v = -v;
  rx.upload(host_values<T>(changed));
  old_call<Convolution>(s, rx.view({1, 1, 6}), weight, b, std::vector<int64_t>{1}, std::vector<int64_t>{0},
      std::vector<int64_t>{1}, false, std::vector<int64_t>{0}, int64_t{1}, convolved);
  cp.run(ctx, {rx.view({1, 1, 6}), rw.view({1, 1, 2}), rb.view({1}), rconv.view({1, 1, 5})});
  require(bits(rconv.download(), conv.download()), "convolution plan ignored live input contents");
  const auto saved = rconv.download(); bool rejected = false;
  try { cp.run(ctx, {rx.view({1, 1, 6}), rw.view({1, 1, 2}), rb.view({1}), rconv.view({1, 1, 5})}, {{2}, {0}, {1}, 1}); }
  catch (const std::invalid_argument &) { rejected = true; }
  require(rejected && bits(rconv.download(), saved), "convolution attribute rejection wrote output");
  auto identity = functional::prepare_pad_constant_args(ctx, {src, src}, {{0, 0}, 0});
  identity.run(ctx, {src, src});
  require(bits(x.download(), host_values<T>(input)), "identity padding changed exact aliased input");
  const R::Args rargs{image, resized};
  require(bool(R::validate(ctx, rargs, {false, 2., {}}, false)) &&
          !sdk::global_registry().can_prepare<R>(ctx, rargs, {false, 2., {}}),
          "bilinear public scale declaration was confused with native support");
#endif
}

void double_pad(Stream &s) {
  Buffer<double> x(s, std::vector<double>{1., -2.}), out(s, 4);
  old_call<Pad>(s, x.view({2}), std::vector<int64_t>{1, 1}, std::string("constant"), std::optional<double>{-0.0}, out.view({4}));
  const auto expected = out.download();
  require(std::signbit(expected.front()) && std::signbit(expected.back()), "old double pad lost signed-zero fill");
#ifdef INFINIOPS_TEST_MODERN_SPATIAL
  Context ctx(x.view({2}).device()); ctx.stream = s.value;
  auto plan = functional::prepare_pad_constant_args(ctx, {x.view({2}), out.view({4})}, {{1, 1}, -0.0});
  out.poison(); plan.run(ctx, {x.view({2}), out.view({4})});
  require(bits(out.download(), expected), "modern double padding lost bit identity");
  bool rejected = false;
  try { plan.run(ctx, {x.view({2}), out.view({4})}, {{1, 1}, 0.0}); }
  catch (const std::invalid_argument &) { rejected = true; }
  require(rejected && bits(out.download(), expected), "signed-zero attribute change was not rejected before writes");
#endif
}

void missing_bicubic(Stream &s) {
  Buffer<float> x(s, std::vector<float>{1, 2, 3, 4}), out(s, 9);
  Config fixed; fixed.set_implementation_index(0);
  const auto input = x.view({1, 1, 2, 2}), output = out.view({1, 1, 3, 3});
  const std::vector<int64_t> shape{3, 3};
  const std::optional<double> scale;
  const auto rejects = [](std::string_view expected, const auto &invoke) {
    try { invoke(); }
    catch (const std::invalid_argument &error) {
      return error.what() == expected;
    }
    return false;
  };
  const Config automatic = Config::Automatic();
  require(!UpsampleBicubic2d::CanMake(automatic, input, shape, false, scale, scale, output),
          "frozen bicubic automatic support expanded");
  constexpr auto inactive = "requested operator implementation is not active";
  require(rejects(inactive, [&] {
    (void)UpsampleBicubic2d::CanMake(fixed, input, shape, false, scale, scale, output);
  }), "bicubic explicit-slot CanMake changed");
  Handle handle; handle.set_stream(s.value);
  const auto check_unavailable = [&](const Config &config, std::string_view expected) {
    require(rejects(expected, [&] {
      (void)UpsampleBicubic2d::Make(config, input, shape, false, scale, scale, output);
    }), "bicubic Make rejection changed");
    require(rejects(expected, [&] {
      UpsampleBicubic2d::Call(handle, config, input, shape, false, scale, scale, output);
    }), "bicubic Call rejection changed");
  };
  check_unavailable(fixed, inactive);
  check_unavailable(automatic, "no active operator implementation supports these parameters");
  for (auto v : out.download()) require(std::isnan(v), "bicubic rejection wrote output");
}

#ifdef INFINIOPS_TEST_MODERN_SPATIAL
void mixed_graph(Stream &s) {
  Buffer<float> x(s, std::vector<float>{1, 2, 3, 4}), weight(s, std::vector<float>{2}), bias(s, std::vector<float>{.25}),
      padded(s, 16), convolved(s, 16), out(s, 9), reference_pad(s, 16), reference_conv(s, 16), reference_out(s, 9);
  const auto input = x.view({1, 1, 2, 2}), p = padded.view({1, 1, 4, 4}),
      c = convolved.view({1, 1, 4, 4}), y = out.view({1, 1, 3, 3}), w = weight.view({1, 1, 1, 1});
  const std::optional<Tensor> b{bias.view({1})};
  const auto reference = [&] {
    old_call<Pad>(s, input, std::vector<int64_t>{1, 1, 1, 1}, std::string("constant"), std::optional<double>{0}, reference_pad.view({1, 1, 4, 4}));
    old_call<Convolution>(s, reference_pad.view({1, 1, 4, 4}), w, b, std::vector<int64_t>{1, 1}, std::vector<int64_t>{0, 0},
        std::vector<int64_t>{1, 1}, false, std::vector<int64_t>{0, 0}, int64_t{1}, reference_conv.view({1, 1, 4, 4}));
    old_call<UpsampleBilinear2d>(s, reference_conv.view({1, 1, 4, 4}), std::vector<int64_t>{3, 3}, false,
        std::optional<double>{}, std::optional<double>{}, reference_out.view({1, 1, 3, 3}));
    return reference_out.download();
  };
  auto expected = reference();
  Context ctx(input.device()); ctx.stream = s.value;
  auto pp = functional::prepare_pad_constant_args(ctx, {input, p}, {{1, 1, 1, 1}, 0});
  auto cp = functional::prepare_convolution_args(ctx, {p, w, b, c}, {{1, 1}, {0, 0}, {1, 1}, 1});
  auto rp = functional::prepare_resize_bilinear2d_args(ctx, {c, y});
  require(pp.capture_safe() && cp.capture_safe() && rp.capture_safe(), "mixed spatial graph lost capture eligibility");
  s.sync(); cudaGraph_t graph{}; cudaGraphExec_t executable{};
  cuda_check(cudaStreamBeginCapture(s.value, cudaStreamCaptureModeThreadLocal), "begin spatial graph");
  try { pp.run(ctx, {input, p}); cp.run(ctx, {p, w, b, c}); rp.run(ctx, {c, y});
    cuda_check(cudaStreamEndCapture(s.value, &graph), "end spatial graph"); }
  catch (...) { cudaGraph_t abandoned{}; cudaStreamEndCapture(s.value, &abandoned); if (abandoned) cudaGraphDestroy(abandoned); throw; }
  try {
    for (const auto *buffer : {&padded, &convolved, &out})
      for (float v : buffer->download()) require(std::isnan(v), "spatial capture executed a kernel");
    cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0), "instantiate spatial graph");
    cuda_check(cudaGraphLaunch(executable, s.value), "launch spatial graph");
    require(bits(out.download(), expected), "mixed graph differs from old eager chain");
    x.upload(std::vector<float>{-1, -2, -3, -4}); expected = reference();
    for (int i = 0; i < 3; ++i) {
      cuda_check(cudaGraphLaunch(executable, s.value), "replay spatial graph");
      require(bits(out.download(), expected), "spatial graph did not read changed input contents");
    }
    Buffer<float> other(s, std::vector<float>{9, 8, 7, 6}), op(s, 16), oc(s, 16), oy(s, 9);
    pp.run(ctx, {other.view({1, 1, 2, 2}), op.view({1, 1, 4, 4})});
    cp.run(ctx, {op.view({1, 1, 4, 4}), w, b, oc.view({1, 1, 4, 4})});
    rp.run(ctx, {oc.view({1, 1, 4, 4}), oy.view({1, 1, 3, 3})});
    s.sync();
    cuda_check(cudaGraphLaunch(executable, s.value), "replay original spatial bindings");
    require(bits(out.download(), expected), "eager address rebinding changed an existing graph");
  } catch (...) { if (executable) cudaGraphExecDestroy(executable); cudaGraphDestroy(graph); throw; }
  cuda_check(cudaGraphExecDestroy(executable), "destroy spatial executable");
  cuda_check(cudaGraphDestroy(graph), "destroy spatial graph");
}
#endif
} // namespace
int main() {
  try {
    cuda_check(cudaSetDevice(0), "select spatial test device");
    Suite suite;
    suite.run("spatial_f32", [&] { operators<float>(suite.stream); });
    suite.run("spatial_f16", [&] { operators<__half>(suite.stream); });
    suite.run("spatial_bf16", [&] { operators<__nv_bfloat16>(suite.stream); });
    suite.run("pad_f64_signed_zero", [&] { double_pad(suite.stream); });
    suite.run("bicubic_frozen_rejection", [&] { missing_bicubic(suite.stream); });
#ifdef INFINIOPS_TEST_MODERN_SPATIAL
    suite.run("prepared_mixed_spatial_graph", [&] { mixed_graph(suite.stream); });
    require(suite.passed.size() + suite.failed.size() == 6, "modern spatial case inventory changed");
#else
    require(suite.passed.size() + suite.failed.size() == 5, "old spatial case inventory changed");
#endif
    std::cout << "SUMMARY spatial_protocol_passed=" << suite.passed.size() << " failed=" << suite.failed.size()
              << " independent_math_goldens=public_shared_suites full_sdk_qualified=false\n";
    return suite.failed.empty() ? 0 : 1;
  } catch (const std::exception &e) { std::cerr << "FATAL " << e.what() << '\n'; return 2; }
}
