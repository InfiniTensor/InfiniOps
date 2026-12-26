#include <infini/ops/contracts/residual_rms_norm.h>
#include <infini/ops/contracts/residual_rms_norm_backward.h>
#include <infini/ops/provider_sdk.h>
#include "../cuda_device_fixture.h"
#include <cuda.h>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using F = contracts::ResidualRmsNorm;
using B = contracts::ResidualRmsNormBackward;
using Bits = std::uint16_t;
const std::string forward = "nvidia_cuda.nvidia.normalization.residual_rms_norm.rows";
const std::string backward = "nvidia_cuda.nvidia.normalization.residual_rms_norm_backward.rows";

float fp(Bits value) {
  std::uint32_t raw = std::uint32_t(value) << 16;
  float result;
  std::memcpy(&result, &raw, sizeof(result));
  return result;
}
Bits bf(float value) {
  std::uint32_t raw;
  std::memcpy(&raw, &value, sizeof(raw));
  return std::isnan(value) ? 0x7fc0 : Bits((raw + 0x7fff + ((raw >> 16) & 1)) >> 16);
}

template<class T = Bits>
struct Storage {
  std::vector<T> v;
  std::unique_ptr<void, decltype(&cudaFree)> mem{nullptr, cudaFree};
  explicit Storage(size_t n) : v(n + 2, T(0x5555)) {
    void *p = nullptr;
    checked(cudaMalloc(&p, bytes()));
    mem.reset(p);
  }
  size_t bytes() const { return v.size() * sizeof(T); }
  T *ptr(int offset = 1) const { return static_cast<T *>(mem.get()) + offset; }
  void upload() const { checked(cudaMemcpy(ptr(0), v.data(), bytes(), cudaMemcpyHostToDevice)); }
  std::vector<T> read() const {
    auto copy = v;
    checked(cudaMemcpy(copy.data(), ptr(0), bytes(), cudaMemcpyDeviceToHost));
    return copy;
  }
};

void exercise(size_t rows, size_t width, int mode, bool add, bool weight, bool special = false) {
  const auto &reg = sdk::global_registry();
  Stream first, second;
  Context ctx{Device(Device::Type::kNvidia, 0)};
  ctx.stream = first.handle;
  const size_t n = rows * width;
  Storage<> x(n), skip(n), sum(n), y(n), w(width), dy(n), ds(n), dx(n), dskip(n), dw(width);
  Storage<float> r(rows);
  constexpr auto type = DataType::kBFloat16;
  auto matrix = [&](void *p) { return Tensor(p, {rows, width}, type, ctx.device); };
  auto channel = [&](void *p) { return Tensor(p, {width}, type, ctx.device); };
  auto args = [&](int shift) {
    return F::Args{matrix(x.ptr(shift)), matrix(skip.ptr(shift)), channel(w.ptr(shift)),
                   matrix(sum.ptr(shift)), matrix(y.ptr(shift)),
                   Tensor(r.ptr(shift), {rows}, DataType::kFloat32, ctx.device)};
  };
  auto grad = [&](int shift) {
    const auto f = args(shift);
    B::Args b{matrix(dy.ptr(shift)), {}, f.sum, f.w, f.r, matrix(dx.ptr(shift)), matrix(dskip.ptr(shift)), {}};
    if (add) b.dsum.emplace(matrix(ds.ptr(shift)));
    if (weight) b.dw.emplace(channel(dw.ptr(shift)));
    return b;
  };
  const F::Attrs fv{1.e-6f, mode};
  const B::Attrs bv{fv.eps, mode};
  const auto f = args(1);
  const auto b = grad(1);
  auto pf = reg.prepare<F>(ctx, args(0), fv, {forward});
  auto pb = reg.prepare<B>(ctx, grad(0), bv, {backward});
  require(pf.provider_id() == forward && pb.provider_id() == backward, "wrong provider");
  require(!pf.workspace_size_in_bytes() && !pb.workspace_size_in_bytes(), "unexpected scratch");
  require(pf.capture_safe() && pb.capture_safe(), "graph eligibility");
  ctx.stream = second.handle;

  for (size_t c = 1; c <= width; ++c) w.v[c] = bf(mode ? .0078125f : 1.0078125f);
  for (size_t k = 1; k <= n; ++k) {
    x.v[k] = bf((int(k % 15) - 7) * .25f);
    skip.v[k] = bf(.00390625f);
    dy.v[k] = bf((k-1) % width == (k-1) / width ? 1.0078125f : 0.f);
    ds.v[k] = bf(dy.v[k] ? -1.0234375f : .000244140625f);
  }
  if (special) {
    x.v[1] = bf(std::numeric_limits<float>::infinity());
    skip.v[width + 1] = bf(std::numeric_limits<float>::quiet_NaN());
  }
  for (auto *p : {&x, &skip, &sum, &y, &w, &dy, &ds, &dx, &dskip, &dw}) p->upload();
  r.upload();
  checked(cudaDeviceSynchronize());
  auto missing = ctx;
  missing.stream = nullptr;
  require(!pf.run_if_supported(missing, f, fv) && !pb.run_if_supported(missing, b, bv), "null stream");
  require(!pf.run_if_supported(ctx, {f.x, f.skip, f.w, f.y, f.y, f.r}, fv), "shared outputs");
  require(!pf.run_if_supported(ctx, {f.x, f.skip, f.w, f.x, f.y, f.r}, fv), "input alias");
  require(!pf.run_if_supported(ctx, {matrix(nullptr), f.skip, f.w, f.sum, f.y, f.r}, fv), "null input");
  require(!pb.run_if_supported(ctx, {b.dy, b.dsum, b.sum, b.w, b.r, b.dx, b.dx, b.dw}, bv), "shared grads");
  require(!pb.run_if_supported(ctx, {b.dy, b.dsum, b.sum, b.w, b.r, matrix(nullptr), b.dskip, b.dw}, bv),
          "null gradient");
  require(!pb.run_if_supported(ctx, b, {fv.eps, 1-mode}), "changed mode");
  require(!reg.can_prepare<F>(ctx, f, {0.f, mode}, {forward}) &&
          !reg.can_prepare<B>(ctx, b, {INFINITY, mode}, {backward}), "invalid epsilon");
  const Tensor fp32(skip.ptr(), {rows, width}, DataType::kFloat32, ctx.device);
  require(!reg.can_prepare<F>(ctx, {f.x, fp32, f.w, f.sum, f.y, f.r}, fv, {forward}), "FP32 residual");
  if (width == 4096 && mode && weight && add) {
    CUcontext foreign = nullptr, popped = nullptr;
    CUstream stream = nullptr;
    require(cuCtxCreate(&foreign, 0, 0) == CUDA_SUCCESS &&
            cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS, "create foreign stream");
    auto bad = ctx;
    bad.stream = stream;
    require(!pf.run_if_supported(bad, f, fv) && !pb.run_if_supported(bad, b, bv), "foreign context");
    require(cuCtxPopCurrent(&popped) == CUDA_SUCCESS && popped == foreign, "restore context");
    require(!pf.run_if_supported(bad, f, fv) && !pb.run_if_supported(bad, b, bv), "foreign stream");
    require(cuCtxDestroy(foreign) == CUDA_SUCCESS, "destroy context");
  }
  require(sum.read() == sum.v && y.read() == y.v && r.read() == r.v && dx.read() == dx.v &&
          dskip.read() == dskip.v && dw.read() == dw.v, "rejection modified outputs");

  Graph graph;
  capture_kernel_graph(graph, second.handle, 2 + weight, [&] { pf.run(ctx, f); pb.run(ctx, b); });
  checked(cudaGraphLaunch(graph.executable, second.handle));
  checked(cudaStreamSynchronize(second.handle));
  const auto stats = r.read();
  require(stats.front() == r.v.front() && stats.back() == r.v.back(), "stats guards");
  auto s = sum.v, out = y.v, reference = dx.v, gamma = dw.v;
  size_t witnesses = 0;
  std::vector<float> dg(width, 0.f);
  for (size_t i = 0; i < rows; ++i) {
    float squares = 0.f, dot = 0.f;
    const float inv = stats[i+1];
    for (size_t j = 0; j < width; ++j) {
      const size_t k = 1 + i * width + j;
      s[k] = bf(fp(x.v[k]) + fp(skip.v[k]));
      squares += fp(s[k]) * fp(s[k]);
      const float u = fp(s[k]) * inv, g = fp(dy.v[k]), a = fp(w.v[j+1]);
      const float normalized = mode ? u : fp(bf(u));
      out[k] = bf(normalized * (mode ? 1.f + a : a));
      dot += (mode ? g * (1.f + a) : fp(bf(g * a))) * u;
      dg[j] += g * normalized;
    }
    const float expected = 1.f / std::sqrt(squares / width + fv.eps);
    require((std::isnan(expected) && std::isnan(inv)) || std::abs(inv-expected) <= 1.e-5f, "saved stats");
    for (size_t j = 0; j < width; ++j) {
      const size_t k = 1 + i * width + j;
      const float u = fp(s[k]) * inv, g = fp(dy.v[k]), a = fp(w.v[j+1]);
      const float p = mode ? g * (1.f + a) : fp(bf(g * a));
      const float raw = inv * std::fma(-u, dot / width, p);
      reference[k] = add ? bf(fp(bf(raw)) + fp(ds.v[k])) : bf(raw);
      if (add && reference[k] != bf(raw + fp(ds.v[k]))) ++witnesses;
    }
  }
  if (weight) for (size_t j = 0; j < width; ++j) gamma[j+1] = bf(dg[j]);
  if (add && width == 4096) require(witnesses != 0, "no rounding witnesses");
  auto check = [](const auto &actual, const auto &expected, const char *name) {
    for (size_t i = 0; i < actual.size(); ++i)
      require(actual[i] == expected[i] || (std::isnan(fp(actual[i])) && std::isnan(fp(expected[i]))), name);
  };
  check(sum.read(), s, "rounded sum");
  check(y.read(), out, "affine");
  check(dx.read(), reference, "gradient");
  check(dskip.read(), reference, "skip gradient");
  check(dw.read(), gamma, "weight gradient");
  require(x.read() == x.v && skip.read() == skip.v && dy.read() == dy.v && w.read() == w.v &&
          ds.read() == ds.v, "input changed");
}

} // namespace

int main() {
  try {
    checked(cudaSetDevice(0));
    for (int mode : {0, 1}) {
      exercise(1, 1, mode, false, false);
      exercise(3, 7, mode, true, true, true);
      for (int width : {127, 256, 1025, 4095, 4096, 4097, 5120})
        for (bool add : {false, true})
          for (bool weight : {false, true}) exercise(17, width, mode, add, weight);
    }
    std::cout << "PASS residual RMSNorm training, 60 graph replays and exact BF16 checks\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
