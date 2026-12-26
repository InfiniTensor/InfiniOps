#include <infini/ops/contracts/rms_norm_residual_fp32.h>
#include "../../../../../tests/devices/cuda_device_fixture.h"
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <iostream>
#include <type_traits>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Op = contracts::RmsNormResidualFp32;
using BF = __nv_bfloat16;
const std::string stock = "nvidia.flashinfer.rms_norm_residual_fp32";

template<class T> struct Data {
  static constexpr auto type = std::is_same_v<T, float> ? DataType::kFloat32 :
    std::is_same_v<T, BF> ? DataType::kBFloat16 : DataType::kFloat16;
  std::vector<T> host;
  std::unique_ptr<void, decltype(&cudaFree)> storage{nullptr, cudaFree};
  explicit Data(size_t n) : host(n + 2, T(23.f)) {
    void *p = nullptr;
    checked(cudaMalloc(&p, bytes()));
    storage.reset(p);
  }
  size_t bytes() const { return host.size() * sizeof(T); }
  T *at(int offset = 0) { return static_cast<T *>(storage.get()) + offset; }
  void upload() { checked(cudaMemcpy(at(), host.data(), bytes(), cudaMemcpyHostToDevice)); }
  std::vector<T> read() {
    auto v = host;
    checked(cudaMemcpy(v.data(), at(), bytes(), cudaMemcpyDeviceToHost));
    return v;
  }
  void unchanged() { require(!std::memcmp(read().data(), host.data(), bytes()), "storage changed"); }
};

template<class T, class R = T, class S = T>
void exercise(bool separate, size_t width, int shift, bool same = false) {
  Stream first, next;
  Context ctx{Device(Device::Type::kNvidia, 0)};
  ctx.stream = first.handle;
  const auto &registry = sdk::global_registry();
  const std::string id = stock + (separate ? ".out" : "");
  const size_t n = 3 * width;
  Data<T> x(n), w(width), y(n);
  Data<R> r(n);
  Data<S> sum(n);
  const auto matrix = [&](auto &d, int s) {
    return Tensor(d.at(s), {3, width}, d.type, ctx.device);
  };
  auto bind = [&](int s) {
    return Op::Args{matrix(x, s), matrix(r, s), Tensor(w.at(s), {width}, w.type, ctx.device),
                    {}, matrix(y, s), matrix(sum, s)};
  };
  const Op::Attrs attrs{.25};
  const auto original = bind(0);
  auto plan = registry.prepare<Op>(ctx, original, attrs, {id});
  require(plan.provider_id() == id && plan.capture_safe() && !plan.workspace_size_in_bytes(), "plan");
  const auto live = bind(shift);
  const Op::Args a{live.input, same ? live.input : live.residual, live.weight, {}, live.out, live.residual_out};
  ctx.stream = next.handle;
  for (size_t i = 0; i < n; ++i) {
    x.host[shift+i] = T(width == 2 && i % 2 ? 3.f : 1.f);
    r.host[shift+i] = R(width == 2 && i % 2 ? 0.f : .005859375f);
  }
  for (size_t i = 0; i < width; ++i) w.host[shift+i] = T(1.25f);
  x.host[shift+width] = T(INFINITY);
  x.host[shift+2*width] = T(NAN);
  x.upload(); w.upload(); r.upload(); y.upload(); sum.upload();
  checked(cudaDeviceSynchronize());

  auto bad = ctx;
  bad.stream = nullptr;
  require(!plan.run_if_supported(bad, a, attrs), "null stream");
  bad.stream = cudaStreamPerThread;
  require(!plan.run_if_supported(bad, a, attrs), "implicit stream");
  require(!plan.run_if_supported(ctx, a, {.5}), "changed epsilon");
  require(!registry.can_prepare<Op>(ctx, a, {-1.}, {id}), "negative epsilon");
  const auto with_out = [&](Tensor out) {
    return Op::Args{a.input, a.residual, a.weight, {}, out, a.residual_out};
  };
  require(!plan.run_if_supported(ctx, with_out(a.input), attrs), "input overwrite");
  require(!plan.run_if_supported(ctx, with_out(matrix(x, 1-shift)), attrs), "partial overlap");
  require(!plan.run_if_supported(ctx, with_out(Tensor(nullptr, {3, width}, y.type, ctx.device)), attrs),
          "null output");
  const Tensor padded(y.at(), {3, width}, y.type, ctx.device, {int64_t(width+1), 1});
  require(!registry.can_prepare<Op>(ctx, with_out(padded), attrs, {id}), "padded layout");
  require(!registry.can_prepare<Op>(ctx, {a.input, a.residual, a.weight, {}, a.out, a.out},
                                    attrs, {id}), "overlapping outputs");
  auto invalid = a;
  invalid.post_residual.emplace(a.input);
  require(!registry.can_prepare<Op>(ctx, invalid, attrs, {id}), "post residual");
  if (a.input.dtype() != a.residual.dtype() || a.input.dtype() != a.residual_out.dtype())
    require(!registry.can_prepare<Op>(ctx, a, attrs, {stock}), "stock mixed storage");
  if (width == 2 && !shift) {
    CUcontext foreign{}, popped{};
    CUstream stream{};
    require(cuCtxCreate(&foreign, 0, 0) == CUDA_SUCCESS &&
            cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS, "foreign context");
    bad.stream = stream;
    require(!plan.run_if_supported(bad, a, attrs), "foreign rebind");
    require(cuCtxPopCurrent(&popped) == CUDA_SUCCESS && popped == foreign, "pop");
    require(!plan.run_if_supported(bad, a, attrs), "foreign stream");
    require(cuCtxDestroy(foreign) == CUDA_SUCCESS, "context release");
  }
  y.unchanged(); sum.unchanged();

  Graph graph;
  capture_graph(graph, next.handle, [&] { plan.run(ctx, a); });
  size_t count = 0;
  checked(cudaGraphGetNodes(graph.graph, nullptr, &count));
  require(count == (separate ? 1 : 3), "submission count");
  std::vector<cudaGraphNode_t> nodes(count);
  checked(cudaGraphGetNodes(graph.graph, nodes.data(), &count));
  int hits = 0;
  for (auto node : nodes) {
    cudaGraphNodeType type;
    checked(cudaGraphNodeGetType(node, &type));
    if (type == cudaGraphNodeTypeMemcpy) continue;
    cudaKernelNodeParams params{};
    checked(cudaGraphKernelNodeGetParams(node, &params));
    const char *name = nullptr;
    checked(cudaFuncGetName(&name, params.func));
    require(name && std::strstr(name, "FusedAddRMSNormKernel") &&
            bool(std::strstr(name, "InfiniOut")) == separate, "wrong kernel");
    std::cout << "HIT " << id << " width=" << width << " shift=" << shift << " " << name << '\n';
    ++hits;
  }
  require(hits == 1, "kernel count");
  checked(cudaGraphInstantiate(&graph.executable, graph.graph, 0));
  checked(cudaGraphLaunch(graph.executable, next.handle));
  checked(cudaStreamSynchronize(next.handle));
  x.unchanged(); w.unchanged(); r.unchanged();
  auto actual = y.read();
  auto saved = sum.read();
  double squares = 0;
  for (size_t j = 0; j < width; ++j) {
    const float v = float(x.host[j+shift]) + (same ? float(x.host[j+shift]) : float(r.host[j+shift]));
    squares += double(v) * v;
  }
  for (size_t i = 0; i < actual.size(); ++i) {
    if (i < size_t(shift) || i >= n + shift) {
      require(float(actual[i]) == 23.f && float(saved[i]) == 23.f, "guard");
      continue;
    }
    const float v = float(x.host[i]) + (same ? float(x.host[i]) : float(r.host[i]));
    const float s = float(S(v));
    require(float(saved[i]) == s || (std::isnan(s) && std::isnan(float(saved[i]))), "residual");
    if (i < width + shift) {
      const float want = float(T(float(v * 1.25 / std::sqrt(squares / width + .25))));
      require(std::abs(float(actual[i])-want) <= (std::is_same_v<T, float> ? 1.e-6f : 0.f), "affine");
    } else if (i == width + shift || i >= 2*width + shift)
      require(std::isnan(float(actual[i])), "nonfinite");
    else require(float(actual[i]) == 0.f, "finite times zero");
  }
  // With premature BF16 rounding this would be 0.55078125.
  if (width == 2 && !same && std::is_same_v<T, BF>)
    require(float(actual[shift]) == .546875f, "unrounded sum witness");
}
} // namespace

int main() try {
  checked(cudaSetDevice(0));
  for (bool separate : {false, true}) {
    exercise<BF>(separate, 2, 0);
    exercise<BF>(separate, 4096, 0);
    exercise<BF>(separate, 4096, 1);
    exercise<BF>(separate, 4097, 1, true);
    exercise<half>(separate, 8192, 0);
    exercise<float>(separate, 128, 0);
  }
  exercise<BF, float, float>(true, 4096, 0);
  exercise<BF, float, BF>(true, 2, 1);
  exercise<BF, BF, float>(true, 4097, 0);
  std::cout << "PASS residual RMSNorm 15 graph replays\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
