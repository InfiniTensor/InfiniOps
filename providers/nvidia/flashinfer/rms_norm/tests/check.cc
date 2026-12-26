#include "rms_norm_matrix_runtime.h"
#include <infini/ops/contracts/rms_norm.h>

#include <limits>

namespace {
using namespace rms_norm_matrix;
using Op = contracts::RmsNorm;
const Policy policy{"nvidia.flashinfer.rms_norm"};

struct Scratch {
  Context &ctx;
  Scratch(Context &ctx, std::size_t bytes) : ctx(ctx) {
    if (bytes) checked(cudaMalloc(&ctx.workspace, bytes), "workspace");
    ctx.workspace_size_in_bytes = bytes;
  }
  ~Scratch() {
    if (ctx.workspace) cudaFree(ctx.workspace);
    ctx.workspace = nullptr;
    ctx.workspace_size_in_bytes = 0;
  }
};

template <class T> void matrix(Environment &env) {
  Context ctx(env.device);
  ctx.stream = env.stream;
  auto fixtures = rms_public_fixtures();
  auto dense = [&](const char *name, Tensor::Shape shape, bool alias) {
    RmsNormLayout l{shape, rms_contiguous(shape)};
    fixtures.push_back({name, l, l, 1.e-6f, alias});
  };
  dense("aligned_rank3", {2, 4, 128}, false);
  dense("alias_multiple_tiles", {35, 4096}, true);
  dense("odd_width", {3, 4097}, false);
  dense("empty_heads", {3, 0, 32}, false);
  dense("max_width", {1, 65536}, false);
  fixtures.push_back({"broadcast", {{3, 8}, {0, 1}}, {{3, 8}, {11, 1}, 1}});
  long double max_abs = 0;
  for (const auto &f : fixtures) {
    auto x = rms_fixture_input<T>(f), w = rms_fixture_weight<T>(f.input.shape.back());
    auto y = f.alias ? x : rms_fixture_initial<T>(f);
    Buffer<T> input(env, x), weight(env, w), output(env, y);
    auto xv = input.view(f.input), wv = weight.weight(f.input.shape.back());
    auto yv = f.alias ? xv : output.view(f.output);
    const Op::Args args{xv, wv, yv};
    auto plan = sdk::global_registry().prepare<Op>(ctx, args, {f.eps}, policy);
    rms_require(plan.provider_id() == policy.provider_id, "unexpected provider");
    Scratch scratch(ctx, plan.workspace_size_in_bytes());
    plan.run(ctx, args);
    auto actual = f.alias ? input.download() : output.download();
    auto expected = rms_reference(x, w, y, f.input, f.output, f.eps);
    rms_check_output(actual, expected, f.output, f.name);
    if (!f.alias) rms_exact(input.download(), x, "input");
    rms_exact(weight.download(), w, "weight");
    for (std::size_t i = 0; i < actual.size(); ++i)
      max_abs = std::max(max_abs, std::abs(rms_numeric(actual[i]) - rms_numeric(expected[i])));
    std::cout << "PASS " << Type<T>::name << " " << f.name << '\n';
  }
  std::cout << "matrix " << Type<T>::name << " cases=" << fixtures.size()
            << " max_abs=" << max_abs << '\n';
}

// This witness distinguishes rounding once from rounding the normalized
// input to storage precision before multiplying by 1.25.
template <class T> void rounding(Environment &env, float golden) {
  Context ctx(env.device);
  ctx.stream = env.stream;
  Buffer<T> x(env, {rms_number<T>(1), rms_number<T>(3)});
  Buffer<T> w(env, {rms_number<T>(1.25), rms_number<T>(1)});
  auto xv = x.view({{1, 2}, {2, 1}}), wv = w.weight(2);
  const Op::Args args{xv, wv, xv};
  auto plan = sdk::global_registry().prepare<Op>(ctx, args, {.25f}, policy);
  Scratch scratch(ctx, plan.workspace_size_in_bytes());
  plan.run(ctx, args);
  const auto value = rms_numeric(x.download()[0]);
  rms_require(value == golden, "premature rounding");
  std::cout << "PASS single_cast " << Type<T>::name << " value=" << std::hexfloat
            << static_cast<double>(value) << std::defaultfloat << '\n';
}

void bindings(Environment &env) {
  Context ctx(env.device);
  ctx.stream = env.stream;
  const auto &reg = sdk::global_registry();
  const RmsNormLayout layout{{2, 8}, {8, 1}}, shifted{{2, 8}, {8, 1}, 1};
  const RmsNormFixture f{"rebind", shifted, shifted};
  auto second = rms_fixture_input<Half>(f, 7), weights = rms_fixture_weight<Half>(8);
  Buffer<Half> x(env, second), w(env, weights), y(env, second);
  auto xv = x.view(layout), wv = w.weight(8), yv = y.view(layout);
  const Op::Args args{xv, wv, yv};
  auto plan = reg.prepare<Op>(ctx, args, {.25f}, policy);
  rms_require(!reg.can_prepare<Op>(ctx, args, {}, {"missing.provider"}), "implicit fallback");
  rms_require(!reg.can_prepare<Op>(ctx, args, {}), "variant became a default");
  rms_require(!reg.can_prepare<Op>(ctx, {xv, wv, x.view(shifted)}, {}, policy), "partial alias");
  rms_require(!reg.can_prepare<Op>(ctx, {xv, x.weight(8), xv}, {}, policy), "weight alias");
  rms_require(!reg.can_prepare<Op>(ctx, args, {-1.f}, policy), "negative epsilon");
  rms_require(!reg.can_prepare<Op>(ctx, args, {std::numeric_limits<float>::infinity()}, policy),
              "infinite epsilon");
  Tensor dx(nullptr, {2, 8}, DataType::kFloat64, env.device);
  Tensor dw(nullptr, {8}, DataType::kFloat64, env.device);
  rms_require(!reg.can_prepare<Op>(ctx, {dx, dw, dx}, {}, policy), "FP64");
  auto mixed = Tensor(nullptr, {8}, DataType::kFloat32, env.device);
  rms_require(!reg.can_prepare<Op>(ctx, {xv, mixed, yv}, {}, policy), "mixed weight");
  Tensor wide(nullptr, {1, 65537}, DataType::kFloat16, env.device);
  Tensor ww(nullptr, {65537}, DataType::kFloat16, env.device);
  rms_require(!reg.can_prepare<Op>(ctx, {wide, ww, wide}, {}, policy), "over-wide");
  Tensor huge(nullptr, {2, 8}, DataType::kFloat16, env.device, {INT64_C(4294967296), 1});
  rms_require(!reg.can_prepare<Op>(ctx, {huge, wv, yv}, {}, policy), "stride narrowing");
  rms_require(!plan.run_if_supported(ctx, args, {.25f}), "missing workspace");
  Scratch scratch(ctx, plan.workspace_size_in_bytes());
  rms_require(!plan.run_if_supported(ctx, args, {.5f}), "attribute mutation");
  rms_require(!plan.run_if_supported(ctx, {xv, wv, x.view(shifted)}, {.25f}), "live overlap");
  auto bad = ctx;
  bad.stream = nullptr;
  rms_require(!plan.run_if_supported(bad, args, {.25f}), "missing stream");
  bad = ctx;
  bad.workspace_size_in_bytes--;
  rms_require(!plan.run_if_supported(bad, args, {.25f}), "short workspace");
  bad = ctx;
  for (auto *ptr : {x.data(), w.data(), static_cast<void *>(static_cast<char *>(ctx.workspace) + 1)}) {
    bad.workspace = ptr;
    rms_require(!plan.run_if_supported(bad, {xv, wv, xv}, {.25f}), "unsafe alias scratch");
  }
  rms_exact(w.download(), weights, "rejected weight");
  rms_exact(x.download(), second, "rejected input");
  rms_exact(y.download(), second, "rejected output");
  plan.run(ctx, args);
  env.sync();
  const auto first_output = y.download();
  rms_check_output(first_output, rms_reference(second, weights, second, layout, layout, .25f),
                   layout, "before rebind");
  const auto first_weights = weights;
  weights[0] = rms_number<Half>(1.75);
  Buffer<Half> x2(env, second), w2(env, weights);
  auto rebound = x2.view(shifted), new_weight = w2.weight(8);
  ctx.stream = env.other_stream;
  auto stream = static_cast<cudaStream_t>(ctx.stream);
  cudaGraph_t graph{};
  checked(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "alias capture");
  plan.run(ctx, {rebound, new_weight, rebound});
  checked(cudaStreamEndCapture(stream, &graph), "end alias capture");
  std::size_t nodes = 0;
  checked(cudaGraphGetNodes(graph, nullptr, &nodes), "alias nodes");
  rms_require(nodes == 2, "expected kernel and copy on rebound stream");
  cudaGraphExec_t exec{};
  checked(cudaGraphInstantiate(&exec, graph, 0), "instantiate alias");
  checked(cudaGraphLaunch(exec, stream), "replay alias");
  env.sync(ctx.stream);
  checked(cudaGraphExecDestroy(exec), "destroy replay");
  checked(cudaGraphDestroy(graph), "destroy alias graph");
  rms_exact(x.download(), second, "old input");
  rms_exact(w.download(), first_weights, "old weight");
  rms_exact(y.download(), first_output, "old output");
  rms_check_output(x2.download(), rms_reference(second, weights, second, shifted, shifted, .25f),
                   shifted, "rebind");
  rms_exact(w2.download(), weights, "rebound weight");
  std::cout << "PASS explicit-only, FP64/mixed rejection, workspace checks, alias graph replay, stream/address rebind\n";
}

template <class T> void bench(Environment &env) {
  Context ctx(env.device);
  ctx.stream = env.other_stream;
  auto stream = static_cast<cudaStream_t>(ctx.stream);
  const RmsNormLayout l{{128, 4096}, {4096, 1}};
  const RmsNormFixture f{"bench", l, l};
  auto data = rms_fixture_input<T>(f), weights = rms_fixture_weight<T>(4096);
  Buffer<T> x(env, data), w(env, weights), y(env, data);
  auto xv = x.view(l), wv = w.weight(4096), yv = y.view(l);
  const Op::Args args{xv, wv, yv};
  auto plan = sdk::global_registry().prepare<Op>(ctx, args, {.25f}, policy);
  Scratch scratch(ctx, plan.workspace_size_in_bytes());
  for (int i = 0; i < 10; ++i) plan.run(ctx, args);
  env.sync(stream);
  rms_check_output(y.download(), rms_reference(data, weights, data, l, l, .25f), l, "bench");
  // Inspect the actual submission on this non-default stream.
  cudaGraph_t graph{};
  checked(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
  plan.run(ctx, args);
  checked(cudaStreamEndCapture(stream, &graph), "end capture");
  std::size_t count = 0;
  checked(cudaGraphGetNodes(graph, nullptr, &count), "count");
  rms_require(count == 1, "expected one stream-local kernel");
  cudaGraphNode_t node{};
  cudaKernelNodeParams params{};
  checked(cudaGraphGetNodes(graph, &node, &count), "node");
  checked(cudaGraphKernelNodeGetParams(node, &params), "kernel");
  const char *name = nullptr;
  checked(cudaFuncGetName(&name, params.func), "kernel name");
  rms_require(name && std::string(name).find("RMSNormKernel") != std::string::npos,
              "missing FlashInfer kernel");
  std::cout << "HIT " << plan.provider_id() << " " << name << '\n';
  checked(cudaGraphDestroy(graph), "destroy graph");
  cudaEvent_t begin{}, end{};
  checked(cudaEventCreate(&begin), "event");
  checked(cudaEventCreate(&end), "event");
  checked(cudaEventRecord(begin, stream), "begin");
  for (int i = 0; i < 100; ++i) plan.run(ctx, args);
  checked(cudaEventRecord(end, stream), "end");
  checked(cudaEventSynchronize(end), "complete");
  float ms = 0;
  checked(cudaEventElapsedTime(&ms, begin, end), "elapsed");
  std::cout << "EVENT " << Type<T>::name << " 128x4096 warmup=10 runs=100 us=" << ms * 10 << '\n';
  checked(cudaEventDestroy(begin), "destroy");
  checked(cudaEventDestroy(end), "destroy");
}
} // namespace

int main() try {
  int count = 0;
  checked(cudaGetDeviceCount(&count), "visible devices");
  rms_require(count == 1, "expose one device only");
  Environment env(true, 0);
  char pci[32]{};
  checked(cudaDeviceGetPCIBusId(pci, sizeof(pci), 0), "PCI bus");
  std::cout << "device=0 pci=" << pci << " contract=" << Op::hash << '\n';
  matrix<Half>(env);
  matrix<BFloat>(env);
  matrix<float>(env);
  rounding<Half>(env, .54541015625f);
  rounding<BFloat>(env, .546875f);
  bindings(env);
  bench<Half>(env);
  bench<BFloat>(env);
  std::cout << "PASS FlashInfer RMSNorm\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << "FAIL " << e.what() << '\n';
  return 1;
}
