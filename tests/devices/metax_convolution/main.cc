#include <infini/ops/contracts/convolution.h>
#include <infini/ops/local_providers.h>
#include "../metax_device_fixture.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <type_traits>

// Inspect only the locally linked provider. Inject one invalid block on request.
namespace {
unsigned blocks, threads, launches;
bool fail_launch;
mcError_t launch_status;
mcStream_t submission_stream;
}
extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **,
                                           std::size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 grid, dim3 block,
                                           void **args, std::size_t shared, mcStream_t stream) {
  ++launches;
  blocks = grid.x;
  threads = block.x;
  submission_stream = stream;
  if (fail_launch) {
    fail_launch = false;
    block = dim3(0);
  }
  launch_status = __real_mcLaunchKernel(fn, grid, block, args, shared, stream);
  return launch_status;
}

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Contract = contracts::Convolution;
using BF16 = infini::rt::BFloat16;
using BFValues = std::vector<BF16>;

struct BFBuffer {
  std::unique_ptr<void, decltype(&mcFree)> data{nullptr, mcFree};
  explicit BFBuffer(const BFValues &values) {
    void *ptr = nullptr;
    const auto bytes = values.size() * sizeof(BF16);
    check(mcMalloc(&ptr, bytes));
    data.reset(ptr);
    check(mcMemcpy(ptr, values.data(), bytes, mcMemcpyHostToDevice));
  }
  bool matches(const BFValues &values) const {
    BFValues actual(values.size());
    const auto bytes = values.size() * sizeof(BF16);
    check(mcMemcpy(actual.data(), data.get(), bytes, mcMemcpyDeviceToHost));
    return std::memcmp(actual.data(), values.data(), bytes) == 0;
  }
};

void check_failures(const sdk::Registry &registry, sdk::Plan<Contract> &plan,
                    const Context &context, const Contract::Args &args,
                    const Contract::Attrs &attrs, const BFBuffer &out,
                    const BFValues &initial, const BFValues &expected) {
  launches = 0;
  const auto reject_binding = [&](const Context &other) {
    require(!plan.run_if_supported(other, args, attrs), "foreign context rebound");
    try {
      plan.call(other, args);
    } catch (const std::invalid_argument &) {
      return;
    }
    throw std::runtime_error("foreign context accepted");
  };
  {
    mcCtx_t original{}, alternate{};
    check(mcCtxGetCurrent(&original));
    check(mcCtxCreate(&alternate, 0, context.device.index()));
    const auto cleanup = [original](auto ctx) {
      mcCtxDestroy(ctx);
      mcCtxSetCurrent(original);
    };
    std::unique_ptr<std::remove_pointer_t<mcCtx_t>, decltype(cleanup)> owner(alternate, cleanup);
    Stream stream;
    auto other = context;
    other.stream = stream.value;
    check(mcCtxSetCurrent(original));
    require(!registry.can_prepare<Contract>(other, args, attrs), "foreign stream prepared");
    reject_binding(other);
    // Even when stream and current context match, the plan still owns
    // resources in the original context.
    check(mcCtxSetCurrent(alternate));
    reject_binding(other);
    other.stream = nullptr;
    reject_binding(other);
  }
  require(!launches && out.matches(initial), "foreign stream submitted work");
  check(mcGetLastError());
  fail_launch = true;
  bool threw = false;
  try {
    plan.run_if_supported(context, args, attrs);
  } catch (const std::runtime_error &error) {
    threw = true;
    std::cout << "launch exception " << error.what() << std::endl;
  }
  const auto last = mcGetLastError();
  require(launches == 1 && !fail_launch && threw && launch_status != mcSuccess &&
              last == launch_status, "failed launch was hidden or retried");
  check(mcStreamSynchronize(static_cast<mcStream_t>(context.stream)));
  require(out.matches(initial), "failed launch modified output");
  std::cout << "PASS foreign context rejected, launch status=" << last << std::endl;
  auto retry = context;
  retry.stream = nullptr;
  require(plan.run_if_supported(retry, args, attrs), "default stream recovery failed");
  check(mcStreamSynchronize(nullptr));
  require(out.matches(expected), "default stream output");
  std::cout << "PASS default stream recovery" << std::endl;
}

void check_bf16(const sdk::Registry &registry, const Context &context, const Context &rebound,
                std::size_t side, std::size_t channels, bool with_bias, bool tiled,
                int bias_stride = 1) {
  const auto width = side / 14;
  const auto count = width * width;
  // Repeating five distinct patches allows a full ordered reference without
  // recomputing each dense dot product thousands of times.
  constexpr std::size_t patterns = 5;
  BFValues x(3 * side * side), w(channels * 588), b(channels * bias_stride);
  BFValues initial(channels * count + 2, BF16::FromFloat(-999.f)), expected = initial;
  auto pixel = [](std::size_t pattern, std::size_t k) {
    const int v = static_cast<int>((k * 37 + pattern * 19) % 79) - 39;
    return BF16::FromFloat(pattern ? v / 31.f : 1.f);
  };
  for (std::size_t p = 0; p < count; ++p)
    for (std::size_t k = 0; k < 588; ++k) {
      const auto row = p / width * 14 + k / 14 % 14;
      const auto col = p % width * 14 + k % 14;
      x[(k / 196 * side + row) * side + col] = pixel(p % patterns, k);
    }
  for (std::size_t oc = 0; oc < channels; ++oc) {
    b[oc * bias_stride] = BF16::FromFloat(oc ? (oc % 37) / 23.f : 1.f);
    auto *filter = w.data() + oc * 588;
    for (std::size_t k = 0; k < 588; ++k) {
      const int v = static_cast<int>((oc * 29 + k * 17) % 97) - 48;
      filter[k] = BF16::FromFloat(oc < 2 ? 0.f : v / 47.f);
    }
    // For unit pixels, adding the bias last would preserve a lost unit.
    // The second filter detects rounding to BF16 between additions.
    if (oc == 0) {
      filter[0] = BF16::FromFloat(0x1p24f);
      filter[1] = BF16::FromFloat(-0x1p24f);
    } else if (oc == 1) {
      filter[0] = BF16::FromFloat(1.f);
      filter[1] = filter[2] = BF16::FromFloat(0x1p-8f);
    }
    for (std::size_t pattern = 0; pattern < patterns; ++pattern) {
      float value = with_bias ? b[oc * bias_stride].ToFloat() : 0.f;
      for (std::size_t k = 0; k < 588; ++k)
        value = std::fma(pixel(pattern, k).ToFloat(), filter[k].ToFloat(), value);
      for (std::size_t p = pattern; p < count; p += patterns)
        expected[1 + oc * count + p] = BF16::FromFloat(value);
    }
  }

  BFBuffer input(x), weight(w), bias(b), original(initial), result(initial);
  auto bindings = [&](const BFBuffer &output) {
    const auto d = context.device;
    constexpr auto t = DataType::kBFloat16;
    Contract::Args args{
        Tensor(input.data.get(), {1, 3, side, side}, t, d),
        Tensor(weight.data.get(), {channels, 3, 14, 14}, t, d), std::nullopt,
        Tensor(static_cast<BF16 *>(output.data.get()) + 1, {1, channels, width, width}, t, d)};
    if (with_bias)
      args.bias.emplace(Tensor(bias.data.get(), {channels}, t, d, {bias_stride}));
    return args;
  };
  const auto id = std::string("pilot.metax.convolution.0:") + Contract::hash;
  const Contract::Attrs attrs{{14, 14}, {0, 0}, {1, 1}, 1};
  const auto initial_args = bindings(original);
  if (tiled) {
    auto bad = attrs;
    bad.stride.pop_back();
    require(!registry.can_prepare<Contract>(context, initial_args, bad), "missing stride accepted");
    bad = attrs;
    bad.groups = 2;
    require(!registry.can_prepare<Contract>(context, initial_args, bad), "invalid groups accepted");
    const Contract::Args alias{
        Tensor(original.data.get(), {1, 3, side, side}, DataType::kBFloat16, context.device),
        initial_args.weight, initial_args.bias, initial_args.out};
    require(!registry.can_prepare<Contract>(context, alias, attrs), "overlapping input accepted");
  }
  auto plan = registry.prepare<Contract>(context, initial_args, attrs, Policy{with_bias ? id : ""});
  require(plan.provider_id() == id && !plan.workspace_size_in_bytes() && !plan.capture_safe(),
          "unexpected BF16 convolution selection or resource policy");
  if (side == 336 && with_bias) {
    BFBuffer scratch(initial);
    check_failures(registry, plan, context, bindings(scratch), attrs, scratch, initial, expected);
  }
  BFBuffer first(initial);
  plan.call(context, bindings(first));
  mcEvent_t done{};
  check(mcEventCreate(&done));
  check(mcEventRecord(done, static_cast<mcStream_t>(context.stream)));
  check(mcStreamWaitEvent(static_cast<mcStream_t>(rebound.stream), done, 0));
  check(mcEventDestroy(done));
  launches = 0;
  plan.run(rebound, bindings(result));
  check(mcStreamSynchronize(static_cast<mcStream_t>(rebound.stream)));
  require(launches == 1 && submission_stream == rebound.stream, "wrong launch count or stream");
  const bool patch_grid = threads == 256 && blocks * 4096 == channels * count;
  require(tiled == patch_grid, "wrong convolution route");
  std::cout << (tiled ? "tile" : "generic") << " grid=" << blocks << " block=" << threads
            << " side=" << side << " channels=" << channels << " bias_stride=" << bias_stride
            << std::endl;
  require(first.matches(expected), "first stream output");
  require(result.matches(expected) && original.matches(initial), "BF16 result, guard or rebind");
  require(input.matches(x) && weight.matches(w) && bias.matches(b), "modified BF16 operand");
}

void check_spatial3(const sdk::Registry &registry, const Context &context, const Context &rebound,
                    std::size_t side, std::size_t cin, std::size_t cout, std::size_t bias_stride) {
  const auto area = side * side;
  const auto count = 32 * cout * area;
  std::vector<float> x(32 * cin * area + 2), w(cout * cin * 9 + 2), b(cout * bias_stride + 2);
  std::vector<float> initial(count + 2, -999.f);
  for (std::size_t i = 1; i + 1 < x.size(); ++i)
    x[i] = i <= cin * area ? 1.f : (static_cast<int>(i % 73) - 31) / 29.f;
  for (std::size_t i = 1; i + 1 < w.size(); ++i)
    w[i] = i <= 3 * cin * 9 ? 0.f : (static_cast<int>(i % 47) - 27) / 37.f;
  for (std::size_t i = 0; i < cout; ++i)
    b[1 + i * bias_stride] = 1.f + i / 17.f;
  // A padded tap must not contribute even when its weight is infinite.
  w[1] = INFINITY;
  w[1 + cin * 9 + 4] = 0x1p24f;
  w[1 + cin * 9 + 5] = -0x1p24f;
  b[1 + bias_stride] = 1.f;
  b[1 + 2 * bias_stride] = -0.f;
  for (std::size_t k = 0; k < cin * 9; ++k)
    w[1 + 2 * cin * 9 + k] = -0.f;
  b[1 + 3 * bias_stride] = NAN;
  x[x.size() - 2] = -INFINITY;

  Buffer input(x), weight(w), bias(b), result(initial), first(initial);
  Buffer zeros_x(std::vector<float>(x.size())), zeros_w(std::vector<float>(w.size()));
  Buffer zeros_b(std::vector<float>(b.size()));
  auto ptr = [](const Buffer &v) { return static_cast<float *>(v.storage.get()); };
  auto bind = [&](float *in, float *filter, float *offset, float *out) {
    constexpr auto t = DataType::kFloat32;
    const auto d = context.device;
    return Contract::Args{Tensor(in, {32, cin, side, side}, t, d),
                          Tensor(filter, {cout, cin, 3, 3}, t, d),
                          Tensor(offset, {cout}, t, d, {static_cast<Tensor::Stride>(bias_stride)}),
                          Tensor(out, {32, cout, side, side}, t, d)};
  };
  const Contract::Attrs attrs{{1, 1}, {1, 1}, {1, 1}, 1};
  auto args = bind(ptr(zeros_x), ptr(zeros_w), ptr(zeros_b), ptr(first) + 1);
  auto plan = registry.prepare<Contract>(context, args, attrs);
  auto out = ptr(result) + 1;
  auto in = ptr(input) + 1;
  auto filter = ptr(weight) + 1;
  auto offset = ptr(bias) + 1;
  for (const auto &bad : {bind(out, filter, offset, out), bind(in, out, offset, out),
                          bind(in, filter, out, out)})
    require(!registry.can_prepare<Contract>(context, bad, attrs), "FP32 alias accepted");
  plan.call(context, args);
  check(mcStreamSynchronize(static_cast<mcStream_t>(context.stream)));
  auto expected = initial;
  std::fill(expected.begin() + 1, expected.end() - 1, 0.f);
  require(first.matches(expected), "first FP32 result");
  launches = 0;
  plan.run(rebound, bind(in, filter, offset, out));
  check(mcStreamSynchronize(static_cast<mcStream_t>(rebound.stream)));
  require(launches == 1 && submission_stream == rebound.stream, "FP32 launch or stream");
  require((threads == 256 && blocks * 512 == count) == (bias_stride == 1), "FP32 route");
  require(input.matches(x) && weight.matches(w) && bias.matches(b) && first.matches(expected),
          "FP32 operand or stale output changed");
  const auto actual = result.read();
  require(actual.front() == initial.front() && actual.back() == initial.back(), "FP32 guard");
  for (std::size_t i = 0; i < count; ++i) {
    const auto n = i / (cout * area);
    const auto oc = i / area % cout;
    float sum = b[1 + oc * bias_stride];
    for (std::size_t c = 0; c < cin; ++c)
      for (std::size_t k = 0; k < 9; ++k) {
        const auto y = i / side % side + k / 3 - 1;
        const auto col = i % side + k % 3 - 1;
        if (y < side && col < side)
          sum = std::fma(x[1 + (n * cin + c) * area + y * side + col],
                         w[1 + (oc * cin + c) * 9 + k], sum);
      }
    require((std::isnan(sum) && std::isnan(actual[i + 1])) ||
                std::memcmp(&sum, &actual[i + 1], sizeof(float)) == 0,
            "FP32 ordered convolution mismatch");
  }
  std::cout << "PASS FP32 side=" << side << " bias_stride=" << bias_stride
            << " grid=" << blocks << " block=" << threads << std::endl;
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "expected PCI bus ID");
    int count = 0;
    check(mcGetDeviceCount(&count));
    require(count == 1, "expected one visible device");
    char bus[64]{};
    check(mcDeviceGetPCIBusId(bus, sizeof(bus), 0));
    require(std::string(bus) == argv[1], "wrong physical device");
    check(mcSetDevice(0));
    Device device(Device::Type::kMetax, 0);
    infini::rt::set_runtime_device_type(device.type());
    Stream first, second;
    Context context(device), rebound(device);
    context.stream = first.value;
    rebound.stream = second.value;
    sdk::Registry registry;
    sdk::register_local_providers(registry);
    registry.freeze();
    check_spatial3(registry, context, rebound, 32, 3, 64, 1);
    check_spatial3(registry, context, rebound, 16, 64, 128, 1);
    check_spatial3(registry, context, rebound, 8, 128, 256, 1);
    check_spatial3(registry, context, rebound, 4, 256, 512, 1);
    check_spatial3(registry, context, rebound, 2, 512, 512, 1);
    check_spatial3(registry, context, rebound, 32, 3, 64, 2);
    for (int side : {336, 448, 896}) {
      for (bool bias : {false, true}) {
        check_bf16(registry, context, rebound, side, side == 896 ? 1152 : 1024, bias, true);
        std::cout << "PASS full CPU reference " << side << " bias=" << bias << std::endl;
      }
    }
    check_bf16(registry, context, rebound, 336, 1024, true, false, 2);
    check_bf16(registry, context, rebound, 336, 1023, false, false);
    check_bf16(registry, context, rebound, 350, 1024, true, false);
    std::cout << "PASS strided bias, neighboring channels and side" << std::endl;
    registry.clear_plan_cache();
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
