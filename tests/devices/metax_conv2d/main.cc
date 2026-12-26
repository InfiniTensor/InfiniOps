#include <infini/ops/contracts/conv2d.h>
#include <infini/ops/local_providers.h>
#include "../metax_device_fixture.h"

#include <mcdnn/mcdnn.h>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>

namespace {
int forwards, additions;
mcStream_t expected_stream;
bool fail_bias;

void check_stream(mcdnnHandle_t h) {
  mcStream_t stream{};
  if (mcdnnGetStream(h, &stream) != MCDNN_STATUS_SUCCESS || stream != expected_stream)
    throw std::runtime_error("mcDNN used a stale stream");
}
} // namespace

extern "C" decltype(mcLaunchKernel) __real_mcLaunchKernel;
extern "C" mcError_t __wrap_mcLaunchKernel(
    const void *fn, dim3 grid, dim3 block, void **args, std::size_t shared, mcStream_t stream) {
  ++additions;
  if (stream != expected_stream) throw std::runtime_error("bias used a stale stream");
  return __real_mcLaunchKernel(fn, grid, block, args, shared, stream);
}

extern "C" decltype(mcPeekAtLastError) __real_mcPeekAtLastError;
extern "C" mcError_t __wrap_mcPeekAtLastError() {
  return fail_bias ? mcErrorInvalidValue : __real_mcPeekAtLastError();
}

extern "C" decltype(mcdnnConvolutionForward) __real_mcdnnConvolutionForward;
extern "C" mcdnnStatus_t __wrap_mcdnnConvolutionForward(
    mcdnnHandle_t h, const void *alpha, mcdnnTensorDescriptor_t x, const void *input,
    mcdnnFilterDescriptor_t w, const void *weight, mcdnnConvolutionDescriptor_t conv,
    mcdnnConvolutionFwdAlgo_t algo, void *workspace, std::size_t bytes,
    const void *beta, mcdnnTensorDescriptor_t y, void *out) {
  ++forwards;
  check_stream(h);
  mcdnnMathType_t math{};
  if (mcdnnGetConvolutionMathType(conv, &math) != MCDNN_STATUS_SUCCESS || math != MCDNN_FMA_MATH)
    throw std::runtime_error("mcDNN did not use FP32 FMA");
  return __real_mcdnnConvolutionForward(h, alpha, x, input, w, weight, conv, algo,
                                       workspace, bytes, beta, y, out);
}

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Op = contracts::Conv2d;
using Values = std::vector<float>;

void test(const sdk::Registry &registry, const Context &first, const Context &second,
          std::size_t n, std::size_t c, std::size_t k, std::size_t side) {
  const auto plane = side * side;
  const auto device = first.device;
  constexpr auto type = DataType::kFloat32;
  const Op::Attrs attrs{{1, 1}, {1, 1}, {1, 1}, 1};
  Values x(n * c * plane), w(k * c * 9), b(k), replacement(k + 1);
  const Values guards(n * k * plane + 2, -77.f);
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = (int(i % 19) - 10) * .25f + 0x1p-14f;
  for (std::size_t i = 0; i < k; ++i) {
    w[(i * c + i % c) * 9 + 4] = 1.f + 0x1p-13f;
    b[i] = (int(i % 11) - 6) * .03125f;
    replacement[i + 1] = .25f - b[i];
  }
  Buffer input(x), weight(w), bias(b), other(replacement), original(guards), moved(guards);
  auto ptr = [](Buffer &v) { return static_cast<float *>(v.storage.get()); };
  auto bind = [&](Buffer &add, Buffer &out, int offset) {
    return Op::Args{Tensor(ptr(input), {n, c, side, side}, type, device),
                    Tensor(ptr(weight), {k, c, 3, 3}, type, device),
                    Tensor(ptr(add) + offset, {k}, type, device),
                    Tensor(ptr(out) + offset, {n, k, side, side}, type, device)};
  };
  auto args = bind(bias, original, 0);
  auto plain = args;
  plain.bias.reset();
  require(registry.can_prepare<Op>(first, plain, attrs).supported, "lost bias-free Conv2d");
#ifndef EXPECT_MCDNN_BIAS
  require(!registry.can_prepare<Op>(first, args, attrs), "bias unexpectedly enabled");
  return;
#else
  auto plan = registry.prepare<Op>(first, args, attrs);
  require(plan.provider_id() == std::string("metax.mcdnn.conv2d:") + Op::hash &&
              !plan.workspace_size_in_bytes() && !plan.capture_safe(), "unexpected plan");
  auto verify = [&](const Context &ctx, Buffer &add, Buffer &out, int offset, const Values &values) {
    expected_stream = static_cast<mcStream_t>(ctx.stream);
    forwards = additions = 0;
    plan.run(ctx, bind(add, out, offset));
    check(mcStreamSynchronize(expected_stream));
    require(forwards == 1 && additions == 1, "expected one convolution and one channel bias");
    Values expected = guards;
    for (std::size_t i = 0; i < n * k * plane; ++i) {
      const auto oc = i / plane % k;
      const auto j = (i / (k * plane) * c + oc % c) * plane + i % plane;
      // This product preserves bits that TF32 would truncate.
      const float product = x[j] * (1.f + 0x1p-13f);
      expected[i + offset] = product + values[oc + offset];
    }
    require(out.matches(expected), "FP32 result or output guard changed");
  };
  verify(first, bias, original, 0, b);
  const auto before = original.read();
  verify(second, other, moved, 1, replacement);
  require(input.matches(x) && weight.matches(w) && bias.matches(b) &&
              other.matches(replacement) && original.matches(before), "stale or modified operand");

  forwards = additions = 0;
  Context missing(device);
  require(!plan.run_if_supported(missing, args, attrs), "missing stream accepted");
  require(!plan.run_if_supported(first, plain, attrs), "bias disappeared");
  args.bias.emplace(ptr(original), Tensor::Shape{k}, type, device);
  require(!plan.run_if_supported(first, args, attrs), "output alias accepted");
  args.bias.emplace(ptr(input), Tensor::Shape{k}, type, device, Tensor::Strides{2});
  require(!registry.can_prepare<Op>(first, args, attrs), "strided bias accepted");
  args.bias.emplace(ptr(bias), Tensor::Shape{k}, type, device);
  if (n == 16) {
    mcCtx_t home{}, foreign{};
    check(mcCtxGetCurrent(&home));
    check(mcCtxCreate(&foreign, 0, device.index()));
    mcStream_t stream{};
    check(mcStreamCreateWithFlags(&stream, mcStreamNonBlocking));
    Context wrong(device);
    wrong.stream = stream;
    check(mcCtxSetCurrent(home));
    const bool accepted = plan.run_if_supported(wrong, args, attrs);
    check(mcCtxSetCurrent(foreign));
    check(mcStreamDestroy(stream));
    check(mcCtxDestroy(foreign));
    check(mcCtxSetCurrent(home));
    require(!accepted, "foreign stream accepted");
  }
  const Op::Args small{Tensor(ptr(input), {1, c, side, side}, type, device), args.weight,
                       args.bias, Tensor(ptr(original), {1, k, side, side}, type, device)};
  require(!registry.can_prepare<Op>(first, small, attrs), "small shape accepted");
  const Op::Args transposed{Tensor(ptr(input), {n, c, side, side}, type, device,
      {Tensor::Stride(c * plane), Tensor::Stride(plane), 1, Tensor::Stride(side)}),
      args.weight, args.bias, args.out};
  require(!registry.can_prepare<Op>(first, transposed, attrs), "strided image accepted");
  require(!forwards && !additions && original.matches(before), "rejection submitted work");

  expected_stream = static_cast<mcStream_t>(first.stream);
  fail_bias = true;
  bool threw = false;
  try {
    plan.run_if_supported(first, args, attrs);
  } catch (const std::runtime_error &) {
    threw = true;
  }
  fail_bias = false;
  check(mcStreamSynchronize(expected_stream));
  require(threw && forwards == 1 && additions == 1, "bias failure hidden or retried");
  verify(first, bias, original, 0, b);
  if (n == 16) {
    auto special = b;
    special[0] = std::numeric_limits<float>::quiet_NaN();
    special[1] = std::numeric_limits<float>::infinity();
    special[2] = -special[1];
    Buffer nonfinite(special);
    plan.run(first, bind(nonfinite, original, 0));
    check(mcStreamSynchronize(expected_stream));
    const auto actual = original.read();
    for (std::size_t i = 0; i < actual.size(); ++i) {
      const auto oc = (i / plane) % k;
      if (i >= n * k * plane || oc >= 3)
        require(actual[i] == before[i], "nonfinite bias escaped its channel");
      else
        require(oc == 0 ? std::isnan(actual[i]) : actual[i] == special[oc],
                "nonfinite channel bias lost");
    }
    require(nonfinite.matches(special), "modified nonfinite bias");
  }
  std::cout << "PASS FP32 " << n << "x" << c << "x" << side << " -> " << k
            << " FMA, rebind, guards, fallback and bias failure" << std::endl;
#endif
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
    Stream a, b;
    Context first(device), second(device);
    first.stream = a.value;
    second.stream = b.value;
    sdk::Registry registry;
    sdk::register_local_providers(registry);
    registry.freeze();
    test(registry, first, second, 32, 64, 128, 16);
    test(registry, first, second, 32, 256, 256, 8);
    test(registry, first, second, 32, 512, 512, 4);
    test(registry, first, second, 16, 64, 64, 16);
    registry.clear_plan_cache();
    std::cout << "PASS MetaX Conv2d" << std::endl;
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
