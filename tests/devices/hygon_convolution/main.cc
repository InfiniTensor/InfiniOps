#include <infini/ops/contracts/convolution.h>
#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <iostream>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::Convolution;
using Values = std::vector<float>;

void check(const Context &context, const Context &rebound, std::size_t side,
           std::size_t channels, bool with_bias, int step, int bias_stride) {
  const auto width = (side - 14) / step + 1;
  const auto count = channels * width * width;
  Values x(3 * side * side), w(channels * 588), b(channels * bias_stride, -77.f);
  Values initial(count + 1, -12345.f), expected = initial;
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = static_cast<int>((i * 17 + i / 257) % 73) - 36;
  // Channel zero distinguishes a bias-first FMA from a rounded product
  // followed by bias addition. The other filters cover all kernel positions.
  x[0] = 1.f - 0x1p-13f;
  for (std::size_t oc = 0; oc < channels; ++oc) {
    b[oc * bias_stride] = oc ? static_cast<float>(oc) + 0.25f : -1.f;
    for (std::size_t c = 0; c < 3; ++c) {
      const auto tap = (oc + c * 37) % 196;
      w[(oc * 3 + c) * 196 + tap] = oc ? static_cast<float>(c + 1) : 0.f;
    }
    if (!oc)
      w[0] = 1.f + 0x1p-13f;
    for (std::size_t p = 0; p < width * width; ++p) {
      float value = with_bias ? b[oc * bias_stride] : 0.f;
      for (std::size_t c = 0; c < 3; ++c) {
        const auto tap = (oc + c * 37) % 196;
        const auto row = p / width * step + tap / 14;
        const auto col = p % width * step + tap % 14;
        const auto scale = w[(oc * 3 + c) * 196 + tap];
        value = std::fma(scale, x[(c * side + row) * side + col], value);
      }
      expected[oc * width * width + p] = value;
    }
  }

  const auto device = context.device;
  const auto dtype = DataType::kFloat32;
  Buffer input(x), weight(w), bias(b), original(initial), result(initial);
  auto bindings = [&](const Buffer &output) {
    Contract::Args args{
        Tensor(input.data.get(), {1, 3, side, side}, dtype, device),
        Tensor(weight.data.get(), {channels, 3, 14, 14}, dtype, device), std::nullopt,
        Tensor(output.data.get(), {1, channels, width, width}, dtype, device)};
    if (with_bias)
      args.bias.emplace(Tensor(bias.data.get(), {channels}, dtype, device, {bias_stride}));
    return args;
  };
  const Contract::Attrs attrs{{step, step}, {0, 0}, {1, 1}, 1};
  const auto id = std::string("pilot.hygon.convolution.0:") + Contract::hash;
  auto plan = sdk::global_registry().prepare<Contract>(
      context, bindings(original), attrs, Policy{with_bias ? id : ""});
  require(plan.provider_id() == id && !plan.workspace_size_in_bytes() && !plan.capture_safe(),
          "unexpected Hygon convolution selection or resource policy");
  plan.run(rebound, bindings(result));
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(rebound.stream)));
  require(result.read() == expected, "incorrect convolution or guard");
  require(original.read() == initial, "convolution used stale output");
  require(input.read() == x && weight.read() == w && bias.read() == b, "modified operand");
}

void check_ordered_3x3(const Context &context, const Context &rebound) {
  constexpr int plane = 32 * 32;
  constexpr int sample = 64 * plane;
  Values x(32 * sample + 2, -77.f), w(64 * 576 + 2, -33.f);
  Values initial(x.size(), -123.f), expected = initial;
  // Two distinct images allow an independent dense reference for every output.
  for (int i = 0; i < 32 * sample; ++i)
    x[1 + i] = ((i % (2 * sample) * 17 + i % (2 * sample) / 37) % 89 + 1) / 43.f;
  for (int i = 0; i < 64 * 576; ++i)
    w[1 + i] = ((i * 13 + i / 17) % 101 - 50) / 47.f;
  // At the top and left borders this tap must be skipped, not multiplied by zero.
  w[1] = std::numeric_limits<float>::infinity();
  for (int n = 0; n < 2; ++n)
    for (int oc = 0; oc < 64; ++oc)
      for (int p = 0; p < plane; ++p) {
        float acc = 0.f;
        for (int c = 0; c < 64; ++c)
          for (int k = 0; k < 9; ++k) {
            const int row = p / 32 + k / 3 - 1;
            const int col = p % 32 + k % 3 - 1;
            if (row >= 0 && row < 32 && col >= 0 && col < 32)
              acc = std::fma(x[1 + n * sample + c * plane + row * 32 + col],
                             w[1 + oc * 576 + c * 9 + k], acc);
          }
        for (int batch = n; batch < 32; batch += 2)
          expected[1 + batch * sample + oc * plane + p] = acc;
      }

  Buffer original(initial), result(initial), input(x), weight(w);
  auto bindings = [&](Buffer &out, int offset) {
    const auto d = context.device;
    constexpr auto t = DataType::kFloat32;
    return Contract::Args{
        Tensor(static_cast<float *>(input.data.get()) + offset, {32, 64, 32, 32}, t, d),
        Tensor(static_cast<float *>(weight.data.get()) + offset, {64, 64, 3, 3}, t, d),
        std::nullopt,
        Tensor(static_cast<float *>(out.data.get()) + offset, {32, 64, 32, 32}, t, d)};
  };
  auto plan = sdk::global_registry().prepare<Contract>(
      context, bindings(original, 0), {{1, 1}, {1, 1}, {1, 1}, 1});
  require(plan.provider_id() == std::string("pilot.hygon.convolution.0:") + Contract::hash &&
              !plan.workspace_size_in_bytes() && !plan.capture_safe(),
          "unexpected 3x3 convolution provider or resources");
  plan.run(rebound, bindings(result, 1));
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(rebound.stream)));
  const auto actual = result.read();
  require(std::memcmp(actual.data(), expected.data(), result.bytes()) == 0,
          "incorrect ordered 3x3 result or guard");
  require(original.read() == initial && input.read() == x && weight.read() == w,
          "modified stale output or 3x3 operand");
}

using BF16 = infini::rt::BFloat16;
using BFValues = std::vector<BF16>;

struct BFBuffer {
  std::unique_ptr<void, decltype(&cudaFree)> data{nullptr, cudaFree};
  explicit BFBuffer(const BFValues &values) {
    void *ptr = nullptr;
    const auto bytes = values.size() * sizeof(BF16);
    checked(cudaMalloc(&ptr, bytes));
    data.reset(ptr);
    checked(cudaMemcpy(ptr, values.data(), bytes, cudaMemcpyHostToDevice));
  }
  bool matches(const BFValues &values) const {
    BFValues actual(values.size());
    const auto bytes = values.size() * sizeof(BF16);
    checked(cudaMemcpy(actual.data(), data.get(), bytes, cudaMemcpyDeviceToHost));
    return std::memcmp(actual.data(), values.data(), bytes) == 0;
  }
};

void check_bf16(const Context &context, const Context &rebound, std::size_t side,
                std::size_t channels, bool with_bias, int bias_stride = 1) {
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
  const auto id = std::string("pilot.hygon.convolution.0:") + Contract::hash;
  auto plan = sdk::global_registry().prepare<Contract>(
      context, bindings(original), {{14, 14}, {0, 0}, {1, 1}, 1}, Policy{with_bias ? id : ""});
  require(plan.provider_id() == id && !plan.workspace_size_in_bytes() && !plan.capture_safe(),
          "unexpected BF16 convolution selection or resource policy");
  plan.run(rebound, bindings(result));
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(rebound.stream)));
  require(result.matches(expected) && original.matches(initial), "BF16 result, guard or rebind");
  require(input.matches(x) && weight.matches(w) && bias.matches(b), "modified BF16 operand");
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: hygon_convolution_probe pci-bdf (one visible device)");
    int count = 0;
    checked(cudaGetDeviceCount(&count));
    require(count == 1, "expected one visible device");
    char bus[32]{};
    checked(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0));
    std::string pci(bus);
    std::transform(pci.begin(), pci.end(), pci.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    require(pci == argv[1], "wrong physical DCU");
    checked(cudaSetDevice(0));
    Stream first, second;
    Context context(Device(Device::Type::kHygon, 0)), rebound(context.device);
    context.stream = first.handle;
    rebound.stream = second.handle;
    check_ordered_3x3(context, rebound);
    for (auto side : {336, 448, 896})
      for (bool bias : {false, true})
        check(context, rebound, side, 1024, bias, 14, 1);
    for (bool bias : {false, true})
      check(context, rebound, 896, 1152, bias, 14, 1);
    check(context, rebound, 896, 1152, true, 14, 2);
    check(context, rebound, 896, 1151, true, 14, 1);
    check(context, rebound, 448, 1152, true, 14, 1);
    check(context, rebound, 336, 1024, true, 14, 2);
    check(context, rebound, 336, 1024, true, 13, 1);
    for (bool bias : {false, true}) {
      check_bf16(context, rebound, 448, 1024, bias);
      check_bf16(context, rebound, 896, 1152, bias);
    }
    check_bf16(context, rebound, 448, 1024, true, 2);
    check_bf16(context, rebound, 336, 1024, true);
    check_bf16(context, rebound, 896, 1024, false);
    std::cout << "PASS Hygon BF16 ordered convolution and fallback on " << pci << '\n';
    std::cout << "PASS Hygon patch convolution and fallback on " << pci << '\n';
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
