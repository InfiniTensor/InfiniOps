#include <infini/ops/contracts/conv2d.h>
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
using Contract = contracts::Conv2d;
using Values = std::vector<float>;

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
  require(plan.provider_id() == "hygon_dtk.hygon.spatial.conv2d.native" &&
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

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: hygon_conv2d_probe pci-bdf (one visible device)");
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
    std::cout << "PASS Hygon ordered FP32 Conv2d on " << pci << '\n';
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
