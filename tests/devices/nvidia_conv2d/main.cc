#include <infini/ops/contracts/conv2d.h>
#include "../cuda_eager_fixture.h"

#include <iostream>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Op = contracts::Conv2d;
using Values = std::vector<float>;

void check_bias(const Context &first, const Context &second, std::size_t side, std::size_t k) {
  constexpr std::size_t n = 16, c = 64;
  const auto plane = side * side;
  constexpr auto type = DataType::kFloat32;
  const auto device = first.device;
  const Tensor::Shape shape{n, c, side, side};
  const Op::Attrs attrs{{1, 1}, {int(k / 2), int(k / 2)}, {1, 1}, 1};
  Values x(n * c * plane), w(c * c * k * k), b(c), replacement(c);
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = (int(i % 17) - 8) * 0.25f + 0x1p-14f;
  for (std::size_t i = 0; i < c; ++i) {
    // Identity filter with low mantissa bits that TF32 would discard.
    w[(i * c + i) * k * k + k * k / 2] = 1.f + 0x1p-13f;
    b[i] = (int(i) - 32) * 0.03125f;
    replacement[i] = 0.25f - b[i];
  }
  const Values guards(x.size() + 2, -77.f);
  Buffer input(x), weight(w), bias(b), other(replacement), original(guards), moved(guards);
  auto bind = [&](Buffer &a, Buffer &out, int offset) {
    return Op::Args{Tensor(input.data.get(), shape, type, device),
                    Tensor(weight.data.get(), {c, c, k, k}, type, device),
                    Tensor(a.data.get(), {c}, type, device),
                    Tensor(static_cast<float *>(out.data.get()) + offset, shape, type, device)};
  };
  auto args = bind(bias, original, 0);
  auto &registry = sdk::global_registry();
  auto plan = registry.prepare<Op>(first, args, attrs);
  require(plan.provider_id() == "nvidia.cudnn.conv2d" && !plan.capture_safe() &&
              plan.workspace_size_in_bytes() == 0, "unexpected Conv2d plan");
  auto verify = [&](const Context &ctx, Buffer &a, Buffer &out, int offset, const Values &add) {
    plan.run(ctx, bind(a, out, offset));
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    Values expected = guards;
    for (std::size_t i = 0; i < x.size(); ++i) {
      const float product = x[i] * (1.f + 0x1p-13f);
      expected[i + offset] = product + add[(i / plane) % c];
    }
    require(out.read() == expected, "incorrect bias, FP32 product or output guard");
  };
  verify(first, bias, original, 0, b);
  auto before = original.read();
  verify(second, other, moved, 1, replacement);
  require(original.read() == before && input.read() == x && weight.read() == w &&
              bias.read() == b && other.read() == replacement, "stale binding or input mutation");

  args.bias.reset();
  require(!plan.run_if_supported(first, args, attrs), "bias presence changed on rebind");
  require(registry.can_prepare<Op>(first, args, attrs).supported, "lost bias-free support");
  args.bias.emplace(original.data.get(), Tensor::Shape{c}, type, device);
  require(!plan.run_if_supported(first, args, attrs), "accepted output/bias alias");
  args.bias.emplace(input.data.get(), Tensor::Shape{c}, type, device, Tensor::Strides{2});
  require(!registry.can_prepare<Op>(first, args, attrs), "accepted strided bias");
  require(original.read() == before, "rejected binding wrote output");
  if (k == 1) {
    const Tensor::Shape smaller{n - 1, c, side, side};
    const Op::Args small{Tensor(input.data.get(), smaller, type, device), args.weight,
                         Tensor(bias.data.get(), {c}, type, device),
                         Tensor(original.data.get(), smaller, type, device)};
    require(!registry.can_prepare<Op>(first, small, attrs), "small convolution bypassed fallback");
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: nvidia_conv2d PCI-BDF");
    int devices = 0;
    checked(cudaGetDeviceCount(&devices));
    require(devices == 1, "expected one visible GPU");
    char bus[32]{};
    checked(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0));
    require(std::string(bus) == argv[1], "unexpected GPU mapping");
    checked(cudaSetDevice(0));
    Stream a, b;
    Context first(Device(Device::Type::kNvidia, 0)), second(first.device);
    first.stream = a.handle;
    second.stream = b.handle;
    check_bias(first, second, 16, 1); // exactly 2^24 products
    check_bias(first, second, 8, 3);
    check_bias(first, second, 7, 3); // odd spatial plane
    std::cout << "PASS NVIDIA Conv2d FP32 bias and rebind on " << bus << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
