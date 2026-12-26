#include <infini/ops/contracts/gelu.h>
#include <infini/ops/contracts/gelu_backward.h>
#include "../cuda_eager_fixture.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <strings.h>
#include <type_traits>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using BF16 = infini::rt::BFloat16;
using Forward = contracts::Gelu;
using Backward = contracts::GeluBackward;

template <class T> T encode(float value) {
  if constexpr (std::is_same_v<T, BF16>) return BF16::FromFloat(value);
  else return value;
}

template <class T> double decode(T value) {
  if constexpr (std::is_same_v<T, BF16>) return value.ToFloat();
  else return value;
}

template <class T> struct Storage {
  std::vector<T> host;
  std::unique_ptr<void, decltype(&cudaFree)> device{nullptr, cudaFree};

  explicit Storage(std::size_t n) : host(n + 32, encode<T>(-99.f)) {
    void *data = nullptr;
    checked(cudaMalloc(&data, bytes()));
    device.reset(data);
  }

  std::size_t bytes() const { return host.size() * sizeof(T); }
  T *at(std::size_t offset) { return static_cast<T *>(device.get()) + offset; }
  void upload() {
    checked(cudaMemcpy(device.get(), host.data(), bytes(), cudaMemcpyHostToDevice));
    // Nonblocking compute streams do not wait for default-stream uploads.
    checked(cudaStreamSynchronize(nullptr));
  }
  std::vector<T> read() const {
    std::vector<T> copy(host.size());
    checked(cudaMemcpy(copy.data(), device.get(), bytes(), cudaMemcpyDeviceToHost));
    return copy;
  }
};

double reference(double x, double grad, bool backward, bool approximate) {
  const double c = std::sqrt(2 / std::acos(-1.));
  const double t = approximate ? std::tanh(c * x * (1 + 0.044715 * x * x))
                               : std::erf(x / std::sqrt(2.));
  if (!backward) return x * (1 + t) / 2;
  const double dt = approximate ? c * (1 - t * t) * (1 + 3 * 0.044715 * x * x)
                                : c * std::exp(-x * x / 2);
  return grad * (1 + t + x * dt) / 2;
}

template <class T, class Contract>
void exercise(const Context &first, const Context &second, std::size_t rows, std::size_t cols,
              bool approximate) {
  constexpr bool backward = std::is_same_v<Contract, Backward>;
  constexpr bool reduced = std::is_same_v<T, BF16>;
  constexpr auto dtype = reduced ? DataType::kBFloat16 : DataType::kFloat32;
  const auto n = rows * cols;
  Storage<T> x(n), g(n), y(n);
  for (std::size_t i = 0; i <= n; ++i) {
    x.host[8 + i] = encode<T>((int(i % 769) - 384) / 64.f);
    g.host[8 + i] = encode<T>((int(i % 113) - 56) / 32.f);
  }
  x.upload();
  g.upload();
  auto args = [&](unsigned offset) -> typename Contract::Args {
    auto view = [&](Storage<T> &s) {
      return Tensor(s.at(offset), {1, rows, cols}, dtype, first.device);
    };
    if constexpr (backward) return {view(g), view(x), view(y)};
    else return {view(x), view(y)};
  };
  auto plan = sdk::global_registry().prepare<Contract>(first, args(8), {approximate});
  const std::string prefix = backward ? "hygon.dtk.gelu_backward:" : "pilot.hygon.gelu.0:";
  require(plan.provider_id() == prefix + Contract::hash, "unexpected GELU provider");
  require(plan.workspace_size_in_bytes() == 0, "unexpected workspace");

  // Rebind to an element-aligned slice and then restore the original pointers.
  for (auto offset : {8u, 9u, 8u}) {
    const auto &ctx = offset == 8 ? first : second;
    y.upload();
    plan.run(ctx, args(offset));
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    auto actual = y.read();
    for (std::size_t i = 0; i < actual.size(); ++i) {
      if (i < offset || i >= offset + n) {
        require(decode(actual[i]) == -99, "GELU guard overwritten");
        continue;
      }
      const auto expected = reference(decode(x.host[i]), decode(g.host[i]), backward, approximate);
      const auto tolerance = 2e-6 + (reduced ? 0.004 : 1e-6) * std::abs(expected);
      require(std::abs(decode(actual[i]) - expected) <= tolerance, "GELU FP64 mismatch");
    }
  }
  require(std::memcmp(x.host.data(), x.read().data(), x.bytes()) == 0, "changed input");
  require(std::memcmp(g.host.data(), g.read().data(), g.bytes()) == 0, "changed gradient");
}

template <class T> void suite(const Context &first, const Context &second) {
  for (bool approx : {false, true}) {
    for (unsigned cols : {0, 1, 1048575, 1048576, 1048584, 1048585}) {
      exercise<T, Forward>(first, second, 1, cols, approx);
      exercise<T, Backward>(first, second, 1, cols, approx);
    }
    exercise<T, Forward>(first, second, 1025, 4096, approx);
    exercise<T, Backward>(first, second, 1025, 4096, approx);
  }
}

// Use the same dense storage through a flat plan and a vision plan. Cover
// every BF16 input encoding, including NaN payloads, with several gradients.
void vision_bits(const Context &first, const Context &second, bool approximate) {
  const std::size_t rows = approximate ? 4096 : 1025;
  const std::size_t cols = approximate ? 4304 : 4096;
  const std::size_t n = rows * cols;
  Storage<BF16> x(n), g(n), y(n);
  static_assert(sizeof(BF16) == sizeof(std::uint16_t));
  constexpr std::uint16_t gradients[] = {
      0x3f80, 0xbf80, 0, 0x8000, 1, 0x7f80, 0xff80, 0xffc1,
      0x3f81, 0x3df9, 0xbbab, 0x7f7f, 0x8001, 0x007f, 0x7f81, 0xffff};
  for (std::size_t i = 0; i < n; ++i) {
    const auto bits = static_cast<std::uint16_t>(i * 40503);
    std::memcpy(&x.host[8 + i], &bits, sizeof(bits));
    std::memcpy(&g.host[8 + i], &gradients[(i >> 16) % 16], sizeof(bits));
  }
  x.upload();
  g.upload();
  auto args = [&](bool flat, std::size_t offset) -> Backward::Args {
    auto view = [&](Storage<BF16> &s, std::size_t start) {
      constexpr auto dtype = DataType::kBFloat16;
      return flat ? Tensor(s.at(start), {n}, dtype, first.device)
                  : Tensor(s.at(start), {1, rows, cols}, dtype, first.device);
    };
    return {view(g, 8), view(x, 8), view(y, offset)};
  };
  auto &registry = sdk::global_registry();
  auto flat = registry.prepare<Backward>(first, args(true, 8), {approximate});
  auto vision = registry.prepare<Backward>(first, args(false, 8), {approximate});
  const std::string provider = "hygon.dtk.gelu_backward:";
  require(vision.provider_id() == provider + Backward::hash, "vision provider");
  require(vision.workspace_size_in_bytes() == 0, "unexpected vision workspace");
  y.upload();
  flat.run(first, args(true, 8));
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(first.stream)));
  const auto expected = y.read();
  for (auto offset : {8u, 9u, 12u, 16u}) {
    const auto &ctx = offset == 8 ? first : second;
    y.upload();
    vision.run(ctx, args(false, offset));
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    const auto actual = y.read();
    require(!std::memcmp(actual.data() + offset, expected.data() + 8, n * sizeof(BF16)),
            "BF16 vision gradient bit mismatch");
    require(!std::memcmp(actual.data(), y.host.data(), offset * sizeof(BF16)) &&
            !std::memcmp(actual.data() + offset + n, y.host.data() + offset + n,
                         (actual.size() - offset - n) * sizeof(BF16)), "output guard");
  }
  const auto valid = args(false, 8);
  for (auto *storage : {&x, &g}) {
    for (auto offset : {8u, 9u}) {
      Tensor alias(storage->at(offset), {1, rows, cols}, DataType::kBFloat16, first.device);
      Backward::Args overlap{valid.grad_output, valid.input, alias};
      require(!vision.run_if_supported(second, overlap, {approximate}), "accepted output alias");
    }
  }
  require(!std::memcmp(x.host.data(), x.read().data(), x.bytes()), "input changed");
  require(!std::memcmp(g.host.data(), g.read().data(), g.bytes()), "gradient changed");
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: hygon_gelu_probe PCI_BDF");
    int count = 0;
    char bus[64]{};
    checked(cudaGetDeviceCount(&count));
    require(count == 1, "isolate one device");
    checked(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0));
    require(strcasecmp(bus, argv[1]) == 0, "unexpected PCI device");
    checked(cudaSetDevice(0));
    Stream a, b;
    Context first(Device(Device::Type::kHygon, 0)), second(first.device);
    first.stream = a.handle;
    second.stream = b.handle;
    suite<BF16>(first, second);
    suite<float>(first, second);
    vision_bits(first, second, false);
    vision_bits(first, second, true);
    std::cout << "PASS Hygon GELU " << bus << " (60 plans, 178 runs)\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
