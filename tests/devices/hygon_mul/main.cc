#include <infini/ops/contracts/mul.h>
#include "../cuda_eager_fixture.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>

#ifdef LOCAL_MUL
namespace infini::ops::sdk {
void register_probe_mul(Registry &);
}
#endif

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Mul = contracts::Mul;
using Shape = Tensor::Shape;
using Strides = Tensor::Strides;

template <class T> T encode(float value) {
  if constexpr (sizeof(T) == 4) return value;
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  if (std::isnan(value)) return 0x7fc0;
  return static_cast<T>((bits + 0x7fffu + ((bits >> 16) & 1)) >> 16);
}

template <class T> float decode(T value) {
  if constexpr (sizeof(T) == 4) return value;
  const auto bits = std::uint32_t(value) << 16;
  float result;
  std::memcpy(&result, &bits, sizeof(bits));
  return result;
}

struct View {
  Shape shape;
  Strides strides{};
  Tensor bind(void *ptr, DataType type, Device device) const {
    return strides.empty() ? Tensor(ptr, shape, type, device)
                           : Tensor(ptr, shape, type, device, strides);
  }
};

std::size_t offset(const Tensor &t, const Tensor &out, std::size_t linear) {
  std::size_t off = 0;
  for (auto d = t.ndim(); d-- > 0;) {
    const auto extent = out.size(out.ndim() - t.ndim() + d);
    if (t.size(d) != 1) off += (linear % extent) * t.stride(d);
    linear /= extent;
  }
  return off;
}

template <class T>
void exercise(const sdk::Registry &registry, Device device) {
  const auto dtype = sizeof(T) == 4 ? DataType::kFloat32 : DataType::kBFloat16;
  constexpr std::size_t span = 16384;
  std::vector<T> host(6 * span);
  const float inf = std::numeric_limits<float>::infinity();
  const float special[] = {0.f, -0.f, 1.f, -1.f, inf, -inf, NAN, 0x1.fep127f,
                           0x1p-126f, 0x1.02p0f, 0x1.8p0f, -2.25f};
  for (std::size_t i = 0; i < host.size(); ++i)
    host[i] = encode<T>(i % 31 < 12 ? special[i % 31] : (int(i % 157) - 79) / 13.f);
  void *storage = nullptr;
  checked(cudaMalloc(&storage, host.size() * sizeof(T)));
  std::unique_ptr<void, decltype(&cudaFree)> owner(storage, cudaFree);
  auto *base = static_cast<T *>(storage);
  Stream streams[2];
  Context ctx(device);
  ctx.stream = streams[0].handle;
  Policy policy;
  policy.provider_id = std::string("pilot.hygon.mul.0:") + Mul::hash;
  auto run = [&](View a, View b, View out) {
    const auto bind = [&](std::size_t p) {
      return Mul::Args{a.bind(base + p, dtype, device), b.bind(base + p + span, dtype, device),
                       out.bind(base + p + 2 * span, dtype, device)};
    };
    auto plan = registry.prepare<Mul>(ctx, bind(8), {}, policy);
    require(plan.provider_id() == policy.provider_id, "unexpected Mul provider");
    auto expected = host;
    for (unsigned k = 0; k < 2; ++k) {
      const auto p = k * 3 * span + 8 + k;
      const auto args = bind(p);
      for (std::size_t i = 0; i < args.out.numel(); ++i) {
        const auto x = offset(args.input, args.out, i), y = offset(args.other, args.out, i);
        const auto z = offset(args.out, args.out, i);
        require(x + 9 < span && y + 9 < span && z + 9 < span, "test storage too small");
        expected[p + 2 * span + z] = encode<T>(decode(host[p + x]) * decode(host[p + span + y]));
      }
    }
    // Two independent regions and streams, with different vector alignment.
    checked(cudaMemcpy(storage, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    for (unsigned k = 0; k < 2; ++k) {
      Context live(device);
      live.stream = streams[k].handle;
      plan.run(live, bind(k * 3 * span + 8 + k));
      // A prepared plan can own scratch. Order rebinding across streams.
      checked(cudaStreamSynchronize(streams[k].handle));
    }
    std::vector<T> actual(host.size());
    checked(cudaMemcpy(actual.data(), storage, host.size() * sizeof(T), cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < actual.size(); ++i) {
      if (!std::memcmp(&expected[i], &actual[i], sizeof(T))) continue;
      if (std::isnan(decode(actual[i])) && std::isnan(decode(expected[i]))) continue;
      throw std::runtime_error("Mul mismatch at storage index " + std::to_string(i) +
                               " expected " + std::to_string(decode(expected[i])) +
                               " got " + std::to_string(decode(actual[i])));
    }
  };
  auto both = [&](View a, View b) {
    run(a, b, a);
    run(b, a, a);
  };
  for (std::size_t width : {127, 128, 129}) {
    View full{{1, 8, 7, width}};
    both(full, {{1, 1, 7, width}});
    both(full, {{1, 8, 7, 1}});
    both(full, {{width}});
    both(full, {{}});
    both(full, {{1, 8, 7, width}, {0, 0, 1, 0}});
    both(full, {{1, 8, 7, width}, {0, 7, 1, 0}});
    both(full, {{1, 8, 7, width}, {0, 0, 0, 0}});
    run(full, full, full);
    const auto d = static_cast<std::ptrdiff_t>(width);
    const View transposed{full.shape, {56 * d, d, 8 * d, 1}};
    run(transposed, {{1, 1, 7, width}}, full);
    run({{1, 1, 7, width}}, transposed, full);
  }
  for (std::size_t n : {6143, 6145, 6147, 6151}) {
    both({{n}}, {{}});
    run({{n}}, {{n}}, {{n}});
  }
  for (std::size_t width : {5, 7, 8, 9, 11})
    both({{1025, width}}, {{1025, 1}});
  run({{3, 5}, {1, 4}}, {{5}}, {{3, 5}, {9, 1}});
  run({{2, 1, 5}}, {{1, 7, 1}}, {{2, 7, 5}});
  run({{3, 0}}, {{1}}, {{3, 0}});
  run({{}}, {{}}, {{}});
  const Tensor x(base, {8192}, dtype, device), y(base + span, {8192}, dtype, device);
  const Tensor z(base + 2 * span, {8192}, dtype, device);
  auto plan = registry.prepare<Mul>(ctx, {x, y, z}, {}, policy);
  // The two reads may share storage. Only destination overlap is restricted.
  checked(cudaMemcpy(storage, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  plan.run(ctx, {x, x, z});
  checked(cudaStreamSynchronize(streams[0].handle));
  std::vector<T> square(x.numel());
  checked(cudaMemcpy(square.data(), z.data(), square.size() * sizeof(T), cudaMemcpyDeviceToHost));
  for (std::size_t i = 0; i < square.size(); ++i) {
    const float v = decode(host[i]);
    const auto expected = encode<T>(v * v);
    require(!std::memcmp(&expected, &square[i], sizeof(T)) ||
                (std::isnan(v) && std::isnan(decode(square[i]))),
            "aliased reads do not match");
  }
  auto rejected = [&](Mul::Args args) {
    require(!plan.run_if_supported(ctx, args, {}), "unsafe rebind accepted");
    require(!registry.can_prepare<Mul>(ctx, args, {}, policy), "unsupported plan accepted");
  };
  rejected({x, y, x});
  rejected({x, y, y});
  rejected({x, y, Tensor(base + 1, {8192}, dtype, device)});
  rejected({x, Tensor(base + 2 * span, {1}, dtype, device), z});
  rejected({x, y, Tensor(base + 2 * span, {8192}, dtype, device, {0})});
  rejected({x, Tensor(base + span, {7}, dtype, device), z});
  rejected({Tensor(base, {1, 2, 2, 2, 2}, dtype, device), Tensor(base + span, {1}, dtype, device),
            Tensor(base + 2 * span, {1, 2, 2, 2, 2}, dtype, device)});
  std::cout << "PASS " << (sizeof(T) == 4 ? "FP32" : "BF16")
            << " dual stream, guards, broadcast, rebind and rejection\n";
}
} // namespace

int main(int argc, char **argv) try {
  require(argc == 2, "usage: hygon_mul ORDINAL");
  const int ordinal = std::stoi(argv[1]);
  checked(cudaSetDevice(ordinal));
  const Device device(Device::Type::kHygon, ordinal);
#ifdef LOCAL_MUL
  sdk::Registry registry;
  sdk::register_probe_mul(registry);
  registry.freeze();
#else
  const auto &registry = sdk::global_registry();
#endif
  exercise<float>(registry, device);
  exercise<std::uint16_t>(registry, device);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
