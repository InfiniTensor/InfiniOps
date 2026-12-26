#include <infini/ops/contracts/mul.h>
#include "../cuda_eager_fixture.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Mul = contracts::Mul;
using Stride = Tensor::Stride;

template <class T> float unpack(T x) {
  std::uint32_t bits = std::uint32_t(x) << (sizeof(T) == 2 ? 16 : 0);
  float value;
  std::memcpy(&value, &bits, 4);
  return value;
}

template <class T> T product(T a, T b) {
  float value = unpack(a) * unpack(b);
  std::uint32_t bits;
  std::memcpy(&bits, &value, 4);
  if constexpr (sizeof(T) == 2) {
    if (std::isnan(value)) return 0x7fff;
    bits = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
  }
  return static_cast<T>(bits);
}

enum class Kind { Square, Full, Row, Channel, ExpandedRow, ExpandedChannel, Scalar };

template <class T>
void check(Context &ctx, std::size_t n, std::size_t w, Kind kind,
           Stride pad, Stride extra, bool reverse = false, bool alias = false) {
  const auto type = sizeof(T) == 2 ? DataType::kBFloat16 : DataType::kFloat32;
  const Stride pitch = Stride(w) + pad;
  const Stride dst = alias ? pitch : Stride(w) + extra;
  const std::size_t span = n * (w + 64) + 32;
  const Tensor::Shape shape{1, n, w};
  std::vector<T> original(3 * span), actual(3 * span);
  constexpr std::uint32_t special[] = {
      0, 0x80000000, 0x7f800000, 0xff800000, 0x7fc10000, 0xffc30000, 0x7fa20000,
      0x7f7fffff, 0x00800000, 0x00010000, 0x3f800000, 0xbf800000, 0x3fc00000, 0x3f810000};
  for (std::size_t i = 0; i < original.size(); ++i) {
    const auto bits = i % 53 < 14 ? special[i % 53] : std::uint32_t(i * 2654435761u);
    original[i] = static_cast<T>(bits >> (sizeof(T) == 2 ? 16 : 0));
  }
  if constexpr (sizeof(T) == 4) {
    original[8] = 0x7fc0abcd;
    original[8 + span] = 0xffc01234;
  }
  void *storage = nullptr;
  const auto bytes = original.size() * sizeof(T);
  checked(cudaMalloc(&storage, bytes));
  std::unique_ptr<void, decltype(&cudaFree)> owner(storage, cudaFree);
  auto *base = static_cast<T *>(storage);
  const auto bind = [&](std::size_t offset, bool inplace) {
    auto *p = base + offset;
    auto *q = p + span;
    const Tensor x(p, shape, type, ctx.device, {0, pitch, 1});
    const Tensor z(inplace ? p : p + 2 * span, shape, type, ctx.device, {0, dst, 1});
    const auto y = [&]() -> Tensor {
      switch (kind) {
      case Kind::Square: return x;
      case Kind::Row: return {q, {1, n, 1}, type, ctx.device, {0, 2, 1}};
      case Kind::Channel: return {q, {w}, type, ctx.device};
      case Kind::ExpandedRow: return {q, shape, type, ctx.device, {0, 3, 0}};
      case Kind::ExpandedChannel: return {q, shape, type, ctx.device, {0, 0, 1}};
      case Kind::Scalar: return {q, {}, type, ctx.device};
      default: return {q, shape, type, ctx.device, {0, Stride(w) + 16, 1}};
      }
    }();
    return Mul::Args{reverse ? y : x, reverse ? x : y, z};
  };
  const auto &registry = sdk::global_registry();
  Policy policy{std::string("pilot.hygon.mul.0:") + Mul::hash};
  auto plan = registry.prepare<Mul>(ctx, bind(8, false), {}, policy);
  require(plan.provider_id() == policy.provider_id, "wrong provider");
  for (std::size_t offset : {8, 9}) {
    const bool inplace = alias && offset == 8;
    const auto args = bind(offset, inplace);
    auto expected = original;
    for (std::size_t r = 0; r < n; ++r) {
      for (std::size_t c = 0; c < w; ++c) {
        std::size_t k = 0;
        switch (kind) {
        case Kind::Full: k = r * (w + 16) + c; break;
        case Kind::Row: k = r * 2; break;
        case Kind::ExpandedRow: k = r * 3; break;
        case Kind::Square:
        case Kind::Scalar: break;
        default: k = c; break;
        }
        const auto a = original[offset + r * pitch + c];
        const auto b = kind == Kind::Square ? a : original[offset + span + k];
        expected[offset + (inplace ? 0 : 2 * span) + r * dst + c] =
            reverse ? product(b, a) : product(a, b);
      }
    }
    checked(cudaMemcpy(storage, original.data(), bytes, cudaMemcpyHostToDevice));
    plan.run(ctx, args);
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    checked(cudaMemcpy(actual.data(), storage, bytes, cudaMemcpyDeviceToHost));
    if constexpr (sizeof(T) == 4) {
      if (inplace)
        require(actual[offset] == original[offset + (reverse ? span : 0)], "wrong first NaN payload");
    }
    for (std::size_t i = 0; i < actual.size(); ++i) {
      if (actual[i] == expected[i]) continue;
      const auto start = offset + (inplace ? 0 : 2 * span);
      if (i >= start && i - start < n * dst && (i - start) % dst < w &&
          std::isnan(unpack(actual[i])) && std::isnan(unpack(expected[i]))) continue;
      throw std::runtime_error("unexpected Mul result or guard at " + std::to_string(i));
    }
  }
  const auto reject = [&](Mul::Args args) {
    require(!registry.can_prepare<Mul>(ctx, args, {}, policy), "unsafe plan accepted");
    require(!plan.run_if_supported(ctx, args, {}), "unsafe rebind accepted");
  };
  const auto valid = bind(8, false);
  const auto &x = reverse ? valid.other : valid.input;
  reject({valid.input, valid.other, Tensor(base + 9, shape, type, ctx.device, {0, dst, 1})});
  reject({x, Tensor(base + 8 + 2 * span, {1, n, 1}, type, ctx.device), valid.out});
  reject({x, Tensor(base + 8 + span, {w}, DataType::kInt16, ctx.device), valid.out});
  reject({x, x, Tensor(base + 8 + 2 * span, shape, type, ctx.device, {0, 0, 1})});
  if (alias) reject(bind(9, true));
}

template <class T> void exercise(Context &ctx) {
  check<T>(ctx, 314, 4096, Kind::Row, 0, 0, false, true);
  check<T>(ctx, 316, 2560, Kind::Channel, 16, 32);
  check<T>(ctx, 327, 2560, Kind::ExpandedRow, 16, 0, true);
  check<T>(ctx, 330, 4096, Kind::ExpandedChannel, 32, 16);
  check<T>(ctx, 358, 4096, Kind::Full, 32, 0, true, true);
  check<T>(ctx, 257, 2560, Kind::Channel, 0, 0, true, true);
  check<T>(ctx, 511, 2560, Kind::Full, 0, 0);
  check<T>(ctx, 327, 2560, Kind::Square, 0, 0, false, true);
  check<T>(ctx, 256, 4096, Kind::Scalar, 16, 0);
  check<T>(ctx, 358, 4096, Kind::Scalar, 0, 0, false, true);
  check<T>(ctx, 512, 4096, Kind::Row, 16, 16);
  check<T>(ctx, 255, 2560, Kind::Row, 16, 16);
  check<T>(ctx, 513, 4096, Kind::Channel, 16, 0);
  check<T>(ctx, 327, 2559, Kind::ExpandedRow, 1, 0);
  check<T>(ctx, 327, 4097, Kind::Full, 1, 1);
  check<T>(ctx, 327, 4096, Kind::Row, 1, 0);
  std::cout << "PASS " << (sizeof(T) == 2 ? "BF16" : "FP32") << " matrix Mul\n";
}
} // namespace

int main(int argc, char **argv) try {
  require(argc == 2, "usage: hygon_mul_matrix ORDINAL");
  const int device = std::stoi(argv[1]);
  checked(cudaSetDevice(device));
  Stream stream;
  Context ctx(Device(Device::Type::kHygon, device));
  ctx.stream = stream.handle;
  exercise<std::uint32_t>(ctx);
  exercise<std::uint16_t>(ctx);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
