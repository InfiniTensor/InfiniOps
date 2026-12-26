#include "cuda_eager_fixture.h"
#include <infini/ops/contracts/silu_and_mul_backward.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <type_traits>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Op = contracts::SiluAndMulBackward;
constexpr auto id = "nvidia.cuda.silu_and_mul_backward";

template<class T> struct Storage {
  std::vector<T> host;
  std::unique_ptr<void, decltype(&cudaFree)> mem{nullptr, cudaFree};
  explicit Storage(std::size_t n) : host(n + 32, T(-97.f)) {
    void *ptr = nullptr;
    checked(cudaMalloc(&ptr, bytes()));
    mem.reset(ptr);
  }
  std::size_t bytes() const { return host.size() * sizeof(T); }
  T *at(std::size_t i) { return static_cast<T *>(mem.get()) + i; }
  void upload(cudaStream_t stream) {
    checked(cudaMemcpyAsync(at(0), host.data(), bytes(), cudaMemcpyHostToDevice, stream));
    checked(cudaStreamSynchronize(stream));
  }
  void verify(double tolerance = 0) {
    std::vector<T> actual(host.size());
    checked(cudaMemcpy(actual.data(), at(0), bytes(), cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < host.size(); ++i) {
      double expected = double(host[i]);
      const auto tol = expected == -97 ? 0 : tolerance;
      if (!(std::abs(double(actual[i]) - expected) <= tol)) {
        std::cerr << "element " << i << " expected " << expected << " got " << double(actual[i]) << '\n';
        throw std::runtime_error("wrong result or guard");
      }
    }
  }
};

// Independent double reference. For g=1, v=1.9375, d=1.125 the BF16
// gradients are 2.015625 and 0.82421875 (single storage rounding).
struct Sample { double g, v, d; };
constexpr Sample points[] = {{1, 1.9375, 1.125}, {-1, 1.9375, 1.0625},
                             {0, 3, 2}, {-2, -1.5, -0.75}, {0.5, 1.5, 2}};

template<class T>
void exercise(Context first, Context second, DataType dtype, std::size_t width, std::size_t gap) {
  constexpr std::size_t rows = 6;
  const auto pitch = 2 * width + gap, dp = width + gap;
  Storage<T> x(rows * pitch), dy(rows * dp), dx(rows * pitch);
  auto args = [&](T *grad, T *input, T *out) -> Op::Args {
    auto view = [&](T *ptr, std::size_t w, std::size_t stride) {
      if (!gap) return Tensor(ptr, {2, 3, w}, dtype, first.device);
      return Tensor(ptr, {rows, w}, dtype, first.device, {std::ptrdiff_t(stride), 1});
    };
    return {view(grad, width, dp), view(input, 2 * width, pitch), view(out, 2 * width, pitch)};
  };
  auto &reg = sdk::global_registry();
  auto plan = reg.prepare<Op>(first, args(nullptr, nullptr, nullptr), {}, Policy{id});
  require(plan.provider_id() == id && !plan.workspace_size_in_bytes(), "unexpected plan");
  auto missing = first;
  missing.stream = nullptr;
  auto valid = args(dy.at(8), x.at(8), dx.at(8));
  require(!reg.can_prepare<Op>(missing, valid, {}, Policy{id}), "no stream");
  require(!plan.run_if_supported(missing, valid, {}), "missing rebound stream");
  require(!plan.run_if_supported(first, args(nullptr, x.at(8), dx.at(8)), {}), "missing storage");
  require(!plan.run_if_supported(first, args(dy.at(8), x.at(8), x.at(9)), {}), "partial input alias");
  require(!plan.run_if_supported(first, args(dx.at(8), x.at(8), dx.at(8)), {}), "dy alias");

  for (int pass = 0; pass < 2; ++pass) {
    const auto &ctx = pass ? second : first;
    const std::size_t off = 8 + pass;
    std::fill(dx.host.begin(), dx.host.end(), T(-97.f));
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    dx.upload(stream);
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t i = 0; i < width; ++i) {
        const auto &p = points[(r + i + pass) % 5];
        auto j = off + r * pitch + i;
        x.host[j] = T(p.g);
        x.host[j + width] = T(p.v);
        dy.host[off + r * dp + i] = T(p.d);
        const double s = 1 / (1 + std::exp(-p.g));
        dx.host[j] = T(p.d * p.v * (s + p.g * s * (1 - s)));
        dx.host[j + width] = T(p.d * (p.g * s));
      }
    }
    x.upload(stream);
    dy.upload(stream);
    plan.run(ctx, args(dy.at(off), x.at(off), dx.at(off)));
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    dy.verify();
    x.verify();
    dx.verify(std::is_same_v<T, float> ? 1.e-6 : std::is_same_v<T, double> ? 1.e-14 : 0);
  }
  std::cout << plan.provider_id() << " dtype=" << int(dtype) << " width=" << width
            << " gap=" << gap << " streams=2 offsets=8,9 PASS\n";
}

void boundaries(Context ctx) {
  const auto dtype = DataType::kFloat32;
  auto &reg = sdk::global_registry();
  auto tensor = [&](std::size_t n, std::ptrdiff_t pitch, std::ptrdiff_t col = 1) {
    return Tensor(nullptr, {2, n}, dtype, ctx.device, {pitch, col});
  };
  auto dy = tensor(2, 2), x = tensor(4, 4);
  for (auto a : {Op::Args{dy, tensor(3, 3), x}, Op::Args{x, x, x},
                 Op::Args{dy, x, tensor(4, 3)}, Op::Args{dy, tensor(4, 8, 2), x},
                 Op::Args{tensor(2, 2, -1), x, x}})
    require(!reg.can_prepare<Op>(ctx, a, {}, Policy{id}), "bad layout or shape");
  for (auto t : {tensor(0, 0), Tensor(nullptr, {0}, dtype, ctx.device)}) {
    Op::Args empty{t, t, t};
    reg.prepare<Op>(ctx, empty, {}).run(ctx, empty);
  }
  Buffer in({0, 2, 4, 3}), out({-97, -97, -97, -97});
  Op::Args shared{Tensor(in.data.get(), {2}, dtype, ctx.device),
                  Tensor(in.data.get(), {4}, dtype, ctx.device),
                  Tensor(out.data.get(), {4}, dtype, ctx.device)};
  // Buffer initializes its storage on the default stream.
  checked(cudaStreamSynchronize(nullptr));
  auto plan = reg.prepare<Op>(ctx, shared, {});
  require(plan.provider_id() == id, "unexpected default");
  plan.run(ctx, shared);
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
  auto got = out.read();
  require(got[0] == 0 && got[2] == 0 && std::abs(got[1] - 6.5447055f) < 1.e-6f &&
          std::abs(got[3] - 3.5231883f) < 1.e-6f, "shared read inputs");
  std::cout << "empty, invalid layouts, rank one and read aliases PASS\n";
}
} // namespace

int main() {
  try {
    checked(cudaSetDevice(0));
    Stream s, t;
    Context first{Device(Device::Type::kNvidia, 0)}, second{first.device};
    first.stream = s.handle;
    second.stream = t.handle;
    boundaries(first);
    for (auto w : {1024, 257, 12288}) {
      const auto gap = w == 257 ? 5 : 0;
      exercise<__half>(first, second, DataType::kFloat16, w, gap);
      exercise<__nv_bfloat16>(first, second, DataType::kBFloat16, w, gap);
      exercise<float>(first, second, DataType::kFloat32, w, gap);
      exercise<double>(first, second, DataType::kFloat64, w, gap);
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
