#include <infini/ops/contracts/clamp_scalar.h>
#include <infini/ops/contracts/is_inf.h>
#include <infini/ops/contracts/masked_fill_scalar.h>
#include <infini/ops/contracts/max_dim.h>
#include <infini/ops/contracts/safe_softmax.h>
#include <infini/ops/contracts/softmax.h>
#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <iostream>
#include <string>
#include <strings.h>

namespace {
enum class Fault { none, wrong_owner, query_error };
void *rebound_stream = nullptr;
Fault fault = Fault::none;
int queries = 0;
} // namespace

// Test-only interposition on the second real stream. Never access another GPU.
extern "C" int hipStreamGetDevice(void *stream, int *owner) {
  static auto real = reinterpret_cast<int (*)(void *, int *)>(dlsym(RTLD_NEXT, "hipStreamGetDevice"));
  if (!real) return 1;
  const int rc = real(stream, owner);
  if (rc != 0 || stream != rebound_stream) return rc;
  ++queries;
  if (fault == Fault::wrong_owner) ++*owner;
  return fault == Fault::query_error ? 1 : 0;
}

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Op = contracts::SafeSoftmax;
constexpr auto fp = DataType::kFloat32;
constexpr unsigned width = 4096;

struct Storage {
  std::unique_ptr<void, decltype(&cudaFree)> data{nullptr, cudaFree};
  explicit Storage(std::size_t words) {
    void *p = nullptr;
    checked(cudaMalloc(&p, words * sizeof(float)));
    data.reset(p);
    checked(cudaMemset(p, 0x5a, words * sizeof(float)));
  }
  float *ptr() const { return static_cast<float *>(data.get()); }
};

enum Path { Chain, Fused, Raw, Repeat, Paths };
constexpr unsigned batch = 512;
using Floats = std::vector<float>;

float score(unsigned r, unsigned c, bool special) {
  if (special) {
    switch (r % 16) {
    case 0: return -INFINITY;
    case 1: return c == 0 ? NAN : -INFINITY;
    case 2: return c == width - 1 ? INFINITY : -INFINITY;
    case 3: return c == 255 ? -FLT_MAX : -INFINITY;
    case 4: return -FLT_MAX;
    case 5: return c == width - 1 ? -0.f : -INFINITY;
    case 6: return c == 256 ? INFINITY : 2.f;
    case 7: return c == width - 1 ? -NAN : 0.f;
    case 8: return c == 0 ? 0.f : -18.f;
    case 9: return c % 2 ? 0.f : -0.f;
    case 10: return c == 2048 ? FLT_MAX : -FLT_MAX;
    case 11: return c == 2047 ? NAN : (c ? -INFINITY : INFINITY);
    case 12:
      if (c % 3) return -INFINITY;
      break;
    case 13: return c == 63 ? __builtin_bit_cast(float, 0x7fc12345U) : -INFINITY;
    case 14: return c == 64 ? __builtin_bit_cast(float, 0xffc23456U) : 1.f;
    case 15: return c == 127 ? __builtin_bit_cast(float, 0x7f800123U) : -INFINITY;
    }
  }
  unsigned x = r * width + c + 17;
  x = (x ^ (x >> 16)) * 0x7feb352dU;
  x = (x ^ (x >> 15)) * 0x846ca68bU;
  return float(int(x >> 8) - (1 << 23)) * 0x1p-20f;
}

bool same(float a, float b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }

void verify(const std::array<float *, Paths> &out, float *input, unsigned rows,
            unsigned offset, bool special) {
  std::array<Floats, Paths + 1> host;
  for (auto &h : host) h.resize(batch * width);
  std::size_t masked = 0, nan = 0, bit_errors = 0, math_errors = 0;
  double max_error = 0;
  for (unsigned start = 0; start < rows; start += batch) {
    const unsigned n = std::min(batch, rows - start);
    for (unsigned p = 0; p <= Paths; ++p) {
      const auto src = p == Paths ? input : out[p];
      checked(cudaMemcpy(host[p].data(), src + start * width, n * width * sizeof(float),
                         cudaMemcpyDeviceToHost));
    }
    for (unsigned r = 0; r < n; ++r) {
      const unsigned base = r * width;
      const float *x = host[Paths].data() + base;
      double peak = -INFINITY, sum = 0;
      bool invalid = false;
      for (unsigned c = 0; c < width; ++c) {
        require(same(x[c], score(start + r, c, special)), "input modified");
        invalid |= std::isnan(x[c]) || x[c] == INFINITY;
        peak = std::max(peak, double(x[c]));
      }
      const bool empty = !invalid && peak == -INFINITY;
      masked += empty;
      nan += invalid;
      double e[width];
      if (!empty && !invalid)
        for (unsigned c = 0; c < width; ++c)
          sum += (e[c] = std::exp(double(x[c]) - peak));
      for (unsigned j = base; j < base + width; ++j) {
        bit_errors += !same(host[Repeat][j], host[Raw][j]);
        const float expected = empty ? 0.f : host[Raw][j];
        for (auto p : {Chain, Fused})
          bit_errors += !same(host[p][j], expected);
        if (empty || invalid) {
          math_errors += !std::isnan(host[Raw][j]);
        } else {
          const double ref = e[j - base] / sum;
          const double err = std::abs(host[Raw][j] - ref);
          max_error = std::max(max_error, err);
          math_errors += !(err <= 1e-9 + 3e-6 * ref);
        }
      }
    }
  }
  for (auto ptr : {input, out[Chain], out[Fused], out[Raw], out[Repeat]}) {
    unsigned guard[8];
    checked(cudaMemcpy(guard, ptr - offset, offset * 4, cudaMemcpyDeviceToHost));
    checked(cudaMemcpy(guard + offset, ptr + rows * width, (8 - offset) * 4, cudaMemcpyDeviceToHost));
    for (auto word : guard) require(word == 0x5a5a5a5a, "guard overwritten");
  }
  std::cout << "CHECK elements=" << rows * width << " empty_rows=" << masked
            << " nan_rows=" << nan << " bad_bits=" << bit_errors << " bad_math=" << math_errors
            << " max_abs=" << max_error << " input_guards_ok" << std::endl;
  require(!bit_errors && !math_errors, "verification failed");
}

void exercise(unsigned rows, unsigned offset, bool special) {
  constexpr unsigned warmup = 8, rounds = 32;
  const auto size = std::size_t(rows) * width + 8;
  Storage input(size), chain(size), fused(size), raw(size), repeat(size);
  Storage maxima(rows), indices(2 * rows), clipped(rows), mask(rows);
  auto x = input.ptr() + offset;
  std::array<float *, Paths> out{chain.ptr() + offset, fused.ptr() + offset, raw.ptr() + offset,
                                 repeat.ptr() + offset};
  Floats data(batch * width);
  for (unsigned start = 0; start < rows; start += batch) {
    const unsigned n = std::min(batch, rows - start);
    for (unsigned i = 0; i < n * width; ++i)
      data[i] = score(start + i / width, i % width, special);
    checked(cudaMemcpy(x + start * width, data.data(), n * width * sizeof(float),
                       cudaMemcpyHostToDevice));
  }
  Stream streams[2];
  Device device(Device::Type::kHygon, 0);
  Context ctx(device);
  ctx.stream = streams[0].handle;
  auto scores = [&](float *p) {
    return Tensor(p, {1, 16, 4096, width}, fp, device);
  };
  auto col = [&](Storage &s, DataType type) { return Tensor(s.ptr(), {rows, 1}, type, device); };
  using M = contracts::MaxDim;
  using C = contracts::ClampScalar;
  using I = contracts::IsInf;
  using F = contracts::MaskedFillScalar;
  using S = contracts::Softmax;
  const auto &reg = sdk::global_registry();
  S::Args sa{scores(x), scores(out[Chain])}, ordinary{scores(x), scores(out[Raw])};
  S::Args again{scores(x), scores(out[Repeat])};
  M::Args ma{Tensor(x, {rows, width}, fp, device), col(maxima, fp), col(indices, DataType::kInt64)};
  C::Args ca{ma.values, col(clipped, fp)};
  I::Args ia{ca.out, col(mask, DataType::kBool)};
  Tensor probs(out[Chain], {rows, width}, fp, device);
  F::Args fa{probs, ia.out, probs};
  auto sm = reg.prepare<S>(ctx, sa, {-1});
  auto maximum = reg.prepare<M>(ctx, ma, {1, true});
  auto clamp = reg.prepare<C>(ctx, ca, {-INFINITY, 0.0});
  auto is_inf = reg.prepare<I>(ctx, ia, {});
  auto fill = reg.prepare<F>(ctx, fa, {0.0});
  auto args = [&](float *p, float *q) -> Op::Args {
    return {Tensor(p, {rows, width}, fp, device), Tensor(q, {rows, width}, fp, device)};
  };
  const auto a = args(x, out[Fused]);
  const Op::Attrs attrs{special ? 1 : -1};
  // Prepare on a different pair of pointers and rebind both at execution.
  auto plan = reg.prepare<Op>(ctx, args(out[Raw], out[Repeat]), attrs);
  require(plan.provider_id() == std::string("hygon.dtk.safe_softmax:") + Op::hash,
          "SafeSoftmax provider");
  require(!plan.capture_safe() && plan.workspace_size_in_bytes() == 0, "unexpected plan traits");
  auto rejects = [&](const Op::Args &bad) {
    require(!reg.can_prepare<Op>(ctx, bad, attrs), "unsupported input accepted");
  };
  rejects({sa.input, sa.out});
  rejects({a.input, a.input});
  rejects(args(x, x + 1));
  rejects({Tensor(x, {rows, width}, fp, device, {1, rows}), a.out});
  rejects({a.input, Tensor(out[Fused], {rows, width}, fp, device, {1, rows})});
  rejects({Tensor(x, {rows, width}, DataType::kBFloat16, device),
           Tensor(out[Fused], {rows, width}, DataType::kBFloat16, device)});
  for (unsigned n : {0u, rows - 1, rows + 1})
    rejects({Tensor(x, {n, width}, fp, device), Tensor(out[Fused], {n, width}, fp, device)});
  rejects({Tensor(x, {rows, width - 1}, fp, device),
           Tensor(out[Fused], {rows, width - 1}, fp, device)});
  require(!reg.can_prepare<Op>(ctx, a, {0}), "non-last axis accepted");
  Context rebound(device);
  require(!reg.can_prepare<Op>(rebound, a, attrs), "null stream accepted");
  rebound.stream = streams[1].handle;
  rebound_stream = rebound.stream;
  plan.validate_execution(rebound, a);
  require(!plan.run_if_supported(rebound, args(x, x), attrs), "alias submitted on rebind");
  require(!plan.run_if_supported(rebound, a, {0}), "changed axis submitted on rebind");
  for (auto scenario : {Fault::wrong_owner, Fault::query_error}) {
    fault = scenario;
    queries = 0;
    require(!reg.can_prepare<Op>(rebound, a, attrs) && queries > 0, "bad stream accepted");
    queries = 0;
    require(!plan.run_if_supported(rebound, a, attrs) && queries > 0, "bad stream submitted");
    fault = Fault::none;
  }
  std::cout << "REJECT geometry dtype layout axis alias stream selection rebind OK" << std::endl;
  std::cout << "CASE " << rows << " width=" << width << " offset=" << offset
            << " special=" << special << " warmup=" << warmup << " rounds=" << rounds
            << " dim=" << attrs.dim << std::endl;
  std::cout << "PROVIDERS " << plan.provider_id() << " " << sm.provider_id() << " " << maximum.provider_id() << " "
            << clamp.provider_id() << " " << is_inf.provider_id() << " " << fill.provider_id()
            << std::endl;
  auto submit = [&](unsigned path) {
    if (path == Chain) {
      sm.run(ctx, sa);
      maximum.run(ctx, ma);
      clamp.run(ctx, ca);
      is_inf.run(ctx, ia);
      fill.run(ctx, fa);
    } else if (path == Raw || path == Repeat) {
      sm.run(ctx, path == Raw ? ordinary : again);
    } else {
      plan.run(ctx, a);
    }
  };
  // Observe pending work after returning from each launch, on both streams.
  {
    for (unsigned s = 0; s < 2; ++s) {
      auto stream = streams[s].handle;
      ctx.stream = stream;
      for (auto p : {Chain, Fused, Raw, Repeat}) {
        bool pending = false;
        for (int attempt = 0; attempt < 3 && !pending; ++attempt) {
          submit(p);
          const auto status = cudaStreamQuery(stream);
          pending = status == cudaErrorNotReady;
          if (!pending) checked(status);
          checked(cudaStreamSynchronize(stream));
        }
        std::cout << "ASYNC stream=" << s << " path=" << p << " pending=" << pending << std::endl;
        require(pending, "asynchronous submission not observed");
      }
    }
  }
  // Balance all positions and both directions. No allocation or preparation
  // in the interval from first submission to completion on the caller stream.
  using Clock = std::chrono::steady_clock;
  for (unsigned i = 0; i < warmup + rounds; ++i) {
    auto stream = streams[i % 2].handle;
    ctx.stream = stream;
    std::array<double, Paths> us;
    for (unsigned j = 0; j < Paths; ++j) {
      const unsigned p = (i + (i / Paths % 2 ? Paths - j : j)) % Paths;
      const auto start = Clock::now();
      submit(p);
      checked(cudaStreamSynchronize(stream));
      us[p] = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    }
    if (i >= warmup)
      std::cout << "US " << rows << " " << i - warmup << " " << us[Chain] << " "
                << us[Fused] << " " << us[Raw] << " " << us[Repeat] << std::endl;
  }
  verify(out, x, rows, offset, special);
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: hygon_safe_softmax EXPECTED_PCI_BUS_ID");
    int count = 0;
    checked(cudaGetDeviceCount(&count));
    require(count == 1, "map exactly one device");
    char bus[64]{};
    checked(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0));
    require(!strcasecmp(bus, argv[1]), "unexpected PCI device");
    checked(cudaSetDevice(0));
    std::cout << "VISIBLE " << count << " logical=0 PCI=" << bus << std::endl;
    // Isolate data effects from MaxDim's address-dependent uint4 admission.
    for (unsigned offset : {4u, 1u}) {
      exercise(65536, offset, false);
      exercise(65536, offset, true);
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
