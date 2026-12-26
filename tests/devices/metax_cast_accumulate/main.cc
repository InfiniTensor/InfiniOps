#include "../metax_device_fixture.h"
#include <infini/ops/contracts/cast_accumulate.h>
#include <infini/ops/local_providers.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>

namespace {
unsigned launches, blocks;
mcStream_t observed;
bool fail_launch, stale_id;
} // namespace

// Interpose only on the attached provider, never on the installed SDK.
extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **, size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args,
                                         size_t bytes, mcStream_t stream) {
  ++launches;
  blocks = grid.x;
  observed = stream;
  if (fail_launch) block.x = 0;
  return __real_mcLaunchKernel(fn, grid, block, args, bytes, stream);
}

extern "C" mcError_t __real_mcCtxGetId(mcCtx_t, unsigned long long *);
extern "C" mcError_t __wrap_mcCtxGetId(mcCtx_t ctx, unsigned long long *id) {
  const auto status = __real_mcCtxGetId(ctx, id);
  if (stale_id && status == mcSuccess) ++*id;
  return status;
}

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Op = contracts::CastAccumulate;
constexpr auto bf = DataType::kBFloat16, hf = DataType::kFloat16, fp = DataType::kFloat32;
constexpr size_t low = 2u << 20, high = 24u << 20;

float decode(uint16_t bits, DataType type) {
  if (type == bf) {
    const uint32_t word = uint32_t(bits) << 16;
    float value;
    std::memcpy(&value, &word, sizeof(value));
    return value;
  }
  const unsigned mantissa = bits & 1023;
  const int exponent = (bits >> 10) & 31;
  float value = exponent == 31 ? (mantissa ? std::numeric_limits<float>::quiet_NaN()
                                           : std::numeric_limits<float>::infinity())
                               : std::ldexp(float(mantissa + (exponent ? 1024 : 0)),
                                            exponent ? exponent - 25 : -24);
  return bits & 0x8000 ? -value : value;
}

void exercise(const sdk::Registry &reg, Context ctx, mcStream_t second, DataType type, size_t n) {
  // Repeat all 65536 encodings against signed zeros, subnormals, infinities,
  // cancellation, overflow and half-ULP ties. Guard both ends of each view.
  std::vector<uint16_t> input(n + 16, 0x5aa5);
  std::vector<float> initial(n + 16, -37.5f);
  const float seeds[] = {0.f, -0.f, 1.f, -1.f, 0x1.000002p0f, 0x1p-149f,
                         -0x1p-149f, 0x1.fffffep127f, -0x1.fffffep127f,
                         INFINITY, -INFINITY, NAN};
  Buffer source(std::vector<float>((input.size() + 1) / 2)), out(initial);
  auto *x = static_cast<uint16_t *>(source.storage.get());
  auto *y = static_cast<float *>(out.storage.get());
  auto args = [&](size_t xi, size_t yi) {
    return Op::Args{Tensor(x + xi, {n}, type, ctx.device), Tensor(y + yi, {n}, fp, ctx.device)};
  };
  auto plan = reg.prepare<Op>(ctx, args(4, 4), {});
  require(plan.provider_id() == std::string("metax.maca.cast_accumulate:") + Op::hash &&
              !plan.workspace_size_in_bytes() && !plan.capture_safe(), "unexpected default plan");
  const bool packed = type == bf && low <= n && n <= high;
  for (unsigned pass = 0; pass < (n == low + 3 && packed ? 4u : 1u); ++pass) {
    const unsigned xi = 4 + (pass == 1), yi = 4 + (pass == 2);
    if (pass) ctx.stream = second;
    for (size_t i = 0; i < n; ++i) {
      const auto bits = uint16_t(i);
      input[i + xi] = bits;
      const auto group = (i >> 16) % 13;
      initial[i + yi] = group == 12 ? -decode(bits, type) : seeds[group];
    }
    check(mcMemcpy(x, input.data(), input.size() * 2, mcMemcpyHostToDevice));
    check(mcMemcpy(y, initial.data(), out.bytes, mcMemcpyHostToDevice));
    launches = 0;
    plan.run(ctx, args(xi, yi));
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    const bool vectorized = packed && xi == 4 && yi == 4;
    const unsigned width = vectorized ? 1024 : 256;
    require(launches == 1 && observed == ctx.stream &&
                blocks == std::min<size_t>(65535, (n + width - 1) / width), "wrong route or stream");
    std::vector<uint16_t> after(input.size());
    check(mcMemcpy(after.data(), x, input.size() * 2, mcMemcpyDeviceToHost));
    require(input == after, "source overwritten");
    const auto actual = out.read();
    for (size_t i = 0; i < actual.size(); ++i) {
      float expected = initial[i];
      if (i >= yi && i < yi + n)
        expected = float(double(expected) + double(decode(input[i - yi + xi], type)));
      if (std::isnan(expected) ? !std::isnan(actual[i]) :
          std::memcmp(&actual[i], &expected, sizeof(float)) != 0) {
        std::cerr << "n=" << n << " index=" << i << " expected=" << expected
                  << " got=" << actual[i] << '\n';
        throw std::runtime_error("CastAccumulate value or guard mismatch");
      }
    }
    std::cout << (type == bf ? "bf16 " : "fp16 ") << n << " offsets=" << xi << "," << yi
              << " grid=" << blocks << (vectorized ? " packed" : " scalar") << std::endl;
  }
}

// Keep two disjoint accumulators alive through multiple backwards. A new
// source (and sometimes a different stream) is bound on every submission.
// The odd row pitch makes a row-by-row vector assumption invalid.
void accumulated_gradients(const sdk::Registry &reg, Context ctx, mcStream_t second, DataType type) {
  constexpr size_t rows = 1025, cols = 4099, n = rows * cols;
  constexpr size_t span = (n + 19) & ~size_t(3);
  std::vector<uint16_t> gradients(3 * span, 0x5aa5);
  std::vector<float> reference(2 * span, -37.5f);
  const uint16_t one = type == bf ? 0x3f80 : 0x3c00;
  const uint16_t tie = type == bf ? 0x3380 : 0x0001; // 2^-24
  const size_t src[] = {4, span + 5, 2 * span + 4};
  const size_t dst[] = {4, span + 5};
  for (size_t i = 0; i < n; ++i) {
    // 1 + 2^-24 rounds to 1. The following -1 must leave +0.
    // Alternate lanes keep the odd low FP32 bit to test ties-to-even.
    reference[dst[0] + i] = i % 2 ? 0x1.000002p0f : 1.f;
    reference[dst[1] + i] = -reference[dst[0] + i];
    gradients[src[0] + i] = tie;
    gradients[src[1] + i] = one ^ 0x8000;
    gradients[src[2] + i] = i % 3 ? one : tie;
  }
  Buffer input(std::vector<float>(gradients.size() / 2)), output(reference);
  auto *x = static_cast<uint16_t *>(input.storage.get());
  auto *y = static_cast<float *>(output.storage.get());
  check(mcMemcpy(x, gradients.data(), input.bytes, mcMemcpyHostToDevice));
  auto args = [&](size_t s, size_t d) {
    return Op::Args{Tensor(x + src[s], {rows, cols}, type, ctx.device),
                    Tensor(y + dst[d], {rows, cols}, fp, ctx.device)};
  };
  auto plan = reg.prepare<Op>(ctx, args(0, 0), {});
  const auto first = ctx.stream;
  launches = 0;
  for (unsigned step = 0; step < 6; ++step) {
    const unsigned d = step % 2, s = (step * 2) % 3;
    ctx.stream = step / 2 == 1 ? second : first;
    plan.run(ctx, args(s, d));
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    require(launches == step + 1 && observed == ctx.stream, "gradient submission or stream");
    for (size_t i = 0; i < n; ++i)
      reference[dst[d] + i] += decode(gradients[src[s] + i], type);
    require(output.matches(reference), "gradient rounding, rebind or guard");
  }
  std::vector<uint16_t> actual(gradients.size());
  check(mcMemcpy(actual.data(), x, input.bytes, mcMemcpyDeviceToHost));
  require(actual == gradients, "gradient storage modified");
  std::cout << (type == bf ? "bf16" : "fp16") << " gradient rebind 1025x4099 pass\n";
}

void rejection_and_recovery(const sdk::Registry &reg, Context ctx) {
  Tensor empty(nullptr, {0, 11}, bf, ctx.device), dst(nullptr, {0, 11}, fp, ctx.device);
  launches = 0;
  reg.prepare<Op>(ctx, {empty, dst}, {}).run(ctx, {empty, dst});
  const std::vector<float> ones(64, 1.f);
  Buffer input(ones), output(ones);
  auto *x = static_cast<float *>(input.storage.get());
  auto *y = static_cast<float *>(output.storage.get());
  auto view = [&](void *p, DataType type, size_t n = 16, ptrdiff_t stride = 1) {
    return Tensor(p, {n}, type, ctx.device, {stride});
  };
  const auto src = view(x, bf), out = view(y, fp);
  const Op::Args valid{src, out};
  auto plan = reg.prepare<Op>(ctx, valid, {});
  auto reject = [&](const Context &c, Op::Args args) {
    require(!reg.can_prepare<Op>(c, args, {}) && !plan.run_if_supported(c, args, {}),
            "invalid prepare or rebind accepted");
  };
  reject(ctx, {src, view(x, fp)});
  reject(ctx, {src, view(x + 1, fp)});
  reject(ctx, {view(y + 1, bf), out});
  reject(ctx, {view(x, bf, 15), out});
  reject(ctx, {view(x, fp), out});
  reject(ctx, {src, view(y, bf)});
  reject(ctx, {view(x, bf, 16, 2), out});
  reject(ctx, {src, view(y, fp, 16, 2)});
  reject(ctx, {src, view(y, fp, 16, 0)});
  reject(ctx, {view(reinterpret_cast<char *>(x) + 1, bf), out});
  reject(ctx, {src, view(reinterpret_cast<char *>(y) + 2, fp)});
  auto other = ctx;
  other.stream = nullptr;
  reject(other, valid);
  stale_id = true;
  require(!plan.run_if_supported(ctx, valid, {}), "reused context accepted");
  stale_id = false;
  mcCtx_t active{}, alternate{};
  check(mcCtxGetCurrent(&active));
  check(mcCtxCreate(&alternate, 0, 0));
  {
    Stream foreign;
    other.stream = foreign.value;
    Buffer u(ones), v(ones);
    require(!plan.run_if_supported(other, {view(u.storage.get(), bf), view(v.storage.get(), fp)}, {}),
            "alternate context accepted");
    check(mcCtxSetCurrent(active));
    reject(other, valid);
    check(mcCtxSetCurrent(alternate));
  }
  check(mcCtxDestroy(alternate));
  check(mcCtxSetCurrent(active));
  require(!launches && output.matches(ones), "empty or rejected case submitted work");
  check(mcGetLastError());
  fail_launch = true;
  auto failed = [&] {
    try { plan.run(ctx, valid); }
    catch (const std::runtime_error &) { return true; }
    return false;
  };
  require(failed() && launches == 1 && mcPeekAtLastError() != mcSuccess, "launch failure lost");
  fail_launch = false;
  require(failed() && launches == 1, "submitted after a pending launch error");
  mcGetLastError();
  require(output.matches(ones), "failed launch modified output");
  plan.run(ctx, valid);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  auto expected = ones;
  for (size_t i = 1; i < 16; i += 2) expected[i] += 1.f;
  require(launches == 2 && output.matches(expected), "recovery failed");
}
} // namespace

int main() try {
  using namespace infini::ops;
  using namespace infini::ops::verification::metax_fixture;
  int count = 0;
  check(mcGetDeviceCount(&count));
  require(count == 1, "Expose one MetaX device");
  check(mcSetDevice(0));
  infini::rt::set_runtime_device_type(Device::Type::kMetax);
  Stream first, second;
  Context ctx(Device(Device::Type::kMetax, 0));
  ctx.stream = first.value;
  sdk::Registry reg;
  sdk::register_local_providers(reg);
  reg.freeze();
  rejection_and_recovery(reg, ctx);
  accumulated_gradients(reg, ctx, second.value, bf);
  accumulated_gradients(reg, ctx, second.value, hf);
  for (size_t n : {size_t(1), size_t(3), size_t(65536), low - 1, low, low + 1, low + 2,
                   low + 3, low + 1023, low + 1024, high - 1, high, high + 1})
    exercise(reg, ctx, second.value, bf, n);
  exercise(reg, ctx, second.value, hf, low + 3);
  std::cout << "METAX_CAST_ACCUMULATE_PASS\n";
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
