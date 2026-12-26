#include "../../metax_device_fixture.h"
#include <infini/ops/contracts/mul_scalar.h>
#include <infini/ops/local_providers.h>

#include <cmath>
#include <limits>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Op = contracts::MulScalar;

unsigned launches;
mcStream_t last_stream;
} // namespace

extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **, size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args,
                                          size_t bytes, mcStream_t stream) {
  ++launches;
  last_stream = stream;
  return __real_mcLaunchKernel(fn, grid, block, args, bytes, stream);
}

namespace {
void verify(const Buffer &buffer, const std::vector<float> &expected) {
  const auto actual = buffer.read();
  require(expected.size() == actual.size(), "wrong allocation size");
  for (size_t i = 0; i < actual.size(); ++i)
    require(std::isnan(expected[i]) ? std::isnan(actual[i])
                                    : std::memcmp(&expected[i], &actual[i], sizeof(float)) == 0,
            "wrong product, zero sign or guard");
}

void exercise(const sdk::Registry &reg, Context ctx, mcStream_t second,
              size_t width, double alpha, size_t rows = 1) {
  const size_t n = rows * width;
  using Limits = std::numeric_limits<float>;
  const float edges[] = {0.f, -0.f, Limits::denorm_min(), -Limits::min(), Limits::max(),
                         Limits::infinity(), -Limits::infinity(), Limits::quiet_NaN()};
  std::vector<float> values(n + 8, 73.f), guard(n + 8, -37.f);
  for (size_t i = 0; i < n; ++i)
    values[i + 4] = i < 8 ? edges[i] : (int(i % 233) - 116) * 0.1875f;

  const auto view = [&](Buffer &buf, size_t offset) {
    return Tensor(static_cast<float *>(buf.storage.get()) + offset, {rows, width}, DataType::kFloat32, ctx.device);
  };
  Buffer x(values), y(guard);
  const Op::Args initial{view(x, 4), view(y, 4)};
  auto plan = reg.prepare<Op>(ctx, initial, {alpha});
  require(plan.provider_id() == "metax.maca.mul_scalar" && !plan.workspace_size_in_bytes(),
          "unexpected provider or workspace");
  launches = 0;
  // Equal FP32 factors are not sufficient for the plan's double representation key.
  const double changed = alpha == 0.0 ? -alpha : std::nextafter(alpha, 0.0);
  require(!plan.run_if_supported(ctx, initial, {changed}), "changed scalar accepted");
  if (n > 1) {
    const Op::Args partial{initial.input, view(x, 5)};
    require(!reg.can_prepare<Op>(ctx, partial, {alpha}) && !plan.run_if_supported(ctx, partial, {alpha}),
            "partial alias accepted");
  }
  auto missing = ctx;
  missing.stream = nullptr;
  require(!plan.run_if_supported(missing, initial, {alpha}) && !launches, "invalid submission");
  plan.call(ctx, initial);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  require(launches == (n != 0) && (!n || last_stream == ctx.stream), "initial launch");
  auto expected = guard;
  for (size_t i = 0; i < n; ++i)
    expected[i + 4] = values[i + 4] * static_cast<float>(alpha);
  verify(y, expected);
  require(x.matches(values), "modified disjoint input");

  // Reuse the disjoint plan on a new stream with an exact alias one float off alignment.
  ctx.stream = second;
  auto rebound = values;
  for (size_t i = 0; i < n; ++i)
    rebound[i + 1] = -values[i + 4];
  Buffer z(rebound);
  const auto alias = view(z, 1);
  launches = 0;
  require(plan.run_if_supported(ctx, {alias, alias}, {alpha}), "exact alias rejected");
  check(mcStreamSynchronize(second));
  require(launches == (n != 0) && (!n || last_stream == second), "rebound launch");
  for (size_t i = 0; i < n; ++i)
    rebound[i + 1] *= static_cast<float>(alpha);
  verify(z, rebound);
  verify(y, expected);
  require(x.matches(values), "stale input binding");

  // Return to the original allocation, this time writing the aligned input itself.
  const auto aligned = initial.input;
  launches = 0;
  require(plan.run_if_supported(ctx, {aligned, aligned}, {alpha}), "aligned alias rejected");
  check(mcStreamSynchronize(second));
  require(launches == (n != 0) && (!n || last_stream == second), "aligned launch");
  for (size_t i = 0; i < n; ++i)
    values[i + 4] *= static_cast<float>(alpha);
  verify(x, values);
  verify(y, expected);
  verify(z, rebound);
}
} // namespace

int main() {
  check(mcSetDevice(0));
  infini::rt::set_runtime_device_type(Device::Type::kMetax);
  Stream first, second;
  Context ctx(Device(Device::Type::kMetax, 0));
  ctx.stream = first.value;
  sdk::Registry reg;
  sdk::register_local_providers(reg);
  reg.freeze();
  for (size_t n : {0, 1, 63, 64, 255, 256, 257, 407, 1152, 1628, 3256, 4096, 4097})
    for (double alpha : {1.f / 256.f, 1.f / 1152.f, 1.f / 2560.f, 1.f / 4096.f, -0.f, -1.25f})
      exercise(reg, ctx, second.value, n, alpha);

  // Check row and block tails around the 2^21 element boundary.
  for (size_t rows : {1820, 1821})
    exercise(reg, ctx, second.value, 1152, 1.f / 1152.f, rows);
  for (size_t rows : {511, 512})
    exercise(reg, ctx, second.value, 4096, 1.f / 4096.f, rows);
}
