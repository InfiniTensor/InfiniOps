#include "../metax_device_fixture.h"
#include <infini/ops/contracts/vocab_cross_entropy_backward.h>
#include <infini/ops/local_providers.h>
#include <cmath>
#include <cstdint>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Op = contracts::VocabCrossEntropyBackward;
constexpr auto fp = DataType::kFloat32;
unsigned launches;
mcStream_t submitted;
constexpr std::size_t rows = 10;

void test(const sdk::Registry &reg, Context ctx, std::size_t width, long stride) {
  const auto count = rows * width;
  const std::vector<std::int64_t> labels{
      0, std::int64_t(width - 1), 1023, 1024, 2048, -100, -1, std::int64_t(width), INT64_MIN, INT64_MAX};
  std::vector<float> raw(rows * 2);
  std::memcpy(raw.data(), labels.data(), raw.size() * sizeof(float));
  std::vector<float> logits(count + 2, 3.f), maxima(rows, 3.f), inverse(rows, 1.f / width);
  std::vector<float> grad(rows * 2, -2.f), initial(count + 2, 55.f);
  if (stride) {
    grad[2 * stride] = -0.f;
    grad[5 * stride] = 0.f; // Invalid targets stay NaN even with zero upstream gradient.
  }
  Buffer x(logits), ids(raw), m(maxima), inv(inverse), g(grad), out(initial);
  const auto matrix = [&](void *p) { return Tensor(p, {rows, width}, fp, ctx.device); };
  const auto bind = [&](Buffer &a, Buffer &b, Buffer &c, Buffer &d, Buffer &e, Buffer &f, int offset) {
    return Op::Args{matrix(static_cast<float *>(a.storage.get()) + offset),
                    Tensor(b.storage.get(), {rows}, DataType::kInt64, ctx.device),
                    Tensor(c.storage.get(), {rows}, fp, ctx.device),
                    Tensor(d.storage.get(), {rows}, fp, ctx.device),
                    Tensor(e.storage.get(), {rows}, fp, ctx.device, {stride}),
                    matrix(static_cast<float *>(f.storage.get()) + offset)};
  };
  const auto args = bind(x, ids, m, inv, g, out, 0);
  auto plan = reg.prepare<Op>(ctx, args, {});
  require(!plan.workspace_size_in_bytes(), "workspace");
  for (auto *p : {x.storage.get(), static_cast<void *>(static_cast<float *>(x.storage.get()) + 1),
                  ids.storage.get(), m.storage.get(), inv.storage.get(), g.storage.get()}) {
    const Op::Args bad{args.logits, args.targets, args.row_max, args.inverse_sum, args.grad_loss, matrix(p)};
    require(!reg.can_prepare<Op>(ctx, bad, {}), "prepare alias");
    require(!plan.run_if_supported(ctx, bad, {}), "run alias");
  }
  auto absent = ctx;
  absent.stream = nullptr;
  require(!reg.can_prepare<Op>(absent, args, {}), "null stream");

  Stream second;
  Buffer x2(logits), ids2(raw), m2(maxima), inv2(inverse), g2(grad), out2(initial);
  const auto rebound = bind(x2, ids2, m2, inv2, g2, out2, 1);
  check(mcDeviceSynchronize());
  for (int offset : {0, 1}) {
    if (offset) ctx.stream = second.value;
    launches = 0;
    plan.run(ctx, offset ? rebound : args);
    require(launches == 1 && submitted == ctx.stream, "stream or launch count");
    check(mcStreamSynchronize(submitted));
    const auto y = (offset ? out2 : out).read();
    for (std::size_t j = 0; j < y.size(); ++j) {
      if (j < std::size_t(offset) || j >= count + offset) {
        require(y[j] == initial[j], "guard");
        continue;
      }
      const auto row = (j - offset) / width, col = (j - offset) % width;
      if (row >= 5) require(std::isnan(y[j]), "invalid target");
      else {
        const float ref = (inverse[row] - float(col == std::size_t(labels[row]))) * grad[row * stride];
        require(!std::memcmp(&ref, &y[j], sizeof(float)), "gradient");
      }
    }
  }
  require(x.matches(logits) && ids.matches(raw) && m.matches(maxima) && inv.matches(inverse) &&
          g.matches(grad) && x2.matches(logits) && ids2.matches(raw) && m2.matches(maxima) &&
          inv2.matches(inverse) && g2.matches(grad), "input changed");
  std::cout << "PASS width=" << width << " stride=" << stride << std::endl;
}
} // namespace

extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **, size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args,
                                         size_t bytes, mcStream_t stream) {
  ++launches;
  submitted = stream;
  return __real_mcLaunchKernel(fn, grid, block, args, bytes, stream);
}

int main() {
  int count = 0;
  check(mcGetDeviceCount(&count));
  require(count == 1, "isolate one MetaX device");
  check(mcSetDevice(0));
  infini::rt::set_runtime_device_type(Device::Type::kMetax);
  Stream stream;
  Context ctx(Device(Device::Type::kMetax, 0));
  ctx.stream = stream.value;
  sdk::Registry reg;
  sdk::register_local_providers(reg);
  reg.freeze();
  for (auto width : {16383, 16384, 151937})
    for (auto stride : {0, 1, 2}) test(reg, ctx, width, stride);
}
