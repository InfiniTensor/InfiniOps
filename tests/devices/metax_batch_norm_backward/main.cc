#include "../metax_device_fixture.h"

#include <infini/ops/contracts/batch_norm_backward.h>
#include <infini/ops/local_providers.h>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Op = contracts::BatchNormBackward;

void exercise(const sdk::Registry &registry, Context ctx, std::size_t channels,
              std::size_t side, bool affine) {
  const auto plane = side * side, count = 32 * plane, size = channels * count;
  const Tensor::Shape image{32, channels, side, side}, parameter{channels};
  // Guard both ends, with a one-float offset from the allocation base.
  auto tensor = [&](Buffer &buffer, const Tensor::Shape &shape) {
    return Tensor(static_cast<float *>(buffer.storage.get()) + 1, shape,
                  DataType::kFloat32, ctx.device);
  };
  const std::vector<float> blank(size + 2, -99.f), small(channels + 2, -99.f);
  auto x = blank, dy = blank, dx = blank;
  auto mean = small, inv = small, gamma = small, dw = small, db = small;
  for (std::size_t c = 1; c <= channels; ++c) {
    mean[c] = float(c % 7) - 3;
    inv[c] = c % 2 ? 0.5f : 0.25f;
    gamma[c] = c % 3 ? -2.f : 1.f;
    dw[c] = count;
    db[c] = 2 * count;
  }
  // xhat alternates -1,+1. dy = 2 + xhat + residual. The residual
  // has zero sum and zero correlation with xhat in every four values.
  for (std::size_t i = 0; i < size; ++i) {
    const auto c = 1 + i / plane % channels;
    const float z = (i & 1) ? 1.f : -1.f, residual = (i & 2) ? 1.f : -1.f;
    x[i + 1] = mean[c] + z / inv[c];
    dy[i + 1] = 2 + z + residual;
    dx[i + 1] = residual * inv[c] * (affine ? gamma[c] : 1.f);
  }
  Buffer input(x), grad(dy), m(mean), s(inv), w(gamma);
  Buffer gx(blank), gw(small), gb(small);
  Op::Args args{tensor(grad, image), tensor(input, image), tensor(m, parameter),
                tensor(s, parameter), {}, tensor(gx, image), tensor(gw, parameter),
                tensor(gb, parameter)};
  if (affine) args.weight.emplace(tensor(w, parameter));
  const Op::Attrs attrs{1e-5};
  auto plan = registry.prepare<Op>(ctx, args, attrs);
  plan.call(ctx, args);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  require(gx.matches(dx) && gw.matches(dw) && gb.matches(db), "incorrect BN gradients or guards");

  require(s.matches(inv), "saved invstd changed");
  // Rebind the saved statistics and destinations on the same plan. A
  // stale pointer or recomputed inverse standard deviation changes dx/dw.
  for (std::size_t c = 1; c <= channels; ++c) {
    inv[c] *= 0.5f;
    dw[c] *= 0.5f;
  }
  for (std::size_t i = 0; i < size; ++i) {
    const auto c = 1 + i / plane % channels;
    const float z = (i & 1) ? 1.f : -1.f;
    dx[i + 1] = (dy[i + 1] - 2.f - z * 0.25f) * inv[c] * (affine ? gamma[c] : 1.f);
  }
  Buffer s2(inv), gx2(blank), gw2(small), gb2(small);
  const Op::Args rebound{args.grad_out, args.input, args.saved_mean, tensor(s2, parameter),
                         args.weight, tensor(gx2, image), tensor(gw2, parameter),
                         tensor(gb2, parameter)};
  plan.call(ctx, rebound);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  require(gx2.matches(dx) && gw2.matches(dw) && gb2.matches(db), "saved invstd rebind");
  require(input.matches(x) && grad.matches(dy) && m.matches(mean) && s2.matches(inv) &&
              w.matches(gamma), "BN read operand changed");
  auto alias = rebound;
  alias.grad_input.emplace(args.input);
  bool rejected = false;
  try {
    plan.call(ctx, alias);
  } catch (const std::exception &) {
    rejected = true;
  }
  require(rejected && input.matches(x), "aliased input must be rejected");
  std::cout << "C=" << channels << " side=" << side << " affine=" << affine << " passed\n";
}
} // namespace

int main() {
  int count = 0;
  check(mcGetDeviceCount(&count));
  require(count == 1, "isolate one MetaX device");
  check(mcSetDevice(0));
  infini::rt::set_runtime_device_type(Device::Type::kMetax);
  Stream stream;
  Context ctx(Device(Device::Type::kMetax, 0));
  ctx.stream = stream.value;
  sdk::Registry registry;
  sdk::register_local_providers(registry);
  registry.freeze();
  for (std::size_t side : {32, 16, 8, 4}) {
    exercise(registry, ctx, 2048 / side, side, true);
    exercise(registry, ctx, 2048 / side, side, false);
  }
}
