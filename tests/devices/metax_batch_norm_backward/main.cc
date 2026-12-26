#include "../metax_device_fixture.h"

#include <infini/ops/contracts/batch_norm_backward.h>
#include <infini/ops/local_providers.h>
#include <cmath>
#include <iostream>
#include <limits>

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
  auto reject = [&](const Op::Args &bad) {
    try {
      plan.call(ctx, bad);
    } catch (const std::invalid_argument &) {
      return;
    }
    throw std::runtime_error("BN accepted overlapping tensors");
  };
  auto alias = rebound;
  alias.grad_input.emplace(args.input);
  reject(alias);
  alias.grad_input.emplace(input.storage.get(), image, DataType::kFloat32, ctx.device);
  reject(alias);  // Partial overlap, one element before the input.
  auto same_output = rebound;
  same_output.grad_bias.emplace(*rebound.grad_weight);
  reject(same_output);
  require(input.matches(x) && gw2.matches(dw), "rejected invocation wrote data");

  Stream second;
  Context other(ctx.device);
  other.stream = second.value;
  // mcDNN descriptors belong to the preparing stream. The handle-free
  // fallback can move after completion of the previous submission.
  bool rejected = false;
  try {
    plan.call(other, rebound);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected == affine, "unexpected BN stream ownership");
  check(mcStreamSynchronize(second.value));
  // Distinct destinations catch a skipped submission on the new stream.
  Buffer gx3(blank), gw3(small), gb3(small);
  auto next = rebound;
  next.grad_input.emplace(tensor(gx3, image));
  next.grad_weight.emplace(tensor(gw3, parameter));
  next.grad_bias.emplace(tensor(gb3, parameter));
  auto fresh = registry.prepare<Op>(other, next, attrs);
  fresh.call(other, next);
  check(mcStreamSynchronize(second.value));
  require(gx3.matches(dx) && gw3.matches(dw) && gb3.matches(db), "new stream gradients");
  if (side == 4 && affine) {
    for (unsigned mask = 0; mask < 8; ++mask) {
      Buffer ox(blank), ow(small), ob(small);
      Op::Args partial{rebound.grad_out, rebound.input, rebound.saved_mean,
                       rebound.saved_invstd, rebound.weight, {}, {}, {}};
      if (mask & 1) partial.grad_input.emplace(tensor(ox, image));
      if (mask & 2) partial.grad_weight.emplace(tensor(ow, parameter));
      if (mask & 4) partial.grad_bias.emplace(tensor(ob, parameter));
      auto optional = registry.prepare<Op>(ctx, partial, {});
      optional.call(ctx, partial);
      check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
      require(ox.matches(mask & 1 ? dx : blank) && ow.matches(mask & 2 ? dw : small) &&
                  ob.matches(mask & 4 ? db : small), "optional gradients without epsilon");
    }
  }
  std::cout << "C=" << channels << " side=" << side << " affine=" << affine << " passed\n";
}

void special_values(const sdk::Registry &registry, Context ctx) {
  // Without epsilon, the saved-statistics path must normalize before
  // multiplying. A raw dot product overflows on the first channel.
  const auto nan = std::numeric_limits<float>::quiet_NaN();
  const auto inf = std::numeric_limits<float>::infinity();
  const std::vector<float> values{0x1p126f, -0x1p126f, nan, 1, 1, -1};
  const std::vector<float> grads{4, -4, 1, 2, inf, -inf};
  Buffer x(values), dy(grads), mean({0, 0, 0}), inv({0x1p-126f, 1, 1});
  Buffer dx(std::vector<float>(6, -1)), dw({-1, -1, -1}), db({-1, -1, -1});
  auto view = [&](Buffer &b, bool image = false) {
    return Tensor(b.storage.get(), image ? Tensor::Shape{1, 3, 1, 2} : Tensor::Shape{3},
                  DataType::kFloat32, ctx.device);
  };
  Op::Args args{view(dy, true), view(x, true), view(mean), view(inv), {},
                view(dx, true), view(dw), view(db)};
  auto plan = registry.prepare<Op>(ctx, args, {});
  plan.call(ctx, args);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  const auto gx = dx.read(), gw = dw.read(), gb = db.read();
  require(gx[0] == 0 && gx[1] == 0 && gw[0] == 8 && gb[0] == 0, "overflow in dot product");
  require(std::isnan(gx[2]) && std::isnan(gx[3]) && std::isnan(gw[1]) && gb[1] == 3,
          "NaN propagation");
  require(std::isnan(gx[4]) && std::isnan(gx[5]) && gw[2] == inf && std::isnan(gb[2]),
          "infinite upstream gradient");
  require(x.matches(values) && dy.matches(grads), "special inputs changed");
  std::cout << "saved-stat special values passed\n";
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
  special_values(registry, ctx);
  for (std::size_t side : {32, 16, 8, 4}) {
    exercise(registry, ctx, 2048 / side, side, true);
    exercise(registry, ctx, 2048 / side, side, false);
  }
}
