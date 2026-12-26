// Standalone installed-SDK consumer. No ATen types or headers are required.
#include <infini/ops/contracts/gelu_backward.h>
#include <infini/ops/contracts/layer_norm_backward.h>
#include <infini/ops/contracts/layer_norm_training.h>
#include <infini/ops/contracts/safe_softmax.h>
#include <infini/ops/contracts/softmax_backward.h>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
const Device cpu(Device::Type::kCpu, 0);
const Context ctx(cpu);
constexpr auto fp = DataType::kFloat32;
Tensor matrix(float *x) { return Tensor(x, {2, 2}, fp, cpu); }
Tensor stats(float *x) { return Tensor(x, {2, 1}, fp, cpu); }
Tensor vector(float *x) { return Tensor(x, {2}, fp, cpu); }

template<class C> Policy aten_policy() { return Policy{std::string("aten.") + C::key}; }

void check(bool ok, const char *why) {
  if (!ok) throw std::runtime_error(why);
}
void near(float actual, double expected) {
  check(std::abs(actual - expected) < 2.e-6, "numerical mismatch");
}

void softmax() {
  const auto policy = aten_policy<contracts::SafeSoftmax>();
  float x[]{-INFINITY, -INFINITY, 1, 1}, y[4]{};
  contracts::SafeSoftmax::Args a{matrix(x), matrix(y)};
  auto plan = functional::prepare_safe_softmax_args(ctx, a, {-1}, policy);
  plan.run(ctx, a);
  check(y[0] == 0 && !std::signbit(y[0]) && y[1] == 0 && !std::signbit(y[1]), "masked row");
  near(y[2], .5); near(y[3], .5);
  float dy[]{1, 1, 3, 1}, dx[4]{};
  functional::softmax_backward_args(ctx, {matrix(dy), matrix(y), matrix(dx)}, {-1},
                                    aten_policy<contracts::SoftmaxBackward>());
  near(dx[0], 0); near(dx[1], 0); near(dx[2], .5); near(dx[3], -.5);
  float z[]{INFINITY, 0, NAN, -INFINITY}, result[4]{};
  plan.run(ctx, {matrix(z), matrix(result)});
  for (auto value : result) check(std::isnan(value), "nonfinite row");
  functional::safe_softmax_args(ctx, {matrix(x), matrix(result)}, {0}, policy);
  near(result[0], 0); near(result[1], 0); near(result[2], 1); near(result[3], 1);
  check(!functional::can_prepare_safe_softmax(ctx, a, {2}, policy), "invalid axis");
  Context bad(cpu);
  bad.stream = x;
  check(!functional::can_prepare_safe_softmax(bad, a, {}, policy), "foreign stream");
  bool rejected = false;
  try { plan.run(ctx, {matrix(z), matrix(z)}); } catch (const std::exception &) { rejected = true; }
  check(rejected, "aliased rebind");
}

void layer_norm() {
  float x[]{-1, 1, 0, 2}, w[]{2, 1}, b[]{1, -1}, y[4]{}, m[2]{}, r[2]{};
  const auto policy = aten_policy<contracts::LayerNormTraining>();
  functional::layer_norm_training_args(ctx, {matrix(x), vector(w), vector(b), matrix(y),
                                             stats(m), stats(r)}, {3.}, policy);
  near(m[0], 0); near(m[1], 1); near(r[0], .5); near(r[1], .5);
  near(y[0], 0); near(y[1], -.5); near(y[2], 0); near(y[3], -.5);
  float dy[]{1, 2, 3, 4};
  for (int mask = 1; mask < 8; ++mask) {
    float dx[4]{}, dw[2]{}, db[2]{};
    const bool gx = mask & 1, gw = mask & 2, gb = mask & 4;
    auto take = [](bool enabled, Tensor t) { return enabled ? std::optional<Tensor>(t) : std::nullopt; };
    functional::layer_norm_backward_args(ctx, {matrix(dy), matrix(x), stats(m), stats(r), vector(w),
        take(gx, matrix(dx)), take(gw, vector(dw)), take(gb, vector(db))},
        {gx, gw, gb}, aten_policy<contracts::LayerNormBackward>());
    near(dx[0], 0); near(dx[1], 0); near(dx[2], gx ? .375 : 0); near(dx[3], gx ? -.375 : 0);
    near(dw[0], gw ? -2 : 0); near(dw[1], gw ? 3 : 0);
    near(db[0], gb ? 4 : 0); near(db[1], gb ? 6 : 0);
  }
  functional::layer_norm_training_args(ctx, {matrix(x), {}, {}, matrix(y), stats(m), stats(r)},
                                       {3.}, policy);
  near(y[0], -.5); near(y[1], .5);
  float dx[4]{}, dw[2]{}, db[2]{};
  functional::layer_norm_backward_args(ctx, {matrix(dy), matrix(x), stats(m), stats(r), {},
      matrix(dx), vector(dw), vector(db)}, {}, aten_policy<contracts::LayerNormBackward>());
  near(dx[0], -.1875); near(dx[1], .1875); near(dw[0], -2); near(db[1], 6);
}

void gelu() {
  float x[]{-1, 0, 1, 2}, dy[]{1, 2, 3, 4}, dx[4]{};
  for (bool approx : {false, true}) {
    functional::gelu_backward_args(ctx, {matrix(dy), matrix(x), matrix(dx)}, {approx},
                                   aten_policy<contracts::GeluBackward>());
    for (int i = 0; i < 4; ++i) {
      const double a = x[i], c = std::sqrt(2 / std::acos(-1.));
      const double t = std::tanh(c * (a + .044715 * a * a * a));
      const double grad = approx ? (1 + t + a * (1 - t*t) * c * (1 + 3*.044715*a*a)) / 2
                                : (1 + std::erf(a/std::sqrt(2.)) + a*c*std::exp(-a*a/2)) / 2;
      near(dx[i], dy[i]*grad);
    }
  }
}
} // namespace

int main() {
  try {
    softmax();
    layer_norm();
    gelu();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
