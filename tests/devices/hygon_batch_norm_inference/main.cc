// Standalone test with an installed Hygon DTK vision_inference SDK.
#include "../cuda_eager_fixture.h"
#include <infini/ops/contracts/batch_norm_inference.h>
#include <cmath>
#include <cstring>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using BN = contracts::BatchNormInference;
using Values = std::vector<float>;
constexpr unsigned channels = 64, spatial = 1024, count = 32 * channels * spatial;
constexpr auto fp32 = DataType::kFloat32;

struct Case {
  unsigned start;
  Buffer x, mean, var, scale, bias, y;
  Values expected;

  Case(unsigned offset, int seed)
      : start(4 + offset), x(Values(count + 8, -17)), mean(Values(channels)),
        var(Values(channels)), scale(Values(channels)), bias(Values(channels)),
        y(Values(count + 8, -23)), expected(y.read()) {
    auto data = x.read(), m = mean.read(), v = var.read(), s = scale.read(), b = bias.read();
    for (unsigned c = 0; c < channels; ++c) {
      m[c] = seed + int(c % 7);
      v[c] = (c % 2) ? 4.f : 0.25f;
      s[c] = int(c % 5) - 2;
      b[c] = seed * 0.125f;
    }
    for (unsigned i = 0; i < count; ++i) {
      const auto c = i / spatial % channels;
      data[start + i] = int(i % 31) - 15;
      expected[start + i] = (data[start + i] - m[c]) / std::sqrt(v[c]) * s[c] + b[c];
    }
    // A fused multiply-add produces 0x1.a1887ap+6 instead of the scalar
    // provider's separately rounded product followed by the bias.
    m[0] = 0.f;
    v[0] = 1.f;
    s[0] = -0x1.222412p+3f;
    b[0] = -0x1.6a3b52p+2f;
    for (unsigned i = 0; i < count; ++i) {
      if (i / spatial % channels != 0) continue;
      data[start + i] = -0x1.8460ap+3f;
      expected[start + i] = 0x1.a18878p+6f;
    }
    x.reset(data);
    mean.reset(m);
    var.reset(v);
    scale.reset(s);
    bias.reset(b);
  }

  BN::Args args(const Context &ctx) {
    auto image = [&](Buffer &t) {
      return Tensor(static_cast<float *>(t.data.get()) + start, {32, channels, 32, 32}, fp32, ctx.device);
    };
    auto vector = [&](Buffer &t) { return Tensor(t.data.get(), {channels}, fp32, ctx.device); };
    return {image(x), vector(mean), vector(var), image(y), vector(scale), vector(bias)};
  }
};

void test(Context ctx) {
  Stream first, second;
  ctx.stream = first.handle;
  Case initial(0, 1), shifted(1, 3), rebound(0, -5);
  auto plan = functional::prepare_batch_norm_inference_args(ctx, initial.args(ctx), {0.0});
  require(plan.provider_id() == std::string("hygon.dtk.batch_norm_inference:") + BN::hash,
          "unexpected provider");
  for (auto *sample : {&initial, &shifted, &rebound}) {
    ctx.stream = sample == &shifted ? second.handle : first.handle;
    auto args = sample->args(ctx);
    plan.run(ctx, args);
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    const auto result = sample->y.read();
    require(!std::memcmp(result.data(), sample->expected.data(), sample->y.bytes()), "output or guard");
    for (unsigned i = 0; i < 5; ++i) {
      auto overlap = [&](const Tensor &read, unsigned slot) {
        return i == slot ? Tensor(const_cast<void *>(args.out.data()), read.shape(), fp32, ctx.device)
                         : read;
      };
      BN::Args invalid{overlap(args.input, 0), overlap(args.mean, 1), overlap(args.variance, 2),
                       args.out, overlap(*args.scale, 3), overlap(*args.bias, 4)};
      bool rejected = false;
      try {
        plan.run(ctx, invalid);
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      require(rejected, "overlap was accepted");
    }
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    require(!std::memcmp(sample->y.read().data(), result.data(), sample->y.bytes()), "alias wrote output");
  }
}
} // namespace

int main() {
  checked(cudaSetDevice(0));
  test(Context(Device(Device::Type::kHygon, 0)));
  std::cout << "HYGON_BATCH_NORM_INFERENCE_REBIND_ALIAS_PASS\n";
}
