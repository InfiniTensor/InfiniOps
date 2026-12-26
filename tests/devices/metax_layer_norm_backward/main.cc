#include "../metax_device_fixture.h"

#include <infini/ops/contracts/layer_norm_backward.h>
#include <infini/ops/contracts/layer_norm_training.h>
#include <infini/ops/local_providers.h>
#include <algorithm>
#include <cstdint>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Op = contracts::LayerNormBackward;
using Bits = std::uint16_t;

unsigned launches;
mcStream_t submitted;

Bits bf16(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return static_cast<Bits>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

struct Vector {
  std::vector<Bits> host;
  std::unique_ptr<void, decltype(&mcFree)> storage{nullptr, mcFree};

  explicit Vector(std::size_t count) : host(count + 2, 0xdead) {
    void *p = nullptr;
    check(mcMalloc(&p, bytes()));
    storage.reset(p);
  }
  std::size_t bytes() const { return host.size() * sizeof(Bits); }
  Bits *data() const { return static_cast<Bits *>(storage.get()) + 1; }
  void upload() const { check(mcMemcpy(storage.get(), host.data(), bytes(), mcMemcpyHostToDevice)); }
  void verify() const {
    auto values = host;
    check(mcMemcpy(values.data(), storage.get(), bytes(), mcMemcpyDeviceToHost));
    require(values == host, "BF16 bits or guard changed");
  }
};

void exercise(const sdk::Registry &reg, Context ctx, std::size_t rows, std::size_t width) {
  const auto n = rows * width;
  Vector dy(n), x(n), dx(n), dw(width), db(width);
  std::vector<float> mean(rows), inv(rows), gamma(width), beta(width);
  // Dyadic inputs make all finite products exact. The first two columns
  // detect overflow after reassociation and loss of the very last row.
  for (std::size_t r = 0; r < rows; ++r) {
    mean[r] = r % 2;
    inv[r] = r >= 34 && r % 2 ? 0.5f : 1.0f;
    for (std::size_t c = 0; c < width; ++c) {
      float g = static_cast<int>((r + 3 * c) % 11) - 5;
      float v = static_cast<int>((r * 5 + c) % 13) - 6;
      if (c < 2) {
        v = mean[r] + 1.0f / inv[r];
        g = 0;
        if (r == 0 || r == 1) g = (r ? -1 : 1) * (c ? 0x1p26f : 0x1p127f);
        if (!c && (r == 32 || r == 33)) g = r == 32 ? 0x1p127f : -0x1p127f;
        if (c && r + 1 == rows) g = 1;
      }
      const auto pos = 1 + r * width + c;
      x.host[pos] = bf16(v);
      dy.host[pos] = bf16(g);
      gamma[c] += g * ((v - mean[r]) * inv[r]);
      beta[c] += g;
    }
  }
  Buffer m(mean), s(inv);
  x.upload();
  dy.upload();
  const auto matrix = [&](Vector &v) {
    return Tensor(v.data(), {1, rows, width}, DataType::kBFloat16, ctx.device);
  };
  const auto stats = [&](Buffer &b) {
    return Tensor(b.storage.get(), {1, rows, 1}, DataType::kFloat32, ctx.device);
  };
  const auto parameter = [&](Vector &v) {
    return Tensor(v.data(), {width}, DataType::kBFloat16, ctx.device);
  };
  for (unsigned mask : {2u, 4u, 6u, 7u}) {
    const Op::Attrs attrs{bool(mask & 1), bool(mask & 2), bool(mask & 4)};
    Op::Args args{matrix(dy), matrix(x), stats(m), stats(s), {}, {}, {}, {}};
    if (mask & 1) args.grad_input.emplace(matrix(dx));
    if (mask & 2) args.grad_weight.emplace(parameter(dw));
    if (mask & 4) args.grad_bias.emplace(parameter(db));
    auto plan = reg.prepare<Op>(ctx, args, attrs);
    require(!plan.workspace_size_in_bytes(), "unexpected workspace");
    std::fill(dw.host.begin(), dw.host.end(), 0xdead);
    std::fill(db.host.begin(), db.host.end(), 0xdead);
    dw.upload();
    db.upload();
    check(mcDeviceSynchronize());
    launches = 0;
    plan.call(ctx, args);
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    const bool fused = (rows == 4096 && width == 1152) || (rows == 1025 && width == 1024);
    require(launches == (mask == 7 && !fused ? 2u : 1u), "unexpected launch count");
    require(submitted == ctx.stream, "wrong stream");
    for (std::size_t c = 0; c < width; ++c) {
      if (mask & 2) dw.host[c + 1] = bf16(gamma[c]);
      if (mask & 4) db.host[c + 1] = bf16(beta[c]);
    }
    dw.verify();
    db.verify();
    std::cout << rows << "x" << width << " mask=" << mask << " launches=" << launches << '\n';
  }
  x.verify();
  dy.verify();
  require(m.matches(mean) && s.matches(inv), "changed statistics");
}

void check_fp32(const sdk::Registry &reg, const Context &ctx, std::size_t width) {
  using F = contracts::LayerNormTraining;
  constexpr std::size_t rows = 512;
  const std::vector<float> ones(rows * width, 1.f), zeros(rows * width, 0.f);
  Buffer x(ones), dy(ones);
  auto view = [&](Buffer &buf, std::size_t cols) {
    return Tensor(buf.storage.get(), {rows, cols}, DataType::kFloat32, ctx.device);
  };
  for (bool opt_in : {false, true}) {
    Buffer y(ones), dx(ones), mean(std::vector<float>(rows, -1.f)), inv(std::vector<float>(rows, -1.f));
    const F::Args f{view(x, width), {}, {}, view(y, width), view(mean, 1), view(inv, 1)};
    const Op::Args b{view(dy, width), f.input, f.mean, f.rstd, {}, view(dx, width), {}, {}};
    const std::string suffix = opt_in ? ".rows:" : ":";
    const auto fid = "metax.maca.layer_norm_training" + suffix + F::hash;
    const auto bid = "metax.maca.layer_norm_backward" + suffix + Op::hash;
    auto forward = reg.prepare<F>(ctx, f, {1.f}, Policy{opt_in ? fid : ""});
    auto backward = reg.prepare<Op>(ctx, b, {true, false, false}, Policy{opt_in ? bid : ""});
    require(forward.provider_id() == fid && backward.provider_id() == bid, "FP32 policy");
    forward.call(ctx, f);
    backward.call(ctx, b);
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    require(y.matches(zeros) && dx.matches(zeros), "constant row normalization");
    require(mean.matches(std::vector<float>(rows, 1.f)) && inv.matches(std::vector<float>(rows, 1.f)),
            "constant row statistics");
  }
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
  for (auto width : {1024, 1152}) check_fp32(reg, ctx, width);
  exercise(reg, ctx, 4096, 1152);
  exercise(reg, ctx, 1025, 1024);
  exercise(reg, ctx, 1024, 1024);
  exercise(reg, ctx, 4097, 1152);
}
