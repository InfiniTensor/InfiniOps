#include "../metax_device_fixture.h"

#include <infini/ops/contracts/layer_norm_training.h>
#include <infini/ops/local_providers.h>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Op = contracts::LayerNormTraining;
using Bits = std::uint16_t;

unsigned launches, block_threads, grid_rows;
mcStream_t submitted;

template <class T> struct Guarded {
  std::vector<T> host;
  std::unique_ptr<void, decltype(&mcFree)> storage{nullptr, mcFree};

  explicit Guarded(std::size_t n) : host(n + 4, T(12345)) {
    void *p = nullptr;
    check(mcMalloc(&p, bytes()));
    storage.reset(p);
  }
  std::size_t bytes() const { return host.size() * sizeof(T); }
  T *data() const { return static_cast<T *>(storage.get()); }
  void upload() const { check(mcMemcpy(data(), host.data(), bytes(), mcMemcpyHostToDevice)); }
  void verify() const {
    auto actual = host;
    check(mcMemcpy(actual.data(), data(), bytes(), mcMemcpyDeviceToHost));
    require(actual == host, "LayerNorm value or guard changed");
  }
};

void exercise(const sdk::Registry &registry, Context ctx, mcStream_t other,
              std::size_t rows, std::size_t width, bool packed = false) {
  Guarded<Bits> x(rows * width), y(rows * width), weight(width), bias(width);
  Guarded<float> mean(rows), inv(rows);
  const auto args = [&](std::size_t shift) {
    const auto bf = DataType::kBFloat16, fp = DataType::kFloat32;
    const auto d = ctx.device;
    return Op::Args{Tensor(x.data() + shift, {1, rows, width}, bf, d),
                    Tensor(weight.data() + shift, {width}, bf, d),
                    Tensor(bias.data() + shift, {width}, bf, d),
                    Tensor(y.data() + shift, {1, rows, width}, bf, d),
                    Tensor(mean.data() + shift, {1, rows, 1}, fp, d),
                    Tensor(inv.data() + shift, {1, rows, 1}, fp, d)};
  };
  const auto id = std::string("metax.maca.layer_norm_training.packed:") + Op::hash;
  auto plan = registry.prepare<Op>(ctx, args(0), {0.0}, packed ? Policy{id} : Policy{});
  require((plan.provider_id() == id) == packed, "unexpected packed selection");
  require(!plan.workspace_size_in_bytes(), "unexpected workspace");
  const auto original = ctx.stream;
  for (unsigned offset : {0u, 1u, 0u}) {
    ctx.stream = offset ? other : original;
    auto a = args(offset);
    for (std::size_t c = 0; c < width; ++c) {
      weight.host[c + offset] = offset ? 0x4000 : 0x3f80; // 2 or 1
      bias.host[c + offset] = offset ? 0x3f80 : 0x0000;   // 1 or 0
    }
    for (std::size_t r = 0; r < rows; ++r) {
      // Vary the first nonzero centered moment across all seven
      // levels of the 128-partition tree. Each partition is constant.
      for (std::size_t c = 0; c < width; ++c) {
        const bool high = ((c >> (r % 7)) ^ offset) & 1;
        x.host[offset + r * width + c] = high ? 0x4301 : 0x4300; // 129 or 128
      }
    }
    std::fill(y.host.begin(), y.host.end(), Bits(12345));
    std::fill(mean.host.begin(), mean.host.end(), 12345.f);
    std::fill(inv.host.begin(), inv.host.end(), 12345.f);
    x.upload();
    weight.upload();
    bias.upload();
    y.upload();
    mean.upload();
    inv.upload();
    check(mcDeviceSynchronize());
    launches = 0;
    auto reject = [&](const Op::Args &bad) {
      try {
        plan.call(ctx, bad);
      } catch (const std::invalid_argument &) {
        require(!launches, "invalid binding submitted");
        return;
      }
      throw std::runtime_error("accepted invalid LayerNorm binding");
    };
    reject({a.input, a.weight, a.bias, a.input, a.mean, a.rstd});
    reject({a.input, a.weight, a.bias, a.out, a.mean, a.mean});
    reject({a.input, {}, a.bias, a.out, a.mean, a.rstd});
    plan.call(ctx, a);
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    require(launches == 1 && submitted == ctx.stream, "wrong LayerNorm stream or launch count");
    if (packed) {
      const bool aligned = !offset;
      require(block_threads == (aligned ? 64u : 128u) && grid_rows == (aligned ? rows / 2 : rows),
              "packed LayerNorm failed to dispatch or rebind to normalize");
    }
    for (std::size_t r = 0; r < rows; ++r) {
      mean.host[r + offset] = 128.5f;
      inv.host[r + offset] = 2.0f;
      for (std::size_t c = 0; c < width; ++c) {
        const auto i = offset + r * width + c;
        y.host[i] = x.host[i] == 0x4300 ? 0xbf80 : (offset ? 0x4040 : 0x3f80);
      }
    }
    x.verify();
    weight.verify();
    bias.verify();
    y.verify();
    mean.verify();
    inv.verify();
    std::cout << rows << 'x' << width << " offset=" << offset << " passed\n";
  }
}

// NaN sign and payload in the saved FP32 reciprocal standard deviation
// depend on the reduction sequence, even when all BF16 outputs agree.
void check_saved_bits(const sdk::Registry &registry, Context ctx, std::size_t width) {
  constexpr std::size_t rows = 512;
  Guarded<Bits> x(rows * width), y(rows * width), weight(width), bias(width);
  Guarded<std::uint32_t> mean(rows), inv(rows);
  constexpr Bits patterns[] = {0x7f80, 0xff80, 0x7fc1, 0xffc1, 0x7f81, 0xff81, 0x7f7f, 0xff7f};
  std::fill_n(weight.host.begin(), width, Bits(0x3f80));
  std::fill_n(bias.host.begin(), width, Bits(0));
  for (std::size_t r = 0; r < rows; ++r) {
    const auto value = patterns[r % 8];
    for (std::size_t c = 0; c < width; ++c) {
      Bits v = value;
      if (r % 32 >= 24) v = Bits(0x7f81 | ((c + r) & 0x7e));
      else if (r % 32 >= 16) v = patterns[(c * 3 + r) % 8];
      else if (r % 32 >= 8 && c != r / 8) v = 0x3f80;
      x.host[r * width + c] = v;
    }
  }
  const auto d = ctx.device;
  const auto bf = DataType::kBFloat16, fp = DataType::kFloat32;
  Op::Args a{Tensor(x.data(), {rows, width}, bf, d), Tensor(weight.data(), {width}, bf, d),
             Tensor(bias.data(), {width}, bf, d), Tensor(y.data(), {rows, width}, bf, d),
             Tensor(mean.data(), {rows, 1}, fp, d), Tensor(inv.data(), {rows, 1}, fp, d)};
  x.upload();
  weight.upload();
  bias.upload();
  auto run = [&](const Policy &policy) {
    y.upload();
    mean.upload();
    inv.upload();
    check(mcDeviceSynchronize());
    auto plan = registry.prepare<Op>(ctx, a, {}, policy);
    plan.call(ctx, a);
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    x.verify();
    weight.verify();
    bias.verify();
  };
  run({});
  const auto capture = [](auto &buffer) {
    auto bits = buffer.host;
    check(mcMemcpy(bits.data(), buffer.data(), buffer.bytes(), mcMemcpyDeviceToHost));
    for (std::size_t i = bits.size() - 4; i < bits.size(); ++i)
      require(bits[i] == buffer.host[i], "LayerNorm guard changed");
    return bits;
  };
  const auto ref_y = capture(y);
  const auto ref_m = capture(mean);
  const auto ref_s = capture(inv);
  run({std::string("metax.maca.layer_norm_training.packed:") + Op::hash});
  require(capture(y) == ref_y && capture(mean) == ref_m && capture(inv) == ref_s,
          "packed LayerNorm changed nonfinite output bits");
  std::cout << "saved bits " << width << " passed\n";
}
} // namespace

extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **, size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args,
                                           size_t bytes, mcStream_t stream) {
  ++launches;
  block_threads = block.x;
  grid_rows = grid.x;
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
  Stream other;
  exercise(reg, ctx, other.value, 4096, 1152);
  exercise(reg, ctx, other.value, 512, 1024, true);
  exercise(reg, ctx, other.value, 4096, 1152, true);
  for (auto rows : {256, 1024, 4096}) exercise(reg, ctx, other.value, rows, 4096);
  for (auto width : {1024, 1152}) check_saved_bits(reg, ctx, width);
  return 0;
}
