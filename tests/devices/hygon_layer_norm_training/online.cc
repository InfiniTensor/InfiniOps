// Run against an installed next Hygon SDK, with INFINIOPS_ONLINE=0 and 1.
#include "../cuda_eager_fixture.h"
#include <infini/ops/contracts/layer_norm_backward.h>
#include <infini/ops/contracts/layer_norm_training.h>
#include <infini/rt.h>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string_view>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using F = contracts::LayerNormTraining;
using B = contracts::LayerNormBackward;
using Words = std::vector<float>;
constexpr unsigned rows = 1025, width = 1024, count = rows * width;
constexpr auto bf = DataType::kBFloat16;
const Policy paired{std::string("hygon.dtk.layer_norm_training.paired:") + F::hash};
const std::string original = std::string("hygon.dtk.layer_norm_training:") + F::hash;
const F::Attrs attrs{1.e-6};

Words values(unsigned n, unsigned seed) {
  std::mt19937 rng(seed);
  Words words(n / 2);
  for (unsigned i = 0; i < n; ++i) {
    float value = (int(rng() % 255) - 127) / 32.f;
    std::memcpy(reinterpret_cast<char *>(words.data()) + 2 * i,
                reinterpret_cast<char *>(&value) + 2, 2);
  }
  return words;
}

void same(const Buffer &a, const Buffer &b) {
  require(a.bytes() == b.bytes() &&
          !std::memcmp(a.read().data(), b.read().data(), a.bytes()), "different result bits");
}

struct Results {
  Buffer y{Words(count / 2)}, mean{Words(rows)}, inv{Words(rows)};
  Buffer dx{Words(count / 2)}, dw{Words(width / 2)}, db{Words(width / 2)};
};

void check(Context ctx, cudaStream_t other, bool disabled) {
  const auto &reg = sdk::global_registry();
  const auto dev = ctx.device;
  const auto first = ctx.stream;
  auto sync = [&] { checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream))); };
  Buffer x(values(count + 2, 1)), w(values(width, 2)), b(values(width, 3)), dy(values(count, 4));
  Results ref, trial;
  checked(cudaStreamSynchronize(nullptr));
  auto args = [&](Results &t, unsigned offset = 0) {
    return F::Args{Tensor(static_cast<char *>(x.data.get()) + offset, {1, rows, width}, bf, dev),
                   Tensor(w.data.get(), {width}, bf, dev), Tensor(b.data.get(), {width}, bf, dev),
                   Tensor(t.y.data.get(), {1, rows, width}, bf, dev),
                   Tensor(t.mean.data.get(), {1, rows, 1}, DataType::kFloat32, dev),
                   Tensor(t.inv.data.get(), {1, rows, 1}, DataType::kFloat32, dev)};
  };
  const auto a = args(trial);
  auto retained = reg.prepare_for<F>(ctx, a, attrs, sdk::Use::Retained);
  auto cached = reg.prepare_for<F>(ctx, a, attrs, sdk::Use::Cached);
  require(retained.provider_id() == original && cached.provider_id() == original, "plan policy");
  require(reg.can_replace<F>(ctx, a, attrs, paired), "eligible paired binding");
  retained.run(ctx, args(ref));
  sync();
  const F::Args partial{a.input, a.weight, std::nullopt, a.out, a.mean, a.rstd};
  const F::Args alias{a.input, a.weight, a.bias, a.out, a.mean, a.mean};
  require(!reg.can_replace<F>(ctx, partial, attrs, paired), "partial affine");
  require(!reg.can_replace<F>(ctx, alias, attrs, paired), "statistics alias");
  for (int i = 0; i < 16; ++i) {
    require(!reg.invoke_online<F>(ctx, a, attrs, paired), "pinned policy sampled");
    require(!reg.invoke_online<F>(ctx, args(trial, 2), attrs, {}), "unaligned sample");
    require(!reg.invoke_online<F>(ctx, partial, attrs, {}), "partial affine sample");
  }

  // The first four requests always use the default. Completed sampling
  // can retain either provider. Never require a particular timing winner.
  unsigned dispatched = 0;
  for (int i = 0; i < 24; ++i) {
    ctx.stream = i % 2 ? first : other;
    const bool handled = reg.invoke_online<F>(ctx, a, attrs, {});
    if (!handled)
      reg.prepare_for<F>(ctx, a, attrs, sdk::Use::Immediate).call(ctx, a);
    sync();
    require(!handled || (!disabled && i >= 4), "unexpected online dispatch");
    dispatched += handled;
    same(ref.y, trial.y);
    same(ref.mean, trial.mean);
    same(ref.inv, trial.inv);
  }
  require(disabled || dispatched > 0, "online candidate was never sampled");

  auto backward = [&](Results &t) {
    const auto f = args(t);
    const B::Args grad{Tensor(dy.data.get(), {1, rows, width}, bf, dev), f.input, f.mean, f.rstd, f.weight,
                       Tensor(t.dx.data.get(), {1, rows, width}, bf, dev),
                       Tensor(t.dw.data.get(), {width}, bf, dev),
                       Tensor(t.db.data.get(), {width}, bf, dev)};
    auto plan = reg.prepare_for<B>(ctx, grad, {true, true, true}, sdk::Use::Cached);
    require(plan.provider_id() == std::string("hygon.dtk.layer_norm_backward:") + B::hash, "backward policy");
    plan.run(ctx, grad);
    sync();
  };
  backward(ref);
  functional::layer_norm_training_args(ctx, a, attrs, paired);
  sync();
  backward(trial);
  same(ref.dx, trial.dx);
  same(ref.dw, trial.dw);
  same(ref.db, trial.db);
  cached.run(ctx, a);
  sync();
  same(ref.y, trial.y);
  same(ref.mean, trial.mean);
  same(ref.inv, trial.inv);
  std::cout << "PASS disabled=" << disabled << " online_dispatches=" << dispatched
            << " saved statistics and backward bits, stream rebind, policies and misses\n";
}
} // namespace

int main() {
  int devices;
  checked(cudaGetDeviceCount(&devices));
  require(devices == 1, "expose one Hygon device");
  checked(cudaSetDevice(0));
  infini::rt::set_runtime_device_type(Device::Type::kHygon);
  Stream first, second;
  Context ctx(Device(Device::Type::kHygon, 0));
  ctx.stream = first.handle;
  const auto *flag = std::getenv("INFINIOPS_ONLINE");
  check(ctx, second.handle, flag && std::string_view(flag) == "0");
}
