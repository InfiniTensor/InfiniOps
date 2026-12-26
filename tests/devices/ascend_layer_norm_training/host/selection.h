// Included by the host consumer after the shared tensor fixture.
#pragma once
#include <infini/ops/source_provider.h>

namespace infini::ops::sdk {
inline Registry host_registry;
const Registry &global_registry() { return host_registry; }
} // namespace infini::ops::sdk

namespace {
// Analytic control for alternating +/-1, unit weights and dY, zero bias.
// The simulated event clock is independent of CPU execution time.
template<class Op>
struct Control final : sdk::Implementation<Op> {
  inline static int calls = 0;
  inline static bool slow = false;
  void execute(const Context &, const typename Op::Args &a,
               const typename Op::Attrs &) override {
    ++calls;
    mock_acl::elapsed += slow ? 8.f : 0.03125f;
    const auto r = a.mean.numel(), n = a.input.size(-1);
    const auto scale = 1.f / std::sqrt(1.f + 1.e-5f);
    auto bf16 = [](const Tensor &t) {
      return static_cast<BFloat *>(const_cast<void *>(t.data()));
    };
    if constexpr (std::is_same_v<Op, F>) {
      std::fill_n(static_cast<float *>(const_cast<void *>(a.mean.data())), r, 0.f);
      std::fill_n(static_cast<float *>(const_cast<void *>(a.rstd.data())), r, scale);
      for (size_t i = 0; i < r*n; ++i)
        bf16(a.out)[i] = pack<BFloat>(i%2 ? scale : -scale);
    } else {
      std::fill_n(bf16(*a.grad_input), r*n, pack<BFloat>(0));
      for (size_t j = 0; j < n; ++j)
        bf16(*a.grad_weight)[j] = pack<BFloat>((j%2 ? scale : -scale)*r);
      std::fill_n(bf16(*a.grad_bias), n, pack<BFloat>(r));
    }
  }
};

template<class Op>
void add_control(sdk::Registry &r, const char *name) {
  auto p = sdk::source::make_provider<Control<Op>>(name);
  p.device = Device::Type::kAscend;
  r.add_primary(std::move(p));
}

void online(Context c, bool enabled, bool reverse) {
  auto &r = sdk::host_registry;
  add_control<F>(r, "control.forward");
  add_control<B>(r, "control.backward");
  sdk::register_assembled_providers(r);
  r.freeze();

  Control<F>::slow = !reverse;
  Control<B>::slow = reverse;
  Case<BFloat> a(c.device,16,64,3,7,5,true);
  for (size_t i = 0; i < a.r*a.n; ++i) {
    a.x.initial[i] = pack<BFloat>(i%2 ? 1.f : -1.f);
    a.dy.initial[i] = pack<BFloat>(1);
  }
  std::fill_n(a.w.initial.begin(),a.n,pack<BFloat>(1));
  std::fill_n(a.b.initial.begin(),a.n,pack<BFloat>(0));
  a.x.upload(); a.dy.upload(); a.w.upload(); a.b.upload();
  const auto f = a.fwd();
  const auto b = a.bwd();
  const F::Attrs fa{1.e-5};
  const auto ba = a.flags();
  auto pf = r.prepare_for<F>(c,f,fa,sdk::Use::Retained);
  auto pb = r.prepare_for<B>(c,b,ba,sdk::Use::Cached);
  require(pf.provider_id()=="control.forward" && pb.provider_id()=="control.backward",
          "candidate replaced fixed default");
  const auto bytes = r.prepare<B>(c,b,ba,backward).workspace_size_in_bytes();
  Memory work(bytes+1);
  c.workspace = static_cast<char *>(work.base)+1;
  c.workspace_size_in_bytes = bytes;
  require(r.can_replace<F>(c,f,fa,forward,true) && r.can_replace<B>(c,b,ba,backward,true),
          "missing challenger");
  auto short_ctx = c;
  --short_ctx.workspace_size_in_bytes;
  require(!r.can_replace<B>(short_ctx,b,ba,backward,true), "short scratch eligible");
  auto overlap = c;
  overlap.workspace = a.m.mem.base;
  require(!r.can_replace<B>(overlap,b,ba,backward,true), "overlapping scratch eligible");
  auto reject_both = [&] {
    require(!r.can_replace<F>(c,f,fa,forward,true) && !r.can_replace<B>(c,b,ba,backward,true),
            "invalid stream or runtime eligible");
  };
  mock_acl::foreign_stream = c.stream;
  reject_both();
  mock_acl::foreign_stream = nullptr;
  mock_acl::patch = 1;
  reject_both();
  mock_acl::patch = 0;
  mock_acl::capturing = true;
  reject_both();
  mock_acl::capturing = false;
  auto prepared = r.prepare<F>(c,f,fa,forward);
  auto grad = r.prepare<B>(c,b,ba,backward);
  int other_context;
  mock_acl::current = &other_context;
  reject([&]{ prepared.run(c,f); });
  reject([&]{ grad.run(c,b); });
  mock_acl::current = &mock_acl::device_context;
  require(mock_acl::launches == 0, "probe submitted work");

  for (int i = 0; i < 24; ++i) {
    a.y.upload(); a.m.upload(); a.s.upload();
    a.dx.upload(); a.dw.upload(); a.db.upload();
    const int xf = Control<F>::calls, xb = Control<B>::calls;
    const int launches = mock_acl::launches;
    functional::layer_norm_training_args(c,f,fa);
    const bool use_f = xf == Control<F>::calls;
    require(mock_acl::launches - launches == int(use_f), "forward submission count");
    functional::layer_norm_backward_args(c,b,ba);
    const bool use_b = xb == Control<B>::calls;
    require(mock_acl::launches - launches == int(use_f) + 2 * int(use_b),
            "backward submission count");
    a.verify(fa.eps);
    if (i >= 13)
      require(use_f == (enabled && !reverse) && use_b == (enabled && reverse),
              "independent winner mismatch");
  }
  require(Control<F>::calls == (enabled ? (reverse ? 19 : 8) : 24) &&
          Control<B>::calls == (enabled ? (reverse ? 8 : 19) : 24),
          "wrong warmup or sample count");
  require(r.prepare_for<F>(c,f,fa,sdk::Use::Retained).provider_id()==pf.provider_id() &&
          r.prepare_for<B>(c,b,ba,sdk::Use::Cached).provider_id()==pb.provider_id(),
          "online choice escaped to prepared plans");
  const int launches = mock_acl::launches;
  functional::layer_norm_training_args(c,f,fa,Policy{"control.forward"});
  functional::layer_norm_backward_args(c,b,ba,Policy{"control.backward"});
  require(mock_acl::launches == launches, "explicit policy ignored");
  std::cout << "PASS synthetic event selection online=" << enabled
            << " forward_rows=" << (enabled && !reverse)
            << " backward_rows=" << (enabled && reverse) << std::endl;
}
} // namespace
