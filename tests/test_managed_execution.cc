#include <infini/ops/contracts/add.h>
#include <infini/ops/contracts/cat.h>
#include <infini/ops/managed.h>
#include <infini/ops/rt.h>
#include <stdexcept>

namespace rt = infini::rt;
namespace ops = infini::ops;
namespace fn = ops::managed;

static void check(bool ok) {
  if (!ok)
    throw std::runtime_error("managed CPU execution invariant failed");
}
template <class F> void reject(F f) {
  try {
    f();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error("accepted invalid input");
}

static void scratch() {
  ops::Context ctx(rt::Device{});
  reject([&] { ctx.lease(1); });
  alignas(32) char data[64];
  ctx.acquire_workspace = [&](size_t n) {
    return ops::WorkspaceLease{std::shared_ptr<void>(data + 1, [](void *) {}),
                               n};
  };
  reject([&] { ctx.lease(32, 32); });
  reject([&] { ctx.lease(32, 3); });
  ctx.acquire_workspace = [&](size_t n) {
    return ops::WorkspaceLease{std::shared_ptr<void>(data, [](void *) {}),
                               n - 1};
  };
  reject([&] { ctx.lease(32); });
}

static void regions(const ops::ManagedContext &ctx) {
  namespace detail = ops::managed_detail;
  auto x = ctx.empty({{4}, rt::DataType::kFloat32, {}});
  auto empty = rt::Tensor::bind(x.storage().region(0, 0), 0,
                                {{0}, rt::DataType::kFloat32, {}});
  auto out = ctx.empty({{4}, rt::DataType::kFloat32, {}});
  check(empty.storage().id() == x.storage().id());
  detail::Binding binding(ctx.execution());
  for (bool reverse : {false, true}) {
    detail::UseBuilder builder;
    detail::Arguments<true> args{binding, &builder};
    std::vector<rt::Tensor> inputs{empty.read_only(), x.read_only()};
    if (reverse)
      std::swap(inputs[0], inputs[1]);
    ops::contracts::Cat::Args cat{args.read(inputs, false),
                                 args.write(out, false)};
    check(bool(ops::contracts::Cat::validate(ctx.borrow(), cat, {0}, true)));
    auto uses = std::move(builder).finish();
    check(uses.size() == 2 && uses[0].storage.capacity() == x.nbytes());
    check(uses[0].mode == rt::Access::ReadOnly);
    check(uses[1].storage.id() == out.storage().id());
    detail::order(uses, nullptr);
  }

  // Graphs fold previously validated per-plan uses in submission order.
  const rt::Tensor aliases[]{empty.read_only(), empty, x.read_only(), x};
  for (const auto &a : aliases) {
    for (const auto &b : aliases) {
      detail::UseBuilder builder;
      builder.remember(a.storage(), a.access());
      builder.remember(b.storage(), b.access());
      auto uses = std::move(builder).finish();
      check(uses.size() == 1);
      const auto &u = uses.front();
      check(u.storage.capacity() == (a.numel() || b.numel() ? x.nbytes() : 0));
      if (u.storage.capacity()) {
        const auto writes = [](const auto &t) {
          return t.numel() && t.access() == rt::Access::ReadWrite;
        };
        check((u.mode == rt::Access::ReadWrite) == (writes(a) || writes(b)));
      }
      detail::order(uses, nullptr);
    }
  }
  auto bad = empty.read_only();
  detail::UseBuilder builder;
  detail::Arguments<true> args{binding, &builder};
  args.write(x, false);
  reject([&] { args.write(bad, false); });
}

static void tensor_list(const ops::ManagedContext &ctx) {
  namespace detail = ops::managed_detail;
  detail::Binding binding(ctx.execution());
  detail::UseBuilder builder;
  detail::Arguments<true> args{binding, &builder};
  std::vector<rt::Tensor> tensors;
  for (int i = 0; i < 512; ++i)
    tensors.push_back(ctx.empty({{1}, rt::DataType::kFloat32, {}}));
  auto empty = rt::Tensor::bind(tensors.front().storage().region(0, 0), 0,
                                {{0}, rt::DataType::kFloat32, {}});
  args.write(empty, false);
  for (const auto &t : tensors)
    args.read(t.read_only(), false);
  for (std::size_t i = tensors.size(); i > 0; --i)
    if (i % 2 == 0)
      args.write(tensors[i - 1], false);
  check(args.read(tensors, false).size() == tensors.size());
  auto uses = std::move(builder).finish();
  check(uses.size() == tensors.size());
  for (std::size_t i = 0; i < uses.size(); ++i) {
    check(uses[i].storage.id() == tensors[i].storage().id());
    check(uses[i].storage.capacity() == tensors[i].nbytes());
    check(uses[i].mode == (i % 2 ? rt::Access::ReadWrite : rt::Access::ReadOnly));
  }
  std::weak_ptr<void> owner = tensors.back().storage().retain();
  tensors.clear();
  check(!owner.expired());
  detail::order(uses, nullptr);
  uses.clear();
  check(owner.expired());
}

int main() {
  check(rt::header_abi == rt::library_abi());
  scratch();
  for (auto p : {rt::MemoryPoolPolicy::Arena, rt::MemoryPoolPolicy::Direct,
                 rt::MemoryPoolPolicy::OnDemand}) {
    rt::MemoryManager m(rt::Device{}, {p, 1u << 20});
    auto client = m.bind("ops", nullptr);
    auto other = m.bind("producer", nullptr);
    {
      auto ctx = ops::make_context(rt::ExecutionContext::on(client));
      regions(ctx);
      tensor_list(ctx);
      {
        ops::PlanScratch slot;
        check(!slot.bind(ops::make_context(client), 32));
        check(slot.bind(ctx.borrow(), 4096));
        auto *first = slot.data();
        check(first && slot.bind(ctx.borrow(), 8) && first == slot.data());
        check(client.stats().live_bytes == 4096);
        auto second = ops::bind(other);
        check(slot.bind(second.borrow(), 8));
        check(!client.stats().live_bytes && other.stats().live_bytes == 8);
      }
      auto out = ctx.empty({{3, 2}, rt::DataType::kFloat32, {}});
      auto plan = [&] {
        auto x = other.empty({{3, 3}, rt::DataType::kFloat32, {}});
        auto bias = ctx.empty({{1}, rt::DataType::kFloat32, {}});
        for (int i = 0; i < 9; ++i)
          static_cast<float *>(x.mutable_data())[i] = i;
        *static_cast<float *>(bias.mutable_data()) = 2;
        auto v = x.narrow(0, 1, 2).transpose(0, 1).read_only();
        check(v.data() == static_cast<float *>(x.mutable_data()) + 3);
        auto bad = out.read_only();
        reject([&] { fn::add(ctx, v, bias, bad); });
        reject([&] { (void)fn::prepare_add(ctx, v, bias, bad); });
        fn::add(ctx, v, bias, out);
        check(*static_cast<const float *>(out.data()) == 5);
        auto stale = ops::make_context(client);
        stale.stream = reinterpret_cast<void *>(1);
        reject([&] { stale.lease(8); });
        reject([&] { ops::read(stale, x); });
        return fn::prepare_add(ctx, v, bias, out);
      }();
      check(other.stats().live_bytes > 0);
      plan.run();
      for (int i = 0; i < 6; i++)
        check(static_cast<const float *>(out.data())[i] ==
              5 + i / 2 + 3 * (i % 2));
      plan.submit();
      auto done = plan.submit_async();
      ctx.wait(done);
      done.wait();
      ctx.drain();
      check(!ctx.queue().stats().pending_batches);
      check(!plan.capture_safe());
    }
    check(!m.stats().active_allocations && !client.stats().live_bytes &&
          !other.stats().live_bytes);
  }
}
