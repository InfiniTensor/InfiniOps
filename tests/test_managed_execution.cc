#include <infini/ops/contracts/add.h>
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
