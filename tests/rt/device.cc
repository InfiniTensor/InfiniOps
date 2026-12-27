// Installed SDK integration. The common reference uses the original view API.
#include <infini/ops/contracts/cat.h>
#include <infini/ops/rt.h>
#ifdef TEST_ASCEND
#include <infini/ops/contracts/cumsum.h>
#include <infini/ops/contracts/sigmoid.h>
#endif
#ifdef TEST_MANAGED
#include <infini/ops/managed.h>
#endif
#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
namespace ops = infini::ops;
namespace rt = infini::rt;
namespace r = rt::runtime;
using Policy = rt::MemoryPoolPolicy;
using Clock = std::chrono::steady_clock;
constexpr std::size_t n = 4096;
const ops::Policy policy{std::string("runtime.contiguous.cat:") +
                         ops::contracts::Cat::hash};

void check(bool b, const char *what) {
  if (!b)
    throw std::runtime_error(what);
}
void ok(r::Error status) {
  if (status != r::kSuccess)
    throw std::runtime_error("device status " +
                             std::to_string(static_cast<long long>(status)));
}
template <class F> void reject(F f) {
  try {
    f();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error("invalid operation was accepted");
}
rt::Layout layout(std::size_t size) {
  return {{size}, rt::DataType::kInt32, {}};
}

void fill(rt::Tensor &x, int value, r::Stream s) {
  ok(r::MemsetAsync(x.mutable_data(s), value, x.nbytes(), s));
}
void verify(const rt::Tensor &x, int value, r::Stream s) {
  auto *p = x.data(s);
  ok(r::StreamSynchronize(s));
  std::vector<unsigned char> host(x.nbytes());
  ok(r::Memcpy(host.data(), p, x.nbytes(), r::kMemcpyDeviceToHost));
  check(
      std::all_of(host.begin(), host.end(), [&](auto v) { return v == value; }),
      "stale device payload");
}

struct Streams {
  r::Stream a{}, b{}, c{};
  Streams() {
    ok(r::StreamCreate(&a));
    ok(r::StreamCreate(&b));
    ok(r::StreamCreate(&c));
  }
  void retire(rt::MemoryManager &m) {
    for (auto s : {a, b, c}) {
      ok(r::StreamSynchronize(s));
      m.retire_stream(s);
    }
    check(m.stats().active_allocations == 0, "live allocations after teardown");
  }
  ~Streams() {
    for (auto s : {a, b, c})
      (void)r::StreamDestroy(s);
  }
};

#ifdef TEST_MANAGED
void scratch(rt::MemoryManager &m, Streams &s) {
  auto client = m.bind("scratch", s.a, rt::AllocationLifetime::Temporary, 4096);
  auto a = ops::bind(client);
  auto changed = a.borrow();
  changed.stream = s.b;
  reject([&] { (void)changed.lease(8); });
  auto raw = ops::make_context(client);
  raw.stream = s.c;
  reject([&] { (void)raw.lease(8); });
  {
    auto tmp = a.borrow().lease(4096, 32);
    check(client.stats().live_bytes == 4096, "scratch accounting");
    reject([&] { (void)a.borrow().lease(1); });
    ok(r::MemsetAsync(tmp.data.get(), 0x3f, 4096, s.a));
  }
  auto stats = client.stats();
  check(!stats.live_bytes && stats.peak_bytes == 4096 && stats.failures,
        "scratch limit");
}

void handoff(rt::MemoryManager &m, Streams &s) {
  auto a = ops::bind(m.bind(s.a)), b = ops::bind(m.bind(s.b)),
       c = ops::bind(m.bind(s.c));
  auto x = a.empty(layout(n));
  auto y = b.empty(layout(2 * n)), z = c.empty(layout(2 * n));
  auto read = x.read_only();
  auto left = ops::managed::prepare_cat(b, {read, read}, y, {0}, policy);
  auto right = ops::managed::prepare_cat(c, {read, read}, z, {0}, policy);
  reject([&] {
    auto bad = y.read_only();
    ops::managed::cat(b, {x, x}, bad, {0}, policy);
  });
  reject([&] { (void)ops::capture(std::move(left)); });
  for (int i = 1; i <= 32; ++i) {
    fill(x, i, s.a);
    left.run();
    right.run();
    // A single writer must join BOTH readers before overwriting the source.
    fill(x, 0, s.a);
    verify(y, i, s.a);
    verify(z, i, s.a);
  }
  fill(x, 55, s.a);
  {
    auto ephemeral = ops::managed::prepare_cat(b, {x, x}, y, {0}, policy);
    ephemeral.submit();
    auto done = ephemeral.submit_async();
    c.wait(done);
  }
  verify(y, 55, s.c);
  int attempts = 0;
  rt::Resources keep;
  keep.hold(x, rt::Access::ReadOnly);
  keep.hold(y, rt::Access::ReadWrite);
  reject([&] {
    (void)b.queue().submit_async(std::move(keep), [&] {
      ++attempts;
      left.run();
      throw std::runtime_error("injected after submission");
    });
  });
  check(attempts == 1, "submission was retried");
  b.drain();
  c.wait(left.submit_async());
  verify(y, 55, s.c);
  b.drain();
  check(!b.queue().stats().pending_batches, "pending submission");
  reject([&] { (void)ops::capture(std::move(left), std::move(right)); });
  reject([&] { (void)ops::capture(std::move(left), std::move(left)); });
  // Rejected preparation must leave plans usable.
  left.run();
  verify(y, 55, s.a);
}

void shared_regions(rt::MemoryManager &m, Streams &s) {
  auto producer = ops::bind(m.bind(s.a)), consumer = ops::bind(m.bind(s.b));
  auto x = producer.empty(layout(n));
  auto empty = rt::Tensor::bind(x.storage().region(0, 0), 0, layout(0));
  auto y = consumer.empty(layout(n));
  for (bool reverse : {false, true}) {
    auto inputs = reverse ? std::vector<rt::Tensor>{x.read_only(), empty}
                          : std::vector<rt::Tensor>{empty, x.read_only()};
    auto plan = ops::managed::prepare_cat(consumer, inputs, y, {0}, policy);
    fill(x, 13, s.a);
    plan.run();
    fill(x, 0, s.a);
    verify(y, 13, s.c);
    auto graph = ops::capture(std::move(plan));
    fill(x, 29, s.a);
    graph.launch();
    fill(x, 0, s.a);
    verify(y, 29, s.c);
    graph.release_async().wait();
  }
  consumer.drain();
}

void replay(rt::MemoryManager &m, Streams &s) {
  auto a = ops::bind(m.bind(s.a)), b = ops::bind(m.bind(s.b)),
       c = ops::bind(m.bind(s.c));
  auto x = a.empty(layout(n)), out = b.empty(layout(4 * n));
  fill(x, 7, s.a);
  // Fail after recording a real device operation, then capture again.
  int recordings = 0;
  reject([&] {
    rt::Resources keep;
    keep.hold(x, rt::Access::ReadOnly);
    keep.hold(out, rt::Access::ReadWrite);
    auto *src = x.data(s.b);
    auto *dst = out.mutable_data(s.b);
    (void)rt::CapturedGraph::capture(
        b.execution().borrow(), std::move(keep), [&] {
          ok(r::MemcpyAsync(dst, src, x.nbytes(), r::kMemcpyDeviceToDevice,
                            s.b));
          ++recordings;
          throw std::runtime_error("injected during capture");
        });
  });
  check(recordings == 1, "capture did not run exactly once");
  auto graph = [&] {
    auto tmp = b.empty(layout(2 * n));
    auto p = ops::managed::prepare_cat(b, {x, x}, tmp, {0}, policy);
    auto q = ops::managed::prepare_cat(b, {tmp, tmp}, out, {0}, policy);
    p.run();
    q.run();
    verify(out, 7, s.c);
    return ops::capture(std::move(p), std::move(q));
  }(); // intermediate tensor and original plan handles are gone
  for (int i = 1; i <= 32; ++i) {
    fill(x, i, s.a);
    if (i % 2)
      graph.launch();
    else
      c.wait(graph.launch_async());
    fill(x, 0, s.a);
    verify(out, i, s.c);
  }
  fill(x, 86, s.a);
  graph.launch();
  auto released = graph.release_async();
  reject([&] { graph.launch(); });
  released.wait();
  b.drain();
  verify(out, 86, s.c);
  check(!b.queue().stats().pending_batches, "graph retirement");
}

void exercise(rt::Device d, Policy p) {
  Streams s;
  rt::MemoryManager m(d, {p, 16u << 20});
  scratch(m, s);
  handoff(m, s);
  shared_regions(m, s);
  replay(m, s);
  s.retire(m);
  std::printf("scratch=ok regions=ok recovery=ok peak=%zu ", m.stats().peak_bytes);
  std::printf("PASS policy=%d streams=3 fanout=32 graph=32 release=ok live=0\n",
              int(p));
}
#endif

template <class F> void measure(const char *key, r::Stream stream, F f) {
  constexpr int iterations = 200;
  std::array<double, 5> samples, submits;
  int index = 0;
  for (int j = 0; j < 16; ++j)
    f();
  ok(r::StreamSynchronize(stream));
  for (auto &v : samples) {
    auto start = Clock::now();
    for (int j = 0; j < iterations; ++j)
      f();
    submits[index++] =
        std::chrono::duration<double, std::nano>(Clock::now() - start).count() /
        iterations;
    ok(r::StreamSynchronize(stream));
    v = std::chrono::duration<double, std::nano>(Clock::now() - start).count() /
        iterations;
  }
  std::sort(samples.begin(), samples.end());
  std::sort(submits.begin(), submits.end());
  std::printf("HOST %s %.3f\n", key, submits[2]);
  std::printf("BENCH %s %.3f\n", key, samples[2]);
}

#ifdef TEST_ASCEND
void native(rt::Device d) {
  Streams s;
  // CANN Cumsum can request more than 16 MiB for a single executor.
  rt::MemoryManager m(d, {Policy::Arena, 128u << 20});
  {
    auto client = m.bind("gates", s.a);
    auto x = m.bind(s.a).empty({{n}, rt::DataType::kFloat32, {}});
    auto y = m.bind(s.a).empty({{n}, rt::DataType::kFloat32, {}});
    fill(x, 0, s.a);
#ifdef TEST_MANAGED
    auto ctx = ops::bind(client);
    auto sigmoid = ops::managed::prepare_sigmoid(ctx, x, y);
    auto sum = ops::managed::prepare_cumsum(ctx, x, y, {0});
    auto gate = [&] { sigmoid.run(); };
    auto scan = [&] { sum.run(); };
#else
    auto ctx = ops::make_context(client);
    auto sigmoid = ops::functional::prepare_sigmoid(ctx, x.view(), y.view());
    auto sum = ops::functional::prepare_cumsum(ctx, x.view(), y.view(), {0});
    auto gate = [&] {
      sigmoid.run(ctx, {ops::read(ctx, x), ops::write(ctx, y)});
    };
    auto scan = [&] { sum.run(ctx, {ops::read(ctx, x), ops::write(ctx, y)}); };
#endif
    measure("sigmoid", s.a, gate);
    std::vector<float> host(n);
    ok(r::Memcpy(host.data(), y.data(s.a), y.nbytes(), r::kMemcpyDeviceToHost));
    check(std::all_of(host.begin(), host.end(),
                      [](float v) { return v == 0.5f; }),
          "sigmoid result");
#ifdef TEST_MANAGED
    reject([&] { (void)ops::capture(std::move(sigmoid)); });
#endif
    std::fill(host.begin(), host.end(), 1);
    ok(r::Memcpy(x.mutable_data(s.a), host.data(), x.nbytes(),
                 r::kMemcpyHostToDevice));
    measure("cumsum", s.a, scan);
    ok(r::Memcpy(host.data(), y.data(s.a), y.nbytes(), r::kMemcpyDeviceToHost));
    for (size_t i = 0; i < n; i++)
      check(host[i] == float(i + 1), "cumsum result");
    auto stats = client.stats();
    std::printf("GATES_OK peak=%zu live=%zu\n", stats.peak_bytes,
                stats.live_bytes);
  }
  s.retire(m);
}
#endif

void benchmark(rt::Device d) {
  Streams s;
  rt::MemoryManager m(d, {Policy::Arena, 16u << 20});
  {
    auto client = m.bind(s.a);
    auto context = ops::make_context(client);
    auto x = client.empty(layout(n)), out = client.empty(layout(2 * n));
    fill(x, 21, s.a);
    ops::functional::CatArgs args{{x.view(), x.view()}, out.view()};
    auto plan = ops::functional::prepare_cat_args(context, args, {0}, policy);
    auto order = [&] {
      (void)x.data(s.a);
      (void)out.mutable_data(s.a);
    };
    measure("workspace", s.a,
            [&] { auto lease = context.acquire_workspace(4096); });
    measure("view", s.a, [&] { plan.run(context, args); });
    measure("handoff", s.a, [&] {
      order();
      plan.run(context, args);
    });
    measure("immediate", s.a, [&] {
      ops::functional::cat(context,
                           {ops::read(context, x), ops::read(context, x)},
                           ops::write(context, out), {0}, policy);
    });
    ok(r::StreamSynchronize(s.a));
#ifdef TEST_MANAGED
    auto ctx = ops::bind(client);
    auto p = ops::managed::prepare_cat(ctx, {x, x}, out, {0}, policy);
    measure("bound", s.a, [&] { p.run(); });
    measure("automatic", s.a,
            [&] { ops::managed::cat(ctx, {x, x}, out, {0}, policy); });
    auto graph = ops::capture(std::move(p));
    measure("graph", s.a, [&] { graph.launch(); });
#else
    auto exec = rt::ExecutionContext::on(client);
    rt::Resources keep;
    keep.hold(x, rt::Access::ReadOnly);
    keep.hold(out, rt::Access::ReadWrite);
    auto graph = rt::CapturedGraph::capture(exec.borrow(), std::move(keep),
                                            [&] { plan.run(context, args); });
    measure("graph", s.a, [&] {
      order();
      graph.launch(exec.borrow());
    });
#endif
    verify(out, 21, s.a);
    auto y = m.bind(s.b).empty(layout(2 * n)),
         z = m.bind(s.c).empty(layout(2 * n));
#ifdef TEST_MANAGED
    auto b = ops::bind(m.bind(s.b)), c = ops::bind(m.bind(s.c));
    auto l = ops::managed::prepare_cat(b, {x, x}, y, {0}, policy);
    auto r = ops::managed::prepare_cat(c, {x, x}, z, {0}, policy);
    auto readers = [&] {
      l.run();
      r.run();
    };
#else
    auto b = ops::make_context(m.bind(s.b)), c = ops::make_context(m.bind(s.c));
    ops::functional::CatArgs lhs{args.inputs, y.view()}, rhs{args.inputs, z.view()};
    auto l = ops::functional::prepare_cat_args(b, lhs, {0}, policy);
    auto r = ops::functional::prepare_cat_args(c, rhs, {0}, policy);
    auto readers = [&] {
      (void)x.data(s.b);
      (void)y.mutable_data(s.b);
      l.run(b, lhs);
      (void)x.data(s.c);
      (void)z.mutable_data(s.c);
      r.run(c, rhs);
    };
#endif
    measure("fanout", s.a, [&] {
      readers();
      fill(x, 21, s.a);
    });
    verify(y, 21, s.a);
    verify(z, 21, s.a);
  }
  s.retire(m);
  puts("BENCH_OK");
}
} // namespace

int main(int argc, char **argv) {
  std::setbuf(stdout, nullptr);
  try {
    const rt::Device device(r::generated_detail::kDefaultDeviceType, 0);
    rt::DeviceGuard guard(device.type(), device.index(), true);
    check(rt::library_abi() == rt::header_abi, "RT ABI mismatch");
#ifdef TEST_ASCEND
    if (argc == 2 && std::strcmp(argv[1], "--native") == 0) {
      native(device);
      return 0;
    }
#endif
    if (argc == 2 && std::strcmp(argv[1], "--bench") == 0)
      benchmark(device);
    else {
#ifdef TEST_MANAGED
      for (auto p : {Policy::Arena, Policy::Direct, Policy::OnDemand})
        exercise(device, p);
#else
      benchmark(device);
#endif
    }
  } catch (const std::exception &error) {
    std::fprintf(stderr, "FAIL %s\n", error.what());
    return 1;
  }
}
