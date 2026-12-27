# Running operators on InfiniRT tensors

The managed entry points require an InfiniRT SDK with managed API level 2.
The CPU workflow tests revision `810a170e574a11f5de944bde05201437ebbf25eb`
with legacy disabled. Use the same RT library for the application and Ops.
The original `ops::functional` functions keep their signatures and take
borrowed TensorViews. Use `ops::managed` for RT-owned tensors.

## Bind once per stream

```cpp
#include <infini/ops/managed.h>
#include <infini/ops/contracts/add.h>

namespace ops = infini::ops;
namespace rt = infini::rt;

void example(rt::MemoryManager &memory, rt::runtime::Stream stream,
             const rt::Tensor &a, const rt::Tensor &b, rt::Tensor &out) {
  auto ctx = ops::bind(memory.bind("inference", stream));
  ops::managed::add(ctx, a, b, out);
}
```

Use an explicit accelerator stream, or null on CPU. A framework that already
owns an RT bound execution context can use `ops::make_context(bound)`. Allocate
with `ctx.empty(layout)`. Bind multiple named clients of the same manager to
share an Arena. Each client keeps its own accounting and limits.

The generated argument order follows the functional API. Inputs are const
tensor references and outputs are mutable references. Pass an address or
`nullptr` for optional arguments and vectors for lists. Attributes and policy
come last. Contract roles determine read and write registration. Slices and
transposes retain their offset and strides. Each provider still checks layout,
placement and aliasing. Raw pointers and views carry no ownership guarantee.

## Reuse a plan

```cpp
auto plan = ops::managed::prepare_add(ctx, a, b, out);
plan.run();
```

Preparation binds the exact tensors and reserves the declared workspace.
Repeated runs register the strongest nonempty access per allocation on the
bound stream. A zero-capacity region keeps its owner alive without hiding
a nonempty sibling. A writable access retains the writable projection.
Long tensor lists use a temporary storage-ID index during preparation.
The plan keeps only the ordered, deduplicated uses.
Change the contents in place, or prepare another plan to change addresses.
Use the low-level Plan with explicitly managed views for address rebinding.

* `run()` submits without requesting a completion. Keep the plan alive for
  native resources needed by asynchronous work. Follow the same rule for
  immediate calls and external owners.
* `submit()` retains resources on the RT completion queue with batched fences.
* `auto done = plan.submit_async()` retains resources and returns an exact
  checkpoint. Call `other.wait(done)` to order another context, or
  `done.wait()` for a host wait. Call `ctx.drain()` to retire queued batches.

The stream is borrowed. Serialize host submissions, including handoffs of the
same storage. Do not race use registration against a submission from another
thread. Use separate plans on concurrent streams. Finish work, destroy plans
and contexts, retire the stream on the manager, then destroy the native stream.
Create a new binding even if the driver recycles the handle. Providers may also
require the original device, host thread and native context to remain current.
A throwing submission may have performed work. Do not automatically retry it.

## Capture fixed bindings

With a graph-enabled RT and the `runtime/contiguous_cat` package, prepare
two non-overlapping outputs of the correct size. Include
`<infini/ops/contracts/cat.h>` and use the following sequence on one context.

```cpp
ops::Policy policy{std::string("runtime.contiguous.cat:") + ops::contracts::Cat::hash};
auto p = ops::managed::prepare_cat(ctx, {x, x}, tmp, {0}, policy);
auto q = ops::managed::prepare_cat(ctx, {tmp, tmp}, out, {0}, policy);
p.run();
q.run();
if (p.capture_safe() && q.capture_safe() &&
    rt::capabilities(ctx.execution().device()).graph) {
  auto graph = ops::capture(std::move(p), std::move(q));
  graph.launch();
  auto done = graph.launch_async();
  other.wait(done);
  auto retired = graph.release_async();
  retired.wait();
  ctx.drain();
}
```

Warm-up performs real work. Capture consumes the plans and retains all
bindings, including intermediate storage. Input registration happens outside
capture and before each replay. Dynamic workspace requests during capture
fail. Keep the graph on its original stream. After release it cannot launch
again. If capture starts and then fails, discard the consumed plans.
Device graph support alone does not qualify an individual provider.

## Provider workspace

Use `Context::lease(bytes, alignment)` for temporary stream-ordered storage.
The allocator must meet the requested alignment. For a fixed size, advertise
the workspace in the plan and use the caller-supplied region in execution.
An eager, non-reentrant provider with a dynamic query may own one
`PlanScratch` per independent temporary. Its `bind` returns false for a raw
allocator so the provider can use its native fallback. A warm slot keeps its
high-water allocation until the plan is destroyed or rebound. For example, ACLNN
providers bind ordinary eager workspace this way. Other examples include
overlap buffers, embedding row markers, index validation flags and sampling
control values. Raw contexts keep their native allocation paths. Named
slots with concurrent lifetimes, address-bound executors and capture-aware
pools remain provider-owned. Do not use one slot for two live temporaries.

## Device checks

Build the standalone consumer in `tests/rt` against installed SDKs with
`CMAKE_PREFIX_PATH` pointing to both prefixes. Enable `TEST_ASCEND` for an
Ascend build with `ascend/aclnn/gates_axis`. Run CTest, then
`rt_device --bench` for host submission and synchronized batch timing.
Use `TEST_MANAGED=OFF` for a reference build with the original Ops API.
The tests require a graph-capable accelerator and an explicit runtime Cat
provider. They do not require an upper framework or a legacy SDK.
