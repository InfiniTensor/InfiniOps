# Managed storage views and rebinding

Include `<infini/ops/storage/rebind.h>` when working with owning `infini::rt::Tensor` handles.
This is an opt-in argument adapter for the RT storage APIs. It has no device
provider, workspace, code generator, or graph capture dependency. A borrowed
`infini::ops::Tensor` is a descriptor and cannot replace someone's storage.

```cpp
namespace st = infini::ops::storage;
// result and source are infini::rt::Tensor handles on one device.
auto previous = result;
st::rebind(result, source);                          // preserve source geometry
st::rebind(result, source, 2, {2, 3}, {4, 1});      // source must be contiguous
auto snapshot = st::view(source, 0, {2, 3});         // keeps its own owner
```

* `view` projects a strided layout onto the source's visible storage region.
  The signed element offset is relative to the source's **logical origin**.
  The new view may extend outside the source's logical shape, never beyond the
  visible region. Use the RT API directly for absolute byte offsets. Omitted
  strides are contiguous, with empty axes contributing a factor of one.
  Explicit strides and dimensions must be nonnegative. An empty shape denotes
  a scalar.
* Both `rebind` overloads require live handles with the same dtype and device.
  Rebinding changes only the destination handle and preserves all other aliases.
  The explicit layout overload adds the contiguous-source requirement of ATen
  `set_.source_Tensor_storage_offset`. It accepts self-rebinding. Exceptions leave
  the destination unchanged.
* The replacement has the permissions of the new source, restricted to
  read-only for overlapping or possibly overlapping layouts. The old allocation
  is never written. No storage growth is permitted, including for empty views
  whose origins exceed capacity. A writable tensor is not proof of disjointness
  from other operator arguments. Normal operator validation still applies.
* InfiniRT validates allocation bounds, alignment and overlap, and retains the
  underlying owner. No pointer is reimported. Reacquire borrowed descriptors
  after replacement. A prepared operation keeps its original binding. Prepare
  again to consume the new view. Stream ordering applies at the next actual
  read or write, not at the metadata-only change. Use normal managed invocation
  or the explicit RT stream handoff for that access.

An adapter cannot emulate an in-place storage change by applying it to a
temporary descriptor constructed over an output buffer. The caller must supply
a mutable owning handle. For a payload copy, call `rt::Tensor::copy_from`.
