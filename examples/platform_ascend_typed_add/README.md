# Ascend typed Add source package

This optional package implements the existing `AddV2` contract through a
typed plan that owns its CANN tensor descriptors and a repeatable executor.
It prepares once, binds the live operands on each call and submits on the
original context and stream. It requires no caller workspace for the tested
case. The provider does not synchronize the stream and reports
`capture_safe=false`.

The supported fixture uses disjoint, 64-byte-aligned FP32 tensors of shape
`[256, 1024]` with exact strides `[1024, 1]` and alpha `0.5`. Build against
the measured CANN 8.2.RC1 libraries. Supply a stream created in the active
context. The example checks that execution reuses that context and stream
identity. It does not establish that an arbitrary supplied stream belongs
to the active context. Keep the runtime and stream alive through plan
destruction and the device buffers alive until stream completion.

The ownership proof covers successful reuse enablement. CANN documents
explicit executor destruction after enabling reuse. The rollback of an
executor when reuse enablement itself fails is unqualified. Keep this
example outside a production package until that failure path is resolved.

Configure `consumer/` with `CMAKE_PREFIX_PATH` pointing to the installed
InfiniOps SDK and `ASCEND_TYPED_ADD_CANN` to the verified toolkit directory.
The executable assembles this package into its own SDK registry and
selects `example.ascend.add_v2.cann82` explicitly. The local registry
infers a default when it contains a single provider. The installed SDK's
global registry is separate and retains its own provider selection. The fixture checks
same-plan rebinding, exact output and guards, original-stream enforcement,
and release with a recorded stream event. The ordinary 17-family Ascend
recipe requires no changes and keeps its existing Add routes.
[Executor ownership diagnostic](../../verification/evidence/contract-progress-20261117/ascend-add-executor-ownership-20261122.json)
