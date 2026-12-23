# MetaX ATen compatibility package

This package exposes Add slot 1, GEMM slot 2, and RotaryEmbedding slot 1
on CPU and MetaX. Each old adapter calls the submission function in its
corresponding modern MACA provider package. The three packages use the
same pinned InfiniRT and MACA Torch environment.

To build these adapters in isolation, select this directory through
`INFINIOPS_PACKAGE_PATHS` on a Linux ABI 1 MACA build and enable
`INFINIOPS_ENABLE_LM_COMPAT`. Set `METAX_ATEN_FIXED_SOURCE` to the pinned
InfiniOps source and provide `METAX_LINKED_SDK_ROOT`,
`METAX_LINKED_TORCH_ROOT`, and `METAX_LINKED_BRIDGE_ROOT`. Linked
FlashAttention is optional and comes from its own package. The existing
linked Attention recipe also enables these adapters via
`METAX_LEGACY_ATEN_ALTERNATES` and its existing source setting.

The corresponding shared tests live in `suites/`. The
[`metax_routed_ops` runner](../../../../tests/devices/metax_routed_ops)
selects a contract, a provider ID and an explicit legacy slot.
