# Optional MetaX state provider

`CausalConv1d` implements the causal convolution contract with K=4 and three history elements.
`FusedGatedDeltaNetGating` implements the gating contract with FP16, BF16 or FP32 inputs and
FP32 outputs. `ChunkGatedDeltaRule` supports dense and packed prefill, and
`RecurrentGatedDeltaRule` handles single-token decode with logical 32-lane groups.
`MambaSelectiveScan` uses FP32 recurrent state with native contiguous and strided launches,
including FP32 parameters with lower-precision sequence tensors.
The package verifies the fixed CUDA-style sources and imports the device sections at build time.
Each MACA launcher checks context and stream ownership and reports errors without synchronizing.
Chunk preparation sizes the FP32 workspace from the requests, heads and state dimensions.
Other state providers use zero workspace. All report `capture_safe=false`.

The recurrent compatibility signature writes zeros for invalid-slot output. The modern
contract preserves that output. Both preserve the state for invalid slots, and the tests
check each public behavior.

Add this directory to `INFINIOPS_PACKAGE_PATHS` to enable the MetaX slot 0 extension. Use the MACA
compiler and set `METAX_LINKED_SDK_ROOT` to the selected MACA SDK. The installed source-package
consumer can supply `METAX_STATE_NATIVE_ROOT` explicitly to locate the verified device code.

Enable `INFINIOPS_METAX_TEST_STATE` in the [shared MACA consumer](../../../../tests/devices/metax_routed_ops)
to run the [convolution cases](../../../../suites/sequence/causal_conv1d.json) and
[gating cases](../../../../suites/sequence/fused_gated_delta_net_gating.json), plus the
[chunk](../../../../suites/sequence/chunk_gated_delta_rule.json) and
[recurrent](../../../../suites/sequence/recurrent_gated_delta_rule.json) cases and the
[Mamba scan cases](../../../../suites/sequence/mamba_selective_scan.json) through typed
and legacy routes.
