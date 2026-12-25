# Optional MetaX vision provider

The package imports the fixed LayerNorm layout and device calculation, uses the MACA block
reduction header, and launches through the active MACA context and stream. It supports the
shared contract's FP32, FP16 and BF16, including strided parameters and optional bias.

Add this directory to `INFINIOPS_PACKAGE_PATHS` with the MACA compiler and the pinned
`METAX_LINKED_SDK_ROOT`. Outside the repository, set `METAX_VISION_NATIVE_ROOT` to the
verified source tree. The package registers the existing modern and legacy LayerNorm
signatures with MetaX slot 0.

Enable `INFINIOPS_METAX_TEST_VISION` in the [shared MACA consumer](../../../../tests/devices/metax_routed_ops)
to run the [LayerNorm cases](../../../../suites/normalization/layer_norm.json) and their
FP16 and BF16 variants.

The Qwen3.5 position-embedding resize uses a separate opt-in package
[`platform_metax_resize`](../resize). It shares the existing
`ResizeBilinear2d` contract and the legacy `UpsampleBilinear2d` mapping. Its private header
contains the device calculation. The provider owns MACA stream validation and submission,
and declares `capture_safe=false`. Set `INFINIOPS_METAX_TEST_RESIZE=ON` in the same
consumer to run the [six shared resize cases](../../../../suites/spatial/resize_bilinear2d.json).
