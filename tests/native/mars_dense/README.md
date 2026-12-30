# Mars dense operator graph checks

Use the Release Ninja build configured for Mars and the HPCC and InfiniRT
paths from the build environment. Run with one free device and Mars PyTorch.

```sh
python3 build_probe.py "$BUILD/ops"
python3 check_dense.py "$BUILD/ops/dense_probe.so"
python3 check_blocked.py "$BUILD/ops/blocked_probe.so"
python3 check_cache.py "$BUILD/ops/cache_probe.so"
```

The probe captures bias, NeoX rotation and paged cache update, dynamic INT8
activation quantization and an INT8 projection with broadcast BF16 bias.
It replays the graph twice with different inputs and checks skipped slots,
zero rows, rounding, scales and projection error.

Both token-major and head-major storage use logical shape
`[pages, 256, heads, 128]`. The reference scatters updates into two pages
by logical slot and compares both complete caches, including untouched
elements. The graph is captured separately for each shape and layout.

The blocked BF16 probe compares the projections with FP32 references.
It exercises raw inputs, residual addition followed by RMSNorm, and SwiGLU.
The test covers the 16 to 17 row transition from the small matrix kernel
to weight unpacking and hcBLAS. Each replay changes the input and residual.

The compact test uses identical activation sequences with both weight
layouts. It checks the device bitwise verification result, simulates
exception table overflow and exercises the padded MLP channels.
The normalized split projection also emits a tiled SwiGLU result for
four and 16 rows. Check this result against a reference that rounds both
projection halves to BF16 before SiLU. Check tiled down inputs with both
weight layouts.

The compact cache probe uses exclusive 256-token pages in random order.
It checks chunked prefill and replays decode across 64-token tile and page
boundaries with interleaved QKV strides. It compares attention with an FP32
reference and checks all live K/V bits after restoring row-major storage.
The last incomplete tile stays row-major and participates in the final
softmax reduction. Closed tiles keep a full fourth stripe for exceptions.
