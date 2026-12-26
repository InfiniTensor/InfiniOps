# Hygon public GEMM conformance

The fixture runs the short legacy `Call`, the full legacy `Make` with a short invocation, and then
reuses the same prepared object with live alpha, a new output address and a different stream.
It checks the frozen default slot, the legacy `FullFp32` configuration rejection, zero external
workspace, input immutability and output padding. The candidate also runs the typed default and
`FullFp32` plans. The independent reference uses exactly representable low bits that disappear
in TF32. Both legacy arms must agree byte for byte. The typed default must match the old arm,
and typed `FullFp32` must retain the low bits and the guard bytes.

Configure the fixture against an independently installed SDK for each arm, using the fixed DTK
compiler, `CMAKE_PREFIX_PATH` with the corresponding SDK and fixed RT, and the
`HYGON_DTK_CUDA_ROOT` and `CUDAToolkit_ROOT` paths to the same DTK installation. Build the
`hygon_gemm_public_probe` target. Set `-DHYGON_GEMM_MODERN=OFF` for the original SDK and
`-DHYGON_GEMM_MODERN=ON` for the candidate SDK with both APIs enabled.

Run each executable with its matching installed libraries on the same idle
device. Pass the device ordinal, PCI BDF and a fresh output directory.
Check exit status and loaded libraries separately. Compare both directories
with `python3 -B tests/devices/hygon_gemm/compare.py OLD_OUTPUT NEW_OUTPUT`.

## Interleaved BF16 regression

For a typed-only training SDK, configure with `-DHYGON_GEMM_MODERN=ON` and
build just `--target hygon_gemm_interleave` in Release mode. Run
`hygon_gemm_interleave ORDINAL ROWS ROUNDS` on an idle device. For example,
`hygon_gemm_interleave 0 134 600` checks 16,800 submissions. Repeat on
other admitted devices with different row counts, including 200 and 173. The default is the physical BLAS TN layout.
Also run `hygon_gemm_interleave 0 144 600 NN` for the NN layout used by
input gradients, including widths 109 and 144 on separate devices.

The probe reuses the same device addresses while changing shape and data.
It checks every output against integer dot products rounded once to BF16.
A run on one fixed shape can miss failures on the first calls after a switch.
This is an optional correctness stress test, not a timing benchmark.

## Ordered BF16 projection

For a modern Hygon SDK containing the GEMM default and the strided domain,
configure with `-DHYGON_GEMM_MODERN=ON`, build just
`--target hygon_gemm_projection_2560` and run
`hygon_gemm_projection_2560 ORDINAL` on an idle device. The fixture uses
the public prepared API with reduced precision permitted, verifies both
compact B layouts and checks the original FP32 accumulation order, guard
words, tail rows and nearby fallback shapes.

## Ordered BF16 projections

In a typed-only DTK SDK containing both the GEMM package and the strided
GEMM implementation, configure this fixture with `-DHYGON_GEMM_MODERN=ON`.
Build `--target hygon_gemm_projection_4096` in Release mode and run
`hygon_gemm_projection_4096 ORDINAL` on an idle device. The probe uses
the default registry selection with reduced precision permitted. It checks
an ordered FP32 host reference, cancellation, overflow, tail rows, both
compact weight layouts, explicit transpose, padding, adjacent K sizes and
plan rebinding to misaligned inputs on a second stream.

## BF16 reduction permissions for narrow projections

Build the same typed-only interleave target with the full native Hygon SDK.
With the default SDK, run `hygon_gemm_interleave 0 132 4 TN projection`
and repeat with NN. Relaxed calls should stay on the strided route.
For a separate gfx936 SDK built with `-DINFINIOPS_HYGON_NARROW_BLAS=ON`,
append `narrow` after `projection` or `mixed`. Only use this opt-in build
for controlled comparisons. Training loss equivalence is unresolved.
Use row counts 63, 64, 109, 132, 173, 209, 256 and 257 on idle devices.
This passes the permission to reduce precision on all calls and checks
the selected provider as well as the exact rounded output. It alternates
explicit transposition and a compact transpose view for TN. With the option enabled, for 64–256
rows, 3584-by-8 TN, 1024-by-16 TN and 1024-by-8 TN or NN should use DTK
BLAS. The 1024-by-12 control and boundary rows 63 and 257 remain on their
prior route. A non-unit scaling factor or a prohibition on split-K must
still exclude this permissive DTK route. Keep projection probes within
512 rows so the generic strided implementation supports every control.

For non-integral inputs, repeat the row and layout sweep above using
`hygon_gemm_interleave 0 132 6 TN mixed`. Six rounds pair compact transpose
views with explicit transposition for normal inputs, varying powers of two,
and cancellation pairs. Each shape first exercises the permissive route,
then the no-split-K fallback, then the default. Each result must be finite
and within a relative L2 norm of 0.005 of a sequential CPU FP32 reference.
The mixed records report round, M, K, N, policy (0 permissive, 1 unsplit,
2 default), DTK selection, entries differing from the permissive output,
relative L2 error, 99th percentile absolute error, and maximum absolute error.

## Short interleaved attention scores

With a typed DTK SDK containing both the GEMM and strided GEMM providers,
configure this directory with `-DHYGON_GEMM_MODERN=ON` and build only the
`hygon_gemm_scores` target. Run `hygon_gemm_scores ORDINAL PCI` on an idle
device, passing the PCI address returned by the DTK runtime. This checks
the strided provider on FP32 and BF16 heads, transposed views, K=71/72/73,
partial tiles and rebinding with reduced alignment on a new stream.
The fixture checks exact dyadic samples, nonfinite classifications,
input immutability and output guards. It does not time full-length attention.

## BF16 vision MLP shape switches

With the typed DTK GEMM package and strided domain, configure this fixture
with `-DHYGON_GEMM_MODERN=ON`, build `--target hygon_gemm_vision_mlp` and
run `hygon_gemm_vision_mlp ORDINAL`. The test reuses storage across the
4096-token down projection, gradients and a 4095-row tail. It rebinds
each plan on a second stream at a one-element offset and returns to the
default stream. Signed selectors and infinities give an exact full-output
oracle independent of the BLAS reduction order.
The up projection also exercises the compact transposed weight view at
4096 and 4095 rows. On gfx936 with DTK 26.04 the mixed-exponent case checks
every BF16 output bit against 64-row submissions to catch changes in the
reduction order that single nonzero selectors cannot expose.
The same plans are rebound to identical and overlapping input ranges.
The same fixture covers 1152-wide square projections with both compact
weight layouts at 4096, 2048 and 1024 rows, plus a 4095-row selector test.
The mixed-exponent comparisons rebind the full and 64-row plans to the
same storage, including a read overlap starting eight BF16 values later.

To test the optional square path, configure the provider SDK with
`-DINFINIOPS_HYGON_SQUARE_BLAS=ON` using the gfx936 DTK frontend. This
switch defaults to OFF. On DTK 26.04 compact BF16 inputs with 1152
features and 1024, 2048 or 4096 rows qualify for the unit-scale path.
The NN gradient uses 1024-row BLAS submissions. The TN forward pass
reuses the QKV tile with four FP32 groups and 64 reduction elements
per group. Shared reads or misaligned addresses retain 64-row BLAS.
The order check above compares both paths against the original grouping.
