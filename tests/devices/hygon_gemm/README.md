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

## Short interleaved attention scores

With a typed DTK SDK containing both the GEMM and strided GEMM providers,
configure this directory with `-DHYGON_GEMM_MODERN=ON` and build only the
`hygon_gemm_scores` target. Run `hygon_gemm_scores ORDINAL PCI` on an idle
device, passing the PCI address returned by the DTK runtime. This checks
the strided provider on FP32 and BF16 heads, transposed views, K=71/72/73,
partial tiles and rebinding with reduced alignment on a new stream.
The fixture checks exact dyadic samples, nonfinite classifications,
input immutability and output guards. It does not time full-length attention.
