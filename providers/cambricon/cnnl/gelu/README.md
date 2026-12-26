# CNNL GELU forward

Optional next variant for `infini.gelu@1:Tensor.out`. This package links the
locally installed Cambricon Neuware CNNL 2.2.14 C API on MLU590-M9D. It needs
no BANG sources or external framework. The common resolver checks the InfiniRT
CNRT identity. Configuration checks both the header and the resolved CNNL
library. The SDK's post-link verifier checks the SONAME dependency, link map
and SHA-256 for `cnnlActivationForward`, `cnnlCastDataType` and `cnnlSetQueue`.
The same checks apply to final targets built with `infiniops_attach_provider`.
Qualified SHA-256 values from the installed SDK

- `include/cnnl.h` — `b5113158e8cea0fc455b12c70d6ab5426536d41b8983fa7074f0583d4913eb20`
- `lib64/libcnnl.so.2` — `cc7c1a878a936c167e612c09162926b37e17ffc592b38cb8c60ce1aea4abf93b`

The product keeps the relocatable `libcnnl.so.2` dependency. Deploy the same
qualified DSO on the loader path. The link check applies to the build inputs.
At execution the provider checks the device and CNNL version. A deployment
that changes the loader search path must also verify the resolved file hash.

CNNL's `cnnlSetActivationDescAttr` selects GELU and high precision.
`CNNL_ACTIVATION_APPROXIMATE` is the plan's `tanh_approximation` value.
False selects erf. Only true selects tanh. For BF16 erf the plan calls
`cnnlCastDataType`, FP32 `cnnlActivationForward` and `cnnlCastDataType`.
CNNL 2.2.14 requires matching GELU input and output types in both
activation forward APIs. Direct BF16 erf with either API differs from the
promoted path for 8 of 65536 encodings on MLU590-M9D. For example, at
-3.140625 the direct result is -0.0026397705078125 and the promoted result
is -0.002655029296875. Keep both conversions for this mode.
Supply two disjoint FP32 arrays in caller workspace, each rounded up to 256
bytes, base aligned to 256 bytes. For BF16 tanh the qualified direct call
matches FP32 CNNL rounded to BF16 over all BF16 encodings (NaNs compared by
class). FP32 and BF16 tanh use zero scratch. Results can differ from BANG
by rounding. Recheck training loss before deployment.

All ranks flatten to one contiguous descriptor with INT32 storage byte bound.
Only disjoint input and output are legal per the public contract. Empty tensors
submit nothing. Use the owning current device and a non-null queue. Keep plan,
buffers and scratch alive through completion. Order submissions before rebinding
the non-reentrant plan on a different queue. No graph capture claim.

## Build and selection

Append `cambricon/cnnl/gelu` to `INFINIOPS_PLATFORM_PACKAGES`. The variant
is selectable with `Policy{"cambricon.cnnl.gelu.high_precision"}` even alone.
A minimal SDK can be built from this repository root with

```sh
cmake -S . -B build-gelu -DCMAKE_PREFIX_PATH="$RT_ROOT" \
  -DCMAKE_INSTALL_PREFIX="$PWD/sdk-gelu" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=OFF -DINFINIOPS_ENABLE_BUILTIN_CPU=OFF \
  -DINFINIOPS_ENABLE_LEGACY=OFF -DINFINIOPS_PUBLIC_CONTRACTS=activation/gelu \
  -DINFINIOPS_PLATFORM_PACKAGES=cambricon/cnnl/gelu
cmake --build build-gelu -j2
cmake --install build-gelu
```

For training keep the existing `cambricon/bang/activations` package and its
normal inputs. Add `-DINFINIOPS_CAMBRICON_CNNL_GELU_AUTO=ON` to install the
optional GELU selector. Leave other GELU selectors disabled. Unpinned eager
calls use CNNL for supported dense BF16 tensors with at least 4096 elements.
Other requests retain the product's existing selection. An explicit ID or
`prepare_fixed` bypasses this selector. Once submission starts, errors propagate.
Turn AUTO off to restore original defaults. No shared profile edits are required.

## Per-process choice

A combined build with both packages can instead enable
`INFINIOPS_CAMBRICON_ORDERED_GELU_SWITCH` and
`INFINIOPS_CAMBRICON_CNNL_GELU_SWITCH` with CNNL AUTO off. Both switches
default to off. Before registry creation, set
`INFINIOPS_CAMBRICON_ORDERED_GELU=cnnl` for the same CNNL selector as AUTO,
or use `1` for the ordered BANG tanh selector. Other values install neither.
Do not change this variable during registration. Explicit policies and
capture exclusions still apply. Backward selection is independent.

With the combined SDK and an isolated device, run the
`tests/devices/cambricon_gelu_tanh` consumer in separate processes with
the variable unset (no argument), set to `1` (`--ordered`), and set to
`cnnl` (`--cnnl`). Each run checks automatic dispatch against the selected
fixed implementation, including threshold boundaries and queue rebinding.

## Coexistence test

Use a combined installed SDK and its matching InfiniRT and Neuware roots.
Expose one approved idle device, set `INFINIOPS_TEST_CAMBRICON_PCI` and
`INFINIOPS_TEST_CAMBRICON_UUID` (32 lowercase hex digits), and use the site's
normal dynamic loader. From this package directory

```sh
cmake -S test -B build-test -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$OPS_ROOT;$RT_ROOT"
cmake --build build-test -j2
build-test/check_gelu --auto
```

Omit `--auto` for the explicit variant build. The test compares both modes with
independent FP64 references, the original BANG default and rounded CNNL FP32.
The BF16 acceptance bound is `2e-6 + 0.004 * abs(reference)`. It also rebinds
both addresses and streams. Timings are synchronized host microbenchmarks.

With just this package installed use `check_gelu --standalone` to verify that
only an explicit ID can select the variant. The combined SDK additionally
tests the old default on padded rows, the automatic size boundary, fixed
selection, preparation lifetimes, alias rejection and workspace leases.

For a separate Linux diagnostic build set `-DTRACE_CNNL_GELU=ON` on the test
CMake command and run `check_gelu --trace` with the AUTO-enabled SDK. The
test executable intercepts its own forward call, inspects the bound CNNL
descriptor and queue and submits once to the real DSO. Compare each printed
first and second queue with the following vendor call. Keep tracing off for
timings. The package itself contains no tracing or symbol interposition.

## Negative link tests

Run `bash test/reject_link.sh` from this package with `RT_ROOT` and
`NEUWARE_HOME` set. The test builds a tiny inert library with the vendor SONAME
and checks rejection at configure time and when the linker finds it first.
It checks that a failed link leaves no product ELF. The isolated temporary
build tree is printed for inspection. No device is needed.

## Installed and target-local regression

With the standalone SDK installed, configure the test with
`-DATTACH_CNNL_GELU=ON -DTRACE_CNNL_GELU=ON`. This builds the same package
into the consumer via `infiniops_attach_provider` and verifies its link map
independently. A separate diagnostic module forwards vendor calls and reads
their queues. The executable and the SDK both link the actual CNNL library.

With one approved idle MLU selected as above, run on the deployment host

```sh
LD_PRELOAD="$PWD/build-test/libgelu_trace.so" build-test/check_gelu --embedded >embedded.log
python3 test/check_trace.py embedded.log
```

The test compares the target-local registry with the installed SDK on two
queues for each mode and shape. The log check requires the expected submission
order, success status, queue, hit count and SHA-256 of the actual vendor file.
Keep the diagnostic module out of normal application launches.
