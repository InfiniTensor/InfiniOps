# CNNL RMSNorm with training statistics

This optional package implements the existing `infini.rms_norm_with_stats@1:Tensor.out`
contract. Select `Policy{"cambricon.cnnl.rms_norm_with_stats"}` explicitly. Registration
uses `add_variant` and leaves the default route unchanged. On a support miss, select
another qualified provider before submission. Do not retry a partial submission.

## Qualification and limits

The vendor API comes from Neuware CNNL 2.2.14, GNU Build ID
`4ce282d3e73f977bcff67173489cd500a557381c`. The package checks SHA-256 of the
header and DSO at configure time and checks the runtime version before use.
Deploy that same DSO. The common resolver checks that CNNL and InfiniRT use
the same CNRT headers and library. No vendor sources or binaries are included.

Supply contiguous BF16 x [L,C], w [C], y [L,C] and FP32 r [L], with positive
dimensions, at most INT_MAX matrix elements and disjoint outputs. Set a finite
positive epsilon. An explicit queue must belong to the active native MLU
context. Queue changes within that context are allowed after ordering prior
work. The caller owns input, output and scratch storage through completion.
Graph capture is not qualified.

- STD (0) runs `cnnlRmsNormForward_v2` on axis 1 without scale, writing the
  rounded BF16 activation and FP32 inverse RMS. `cnnlOpTensor` multiplies
  by w with FP32 computation and BF16 output. Passing scale to the first
  call would lose the required intermediate rounding.
- OFFSET (1) passes w and centered gamma 1 directly to the same forward API.
  Normalization and scaling precede the single BF16 rounding.
- The provider disables reduced precision explicitly. Reduction order may
  differ from BANG and from separately dispatched arithmetic. Revalidate
  training numerics before changing any model route.

Use the prepared plan's workspace size with 256-byte alignment and no tensor
overlap. STD needs a rounded-up BF16 matrix plus the larger vendor scratch
requirement. OFFSET needs only the RMS scratch. Bind all addresses anew on
every call. Tests cover MLU590-M9D, including dense 314/319/759 by 4096 and
long 128-wide head rows. Flattening requires a compatible stride and separate
validation of the model's weight semantics.

## Build and run a focused test

From the repository root, set RT_PREFIX to the installed Cambricon InfiniRT
and NEUWARE_HOME to its matching SDK. Use a compatible C++ runtime. The test
requires a single visible, reserved, idle card. Set INFINIOPS_TEST_CAMBRICON_PCI
and INFINIOPS_TEST_CAMBRICON_UUID (32 lowercase hex digits) from its identity.

```sh
cmake -S . -B build-stats -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$RT_PREFIX" -DCMAKE_INSTALL_PREFIX="$PWD/sdk-stats" \
  -DBUILD_TESTING=OFF -DINFINIOPS_ENABLE_SUITES=OFF \
  -DINFINIOPS_ENABLE_BUILTIN_CPU=OFF -DINFINIOPS_ENABLE_LEGACY=OFF \
  -DINFINIOPS_PLATFORM_PACKAGES=cambricon/cnnl/rms_norm_with_stats \
  -DINFINIOPS_PUBLIC_CONTRACTS=normalization/rms_norm_with_stats
cmake --build build-stats -j2
cmake --install build-stats
tests=providers/cambricon/cnnl/rms_norm_with_stats/tests
python3 "$tests/fixtures.py" suites/normalization/rms_norm_with_stats.json >fixtures.txt
c++ -std=c++17 -O2 -ffp-contract=off -DRMS_TRACE -Wl,-E \
  -Isdk-stats/include -I"$RT_PREFIX/include" -I"$NEUWARE_HOME/include" \
  -Itests/devices/cambricon_common "$tests/consumer.cc" "$tests/trace.cc" \
  -Lsdk-stats/lib -L"$RT_PREFIX/lib" -L"$NEUWARE_HOME/lib64" \
  -linfiniops -linfinirt -lcnnl -lcnrt -ldl -o rms-stats-test
LD_LIBRARY_PATH="$PWD/sdk-stats/lib:$RT_PREFIX/lib:$NEUWARE_HOME/lib64:$LD_LIBRARY_PATH" \
  ./rms-stats-test fixtures.txt
```

Omit `-DRMS_TRACE -Wl,-E` and `trace.cc` for an uninstrumented consumer.
