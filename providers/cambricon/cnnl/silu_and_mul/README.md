# Packed SwiGLU on Cambricon

This optional package implements `infini.silu_and_mul@1:PackedTensor.out`.
Select `cambricon/cnnl/silu_and_mul` explicitly. It adds the provider
`cambricon.cnnl.silu_and_mul` without setting a device default. A standalone
SDK with this single Cambricon provider infers it at freeze time. Select its
ID explicitly in a mixed product. No native package list changes are needed.

## Source and semantics

The implementation calls Cambricon Neuware CNNL-Extra 2.4.0
`cnnlBiasActivationGluForward_v2` directly with no bias, algorithm V2
(gate first), and a CNNL 2.2.14 high-precision SiLU descriptor. The API
and algorithm are specified in the vendor's `cnnl_extra.h` under
BiasActivationGluForward. No vendor code or binaries are distributed here.
The binary SDK is identified by SHA-256 in `provider-package.cmake` and
by the following GNU build IDs on the tested Linux x86-64 installation.

| Library | Build ID |
| --- | --- |
| libcnnl.so.2 | 4ce282d3e73f977bcff67173489cd500a557381c |
| libcnnl_extra.so.2 | 08d22ea847074b615662ac332dab2ef31041177f |

Use the same DSOs at run time. Configuration checks both headers and both
libraries, checks the CNRT installation against InfiniRT, and fails on
unqualified inputs. Execution eligibility also checks both runtime versions.
The version checks alone cannot detect a different build of the same version.

* Dense FP16, BF16 and FP32, positive rank, at most INT_MAX input elements.
  The last dimension holds gate then value. Dense leading dimensions collapse
  to rows. Empty outputs submit nothing. The contract checks disjoint storage.
* Supply a non-null queue on the current MLU. The plan owns a handle and
  descriptors, binds the queue at every submission and reads live addresses.
  Keep all resources alive through completion. Order earlier work before
  reusing a plan on another queue. No graph support or external workspace.
* Check `can_prepare` before selecting this package. A negative result or
  `run_if_supported` returning false allows caller-side reselection before
  submission. Unsupported strides and FP64 have no implementation in this
  standalone recipe. Never retry an execution exception. The separate
  staged SiLU contract rounds an intermediate and cannot serve as fallback.

## Standalone build and verification

From the InfiniOps source root, set `RT` to the Cambricon InfiniRT installation,
`NEUWARE_HOME` to the matching vendor SDK and `OUT` to a fresh absolute path.
Use matching compiler and loader search paths for the SDK and the driver.
The tested DSOs require GLIBC_2.38 and GLIBCXX_3.4.32. On hosts with older
system libraries use the matching vendor runtime at link and load time.
In that case, set `PRIVATE` to the directory containing the private Linux
loader and C/C++ libraries and `LIBPATH` to the runtime search path for the
private libraries, InfiniRT, Neuware and the driver.

```bash
export InfiniRT_CAMBRICON_ROOT="$NEUWARE_HOME"
cmake -S . -B "$OUT/build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$RT" -DCMAKE_INSTALL_PREFIX="$OUT/sdk" \
  -DBUILD_TESTING=OFF -DINFINIOPS_ENABLE_SUITES=OFF \
  -DINFINIOPS_ENABLE_LEGACY=OFF -DINFINIOPS_ENABLE_BUILTIN_CPU=OFF \
  -DINFINIOPS_PLATFORM_PACKAGES=cambricon/cnnl/silu_and_mul \
  -DINFINIOPS_PUBLIC_CONTRACTS=activation/silu_and_mul
cmake --build "$OUT/build" -j2
cmake --install "$OUT/build"
tests=providers/cambricon/cnnl/silu_and_mul/tests
python3 "$tests/oracle.py" suites/activation/silu_and_mul.json > "$OUT/fixtures"
flags=(-std=c++17 -O2 -I"$OUT/sdk/include" -I"$RT/include" -I"$NEUWARE_HOME/include"
       -Itests/devices/cambricon_common -L"$OUT/sdk/lib" -L"$RT/lib"
       -L"$NEUWARE_HOME/lib64" -linfiniops -linfinirt -lcnrt -lcnnl -lcnnl_extra -ldl)
if [[ -n ${PRIVATE:-} ]]; then
  loader="$PRIVATE/ld-linux-x86-64.so.2"
  flags+=(-Wl,--no-as-needed "$PRIVATE/libstdc++.so.6" "$PRIVATE/libm.so.6"
          "$PRIVATE/libc.so.6" "$loader" -Wl,--as-needed
          -Wl,--no-allow-shlib-undefined,-z,defs,-rpath-link,"$LIBPATH")
fi
g++ "$tests/consumer.cc" "${flags[@]}" -o "$OUT/consumer"
g++ -DSWIGLU_TRACE -Wl,-E "$tests/consumer.cc" "$tests/trace.cc" "${flags[@]}" -o "$OUT/traced"
```

Run each binary with the fixture path as its only argument under an exclusive,
idle, single-card reservation. Restrict visibility before launch. Set
`INFINIOPS_TEST_CAMBRICON_PCI` and `INFINIOPS_TEST_CAMBRICON_UUID` (32 lower-case
hex digits without separators) to the reserved device. The tests verify
logical device 0 against both values. Use the installed SDK in the loader path.

For the private runtime, launch each isolated test as follows.

```bash
LD_BIND_NOW=1 "$loader" --library-path "$OUT/sdk/lib:$LIBPATH" "$OUT/traced" "$OUT/fixtures"
LD_BIND_NOW=1 "$loader" --library-path "$OUT/sdk/lib:$LIBPATH" "$OUT/consumer" "$OUT/fixtures"
```

For a coexistence check use a fresh prefix with
`-DINFINIOPS_PLATFORM_PACKAGES='cambricon/cnnl/silu_and_mul_staged_v2;cambricon/cnnl/silu_and_mul'`
and `-DINFINIOPS_PUBLIC_CONTRACTS='activation/silu_and_mul;activation/silu_and_mul_staged'`.
Add `-DSWIGLU_WITH_STAGED` to the consumer compilation. The test exercises
a rank-change miss followed by preparation on the new metadata, rejects
cross-contract IDs, and checks the two BF16 outputs (0x3f50 vs 0x3f4f).

The oracle reads the shared suite and generates 8,196 deterministic pairs per
dtype, repeated across shapes. It computes SiLU in Python double precision,
encodes the product once, and separately encodes a rounded-intermediate
control. The reduced-precision test requires exact words for these samples.
FP32 uses the shared cases' absolute tolerance of 1e-6 and a 16 ULP bound
on the additional finite sample set. This does not assert correctly rounded
transcendentals for all inputs. The trace executable checks the real library
call count, queue, addresses and absent bias. The uninstrumented consumer
times 30 retained-plan runs after five warmups with queue synchronization
around the timed batch. These are operator timings, not model throughput.
