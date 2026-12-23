# InfiniOps regression tests

Use `bash tools/check_cpu_base.sh /work/InfiniRT /tmp/ops-cpu` on Linux for the
installed SDK, extension and runner checks. The RT source and every build,
install and test directory must be separate. Start with fresh directories.

For the full host checks, configure once per Legacy mode. With the optional
original Ops checkout, use the exact bytes of revision
`1ca4777610d77e9063fffdb975ab35da8466104d` (no line-ending conversion).

```sh
cmake -S . -B build -G Ninja -DCMAKE_PREFIX_PATH="$RT" -DBUILD_TESTING=ON \
  -DINFINIOPS_ENABLE_LEGACY=ON -DINFINIOPS_TEST_OPS_SOURCE="$OLD_OPS" \
  '-DINFINIOPS_PLATFORM_PACKAGES=cpu/native/cat;cpu/native/max_pool2d;cpu/native/batch_norm_inference'
cmake --build build
ctest --test-dir build --output-on-failure --no-tests=error
cmake --install build --prefix "$SDK"
cmake -S tests/devices -B consumer -DINFINIOPS_DEVICE_TEST=cpu_cat \
  "-DCMAKE_PREFIX_PATH=$SDK;$RT"
cmake --build consumer
LD_LIBRARY_PATH="$RT/lib:$SDK/lib" ctest --test-dir consumer --output-on-failure --no-tests=error
```

- Public inputs, reference outputs and tolerances live in [suites](../suites).
  The installed SDK contains expanded data. The same fixtures drive
  [independent consumers](sdk/installed_shared_suites) and provider tests.
- [Legacy tests](../legacy/tests) protect overloads, Plan reuse, dispatch and
  ownership. The 60-call Make signature matrix builds with Legacy.
- [Device tests](devices) either provide a standalone project or a source in
  `run_<device>_*/<operator>.cc`. Select the latter as `<device>_<operator>`.
  Use one SDK, toolchain and runtime per build. Dedicated projects may need
  device arguments, fixture paths or a vendor SDK. See their CMake options.
- [Platform consumers](platforms) test importers and package-specific behavior.
  [SDK probes](sdk/probes) include optional framework adapters requiring their
  matching source and libraries. [Extension tests](sdk/extension_ab) exercise
  provider choice and graph replay with an installed NVIDIA SDK.
- Keep product regressions with the code. Store framework campaigns, device
  reservations, raw traces, timing samples and historical results externally,
  indexed by source revision and artifact digest. Host success does not
  qualify accelerator execution or performance.

## Device-specific checks

The NVIDIA `run_nvidia_*` consumers keep their executable names, suites and
legacy expectations. [The common entry point](devices/nvidia_component.h)
checks the complete provider list before it runs the generated explicit and
default calls. Each source owns its expected IDs, graph or host replay,
rejection cases, numerical checks and success marker. Cat `--fast-only` runs
without Copy and skips the composed cases. The sampling probe uses legacy
slot 16. Select one test per build directory because `cases.inc` belongs to
that selection.

With `nvidia/cuda/arange` selected, the [installed Arange probe](sdk/probes/nvidia_arange_graph.cc)
checks default and explicit selection, stream and address rebinding, capture and replay.
Use the SDK's C++ ABI and an isolated visible device.

```sh
c++ -std=c++17 tests/sdk/probes/nvidia_arange_graph.cc -I"$SDK/include" -I"$RT/include" \
  -I"$CUDA_HOME/include" -L"$SDK/lib" -L"$RT/lib" -L"$CUDA_HOME/lib64" \
  -linfiniops -linfinirt -lcudart -o "$BUILD/arange_graph"
LD_LIBRARY_PATH="$SDK/lib:$RT/lib:$CUDA_HOME/lib64" "$BUILD/arange_graph"
```

The [Hygon pilot](platforms/hygon_pilot) has independent build modes.
`PILOT_ROUTE_FIXTURE_ONLY=ON` runs the host inventory and frozen handle tests.
`PILOT_INSTALLED_MIXED_GRAPH=ON` builds the DTK graph probe. The default
reference consumer and installed consumer (`PILOT_OLD_REFERENCE=OFF`) retain
their own route and numerical checks. Both device programs verify the PCI
address before selecting a device. Their shared fixture manages allocations,
streams and graphs. Keep graph dependencies, replay with changed inputs and
fused residual updates in the mixed graph test.
