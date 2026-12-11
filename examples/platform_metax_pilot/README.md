# MetaX source-package pilot

This task-local package imports the pinned MetaX Add, RMSNorm, and mcBLAS Gemm
implementations from InfiniOps `1ca4777610d77e9063fffdb975ab35da8466104d`.
`prepare_source.py` verifies every copied file against the original stack lock.
The base 29-file closure contains native math, datatype dispatch helpers, and aliases
to InfiniRT. It does not copy the old operator factory, registry, configuration,
or handles. InfiniRT remains the single separately installed runtime.

`providers/native.cc` uses `INFINIOPS_REGISTER_PROVIDER_SET` to register three
legacy implementations and a typed RMS view into the host's one Registry. The
RMS canonical view explicitly declares a nonempty float32 domain; unsupported
datatypes and empty execution are rejected. This pilot does not enlarge the
CPU/NVIDIA private qualification mapping or change existing platform slots.

The parent project must choose `mxcc` as its CXX compiler before `project()`;
the package never changes the host compiler. Set `INFINIOPS_ENABLE_LM_COMPAT=ON`,
`INFINIOPS_ENABLE_NVIDIA=OFF`, and add this directory to
`INFINIOPS_PACKAGE_PATHS`. Provide `PILOT_OLD_SOURCE` and `PILOT_STACK_LOCK`.
The task recipe enables `WITH_METAX=1` for the compatibility bridges and uses
the same libstdc++ ABI as its fixed InfiniRT. MACA 3.5.3's compiler also needs
an explicit OpenMP runtime because its CMake detection found `-fopenmp` without
recording the link library:

```
-DOpenMP_CXX_LIB_NAMES=omp
-DOpenMP_omp_LIBRARY=/opt/maca/mxgpu_llvm/lib/libomp.so
-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON
```

The native `providers/gemm.cc` exposes the typed Gemm contract with the frozen
mcBLAS calculation and precision mapping. Preparation and submission require
the owning MACA device to be current. The worker binds the supplied stream
with a handle scoped to its current device. The typed provider requires
matching FP16, BF16 or FP32 storage and BLAS-compatible strides. It rejects
FullFp32 and reports `capture_safe=false`. The shared Gemm policy header is
in the adjacent `platform_common/cuda_style` directory. The legacy
overloads continue to resolve the frozen native slot 0.

The installed consumer is built independently with `PILOT_OLD_REFERENCE=OFF`.
It gets the ABI definition from `InfiniOps::infiniops`; it does not manually add
an ABI override or inject a missing OpenMP library. The reference mode compiles
the original native implementations directly and therefore is an arithmetic
and native-object oracle, **not** an old global `Call`/`Make` installation test.
Both modes use exactly the same consumer source and four public RMS golden
fixtures with their independent scalar reference.

The consumer retains `capture_safe=false`. It checks a caller's host replay and
device-only rejection policy, then runs an explicitly opted-in MACA capture
experiment for each RMS fixture. The experiment checks a nonempty graph, no
early output write, and two replays. Its success does not qualify every MetaX
operator for Graph, change the legacy declaration, or exercise InfiniLM's graph
scheduler.

The initial Add/RMS/Gemm run used physical device 7. The package now covers the
eight routes described here. Full MetaX verification still requires the rest of
the fixed LM dependency closure, linked attention, CCL, the unchanged model
build, and performance tests.

The legacy Copy registration lives in `legacy/providers/metax/copy.cc`.
Its package entry point adds that source to the compatibility product. The
fixed-source importer verifies the transitive native headers for the same
translation-unit list passed to CMake. In-tree wrapper discovery and verified
headers are refreshed when a source is added, removed, or changed.

Select `metax/maca/fill` and set `INFINIOPS_METAX_FILL_PINNED_OPS` to the fixed
InfiniOps checkout to build scalar Fill with the modern interface alone. The
pilot selects the same package and adds the adapter under `legacy/providers/metax`.
Both use the same MACA kernel and preparation. The old scalar slot and
capture-safety flag are preserved.

The modern `infini.copy` provider lives in `providers/metax/native/copy/`
and can be built with `INFINIOPS_PLATFORM_PACKAGES=metax/native/copy`,
`INFINIOPS_PUBLIC_CONTRACTS=movement/copy`, and the fixed source path
`INFINIOPS_METAX_COPY_PINNED_OPS`. The dual-interface recipe includes it
alongside the legacy slot 0 wrapper. Both use the fixed device kernel. The
modern plan checks the float32 storage domain and the kernel's index limit.

`copy_consumer/` builds against the installed Ops and RT CMake packages. It
takes the physical device index selected by the caller after checking occupancy.
On C500 it passed four fixtures for legacy `Call`, the typed function and a
prepared typed plan with rebound addresses. Coverage includes guarded padding,
transposed input, broadcast strides and explicit rejection of an unqualified
dtype. Both paths share the pinned native implementation. The typed plan
reported `capture_safe=false`.

The package also imports the two fixed native routes used by InfiniLM's fused
residual normalization and packed gate activation. Each provider translation
unit registers its legacy overload at slot 0 and a MetaX-qualified view of the
existing public contract. The SDK still honors the legacy capture flags.

`ffn_consumer/` uses one fixture source for the installed SDK and for the
direct native reference. The reference is enabled with
`METAX_FFN_NATIVE_REFERENCE=ON` and `METAX_FFN_FIXED_SOURCE=<pinned source>` and
links the same installed InfiniRT. Pass the approved physical device index and
a writable dump directory to either executable. The C500 run checked FP32,
FP16 and BF16, optional normalization weight, padded rows, both updated
buffers, and packed activation. The installed path compared legacy `Call` and
`Make`, the typed function, and a typed plan after rebinding. Fifteen dumps
matched the direct reference byte for byte. These are operator checks. Full
model execution and timings remain separate acceptance work.

The native activation provider registers GELU, ReLU and Sigmoid at slot 0.
Enable `METAX_FFN_POINTWISE=ON` in the shared consumer to exercise both GELU
modes, padded rows and prepared output rebinding. Set
`METAX_FFN_NATIVE_REFERENCE_ABI` to the ABI of the installed reference InfiniRT.

Convolution and TopkSoftmax each have a provider source that registers
the frozen MetaX slot 0 and the typed contract. The typed TopkSoftmax plan
passes softcap and minimum sum to the same device reduction. Legacy slot 0
retains the frozen rejection of configuration requiring either value.
Enable `METAX_VISION_MOE=ON` in the shared consumer for grouped 2D convolution
and expert routing with bias, padding and ties. The C500 reference and installed
SDK matched all 39 raw outputs when both consumer options were enabled.
The convolution and routing plans retain the original capture declarations.

Tensor Mul and SiLU each register the frozen MetaX slot 0 and a typed view of
the same native implementation. The typed views qualify disjoint output.
The frozen MetaX Mul class only constructs the tensor overload. Enable
`METAX_FFN_MUL_SILU=ON` to check broadcast/strided Mul, strided SiLU, FP32,
FP16, BF16 and FP64, and representable I32 Mul. The shared fixture exercises
the old Call and Make, prepared output rebinding and rejection of scalar Mul.

Set `METAX_LEGACY_HOST_SAMPLING=ON` for the fixed old CPU/MetaX SDK recipe
that included CPU sampling slot 0. This builds the same C++ provider as the
Cambricon recipe from `legacy/providers/cpu/sampling` in the InfiniOps source
tree. The CPU provider
imports the frozen host kernel and registers it independently of the MACA
implementations.

The cache-write and packed RoPE providers also register slot 0 and a typed
view of each pinned native class. The cache-write legacy factory uses the
compatibility SDK's fused prepared-object storage for this pinned route.
Its caller still uses the original `Make` object and stream protocol.
The `attention_consumer/` project takes
`ATTENTION_SUITE_SOURCE=<InfiniOps source>` and generates its data from the
public TensorCases JSON. It uses InfiniRT for allocation and transfers. Set
`METAX_ATTENTION_NATIVE_REFERENCE=ON` and `METAX_ATTENTION_FIXED_SOURCE=<pinned
source>` to build the reference against the same RT. Pass the approved device
index and an existing dump directory to either executable.

On C500, the old `Call` output matched the frozen native reference in all eight
cases. Legacy prepared execution, the typed function and address rebinding
matched the same goldens. A prepared cache plan read updated slot IDs from the
same storage. A prepared RoPE plan read an updated position selecting an
identity row added to the test angle table. The original capture declarations
remain false, so fixed InfiniLM can still choose host replay. Device capture and
linked FlashAttention execution remain separate acceptance checks.

The original helper supported fresh output only: adding Copy failed with
`existing audit differs`, and deleting it left an unexpected generated closure.
Those failures remain in `domestic-metax-owned-refresh-r1` evidence. The owned
refresh helper now verifies the entire previous audit against the same source
lock and its actual generated bytes before changing anything. It rejects
noncanonical ownership paths, linked parents/files, hard links, unknown files
or directories, and non-regular files. Only verified stale owned files and
their empty owned parent directories are removed. Audit publication uses an
atomic replacement; an interrupted update is rejected on the next configure,
not silently repaired. Callers must serialize package preparation.

On the same real MACA build directory, base / added / removed / restored phases
used four separate installation prefixes. The base and removed Copy consumers
rejected the missing implementation; added and restored each executed three
prepared calls, three global calls, and three address-rebound calls. The original
28 raw outputs stayed identical in all four phases.
Both restoration pairs reproduced the complete installed bytes and build DSO.
That run used helper `24da30ec...e3b7849`; the final helper additionally rejects
FIFO/non-regular pollution, verified separately with nine Linux ownership tests
and the same actual 32-file generated closure. No core or mathematical source
changed in this final guard correction.

## Installed mixed Graph comparison

Build `experiments/` separately against each ABI 1 SDK, with the fixed
InfiniRT prefix, the MACA compiler and `METAX_MIXED_GRAPH_TORCH_HOST=ON`.
Use the ABI and runtime library paths from that SDK's recipe. After confirming
physical device 7 at `0000:3c:00.0` is idle, run the following command in each
SDK's environment.

```sh
python -I -B experiments/run_torch_host.py /path/to/build/libmixed_graph.so /path/to/dump
```

Use an existing dump directory for each SDK. The fixture checks the mixed
mcBLAS Gemm, native RmsNorm and native Add device graph against the host
reference and writes six replay buffers for an exact comparison. It records
the original capture declarations and preserves the existing LM dispatch.
The vendor Torch host and standalone exit results are recorded in
[`metax-r13-device-mixed-graph-20261122.json`](../../verification/evidence/contract-progress-20261117/metax-r13-device-mixed-graph-20261122.json).
