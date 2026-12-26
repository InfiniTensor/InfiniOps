# Native operator profiles

These profiles use the typed registry, installed InfiniRT CMake target and
provider packages. Legacy adapters, LM compatibility and automatic CPU
selection are off. A public contract header alone does not qualify a kernel.
Use the installed package manifest and query the actual device, dtype, layout
and binding with the registry.

### Package discovery

Run `configure.py` for the target. The `*.packages` manifests keep the fixed
package selections separate from compiler options. The Hygon manifest is
named `dtk.packages`. Changes to the fixed selection take effect at configure
time. New implementations under a configured `ops/<family>/<op>/` tree do
not need a manifest entry. CMake discovers them on the next build.

### Single native SDK for regression

Use `configure.py <target> --full-native` with the same installed RT, RT revision
and input paths as the primary build. This takes the union of the target's
primary and supplemental packages, preserving the primary order. Cambricon
already uses one manifest. Use a separate build directory when switching
profiles. Diagnostics and adapters are excluded. The NVIDIA full profile
selects paired FlashAttention kernels when local sources are available as
described below. Run the installed SDK's validation consumer with
`--native-only --check-contracts`, then run `--native-only --dtype-coverage
--keep-going --profile-native` on an idle device. Check explicit implementation
hits as well as the default entry. Check unqualified signatures against the
public validators before counting a dtype gap.

### Hygon AdamW training capability

The Hygon supplement includes the
[DTK AdamW provider](../../providers/hygon/dtk/multi_tensor_adamw_cast/provider-package.cmake).
Use `configure.py hygon --full-native` for a training SDK that includes this
provider alongside the primary packages. The primary-only manifest stays
unchanged. Check the installed provider manifest and query the
`multi_tensor_adamw_cast` route before launching a fused optimizer run.
The caller controls optimizer selection.

### Cambricon AdamW training capability

`cambricon --full-native` includes the [device policy](../../providers/cambricon/bang/ops/optimizer/multi_tensor_adamw_cast/opt_in/package.json)
for the existing BANG `multi_tensor_adamw_cast` variant when both are present.
The BANG build checks the toolchain and matching CNRT and InfiniRT dependencies.
Use `--without-adamw-cast` to leave the variant explicit-only. The primary
profile keeps it explicit-only by default. Pass `--with-adamw-cast` to require
the implementation and policy in either profile. Other optimizer operations
keep their existing defaults. Training must explicitly request fused updates.

```bash
python3 -IBS ops-src/profiles/native/configure.py cambricon --rt-revision "$rt_commit" \
  --full-native --build bops-adamw --prefix sdk-adamw
cmake --build bops-adamw --parallel 2
cmake --install bops-adamw
cmake -S ops-src/tests/devices/cambricon_adamw -B check-adamw \
  -DCMAKE_PREFIX_PATH="$PWD/sdk-adamw;$PWD/rt"
cmake --build check-adamw --parallel 2
```

On an isolated device, set `INFINIOPS_TEST_CAMBRICON_PCI` to its PCI address
and run `check-adamw/cambricon_adamw --require-default`. This checks the
actual default ID and exercises implicit prepared plans. A source inventory
alone cannot distinguish the two policies. Rebuild the plugin against this
SDK and explicitly request `--adamw-cast` in a short device-local sharded
training run. Check the per-rank receipts for one hit per effective update
and zero misses or stock updates. Leave the training flag off for ordinary
AdamW, flat masters or CPU offload.

The [contract](../../contracts/optimizer/multi_tensor_adamw_cast.json) updates
master weights, both moments, per-shard counters and BF16 parameters in place.
Compare configurations offline using independent initial states. Never sample
both implementations on a live optimizer or retry a failed submission.

### Optional host implementations for development

Pass `--with-portable` to add bounded synchronous implementations for the
selected device. The default is off. This option requires legacy to be disabled.
Host implementations are explicit variants. Select them by their
`portable.host.*` identifier for diagnosis. A default request that misses
every native domain reports a rejection. Execution exceptions propagate to
the caller. The native gate requires a build with this option disabled.

These implementations synchronize the stream and stage logical values in
host memory. They are unsuitable for graph capture and device performance
comparisons. The staging limit is 262144 logical elements in aggregate, with
a special case for a constant broadcast input. Strided views are limited to
4096 elements each. Additional limits vary by operation. Run the installed
consumer with `measure DEVICE_INDEX --native-only` to exclude host timings.
Always retain the full validation log, including named implementation records.

From a clean workspace containing this checkout under `ops-src`, the RT
installation under `rt` and any provider inputs under `inputs`, run

```bash
python3 -IBS ops-src/profiles/native/configure.py "$target" --rt-revision "$rt_commit"
cmake --build bops --parallel 4
cmake --install bops
```

### NVIDIA attention

For SM80 training, put the pinned FlashAttention and CUTLASS source archives
in the `--inputs` directory (default `inputs/`) as `flash.tgz` and
`cutlass.tgz`. With both archives and `patch` on PATH, `nvidia --full-native`
automatically builds the paired forward and backward kernels for all supported
widths and dtypes. This local path checks the same two archive hashes as
[FlashAttentionSource.cmake](../../providers/nvidia/flashattention/cmake/FlashAttentionSource.cmake).
Use a clean workspace without unpacked source overrides. A checksum failure
stops the build. If a local input or `patch` is missing, automatic selection
reports the missing prerequisite and keeps native attention without fetching
sources. Use `--without-flash-attention` to reproduce that baseline.

Require `--with-flash-backward` in training releases that must include the
pair. Without local archives this explicit flag allows the existing source
overrides or pinned downloads. Verify the installed `providers.sha256`
contains both `varlen_96_bf16_false.cu` and `backward_96_bf16_false.cu`
before testing BF16 width 72. Rebuild the extension against this installation.
The device, layout, dtype and gradient bindings still need to qualify at runtime.

For NVIDIA inference, pass `--with-flash-attention` to the configure command
in a clean workspace. This adds FlashAttention inference and fused Add/RMSNorm.
Build the framework extension against the resulting installation. The default
primary profile omits these packages. Use `--with-flash-backward` to include
the same packages and their packed variable-length backward kernels.

Combining either flag with `--full-native` keeps the full profile's existing
normalization implementation. The recipe lists individual native sources,
replacing only the covered attention primaries and retaining other members,
including the paged KV domain. Reconfigure after adding new implementation
files. Builds without FlashAttention retain automatic source discovery.

To build a smaller training package, for example, add
`--full-native --with-flash-backward --flash-dtypes bf16 --flash-head-bins 96 128`.
This selects the same bins for both directions. Width 72 uses the masked
96-wide specialization and scales by the logical width. An unlisted dtype
or bin fails capability checks. Omit both filters for all specializations.
A direct CMake training build ignores cached inference filters unless
`INFINIOPS_NVIDIA_FLASH_TRAINING_USE_SELECTION=ON`.

The configure command binds the RT library digest. Set `rt_commit` to the
full revision used for that RT installation. Use a separate workspace per
target and SDK revision. For CANN use a clean build tree when changing
sources so that the vendor precompiler regenerates its intermediate objects.

| Target | Toolchain and inputs |
| --- | --- |
| nvidia | SM80, CUDA_HOME and CUDNN_ROOT |
| ascend | Ascend910B2C, ASCEND_HOME_PATH (CANN 9.1), ASCEND_TOOLKIT_LINK, ASCEND_DRIVER_ROOT and the files in INPUTS.sha256 |
| cambricon | MLU590, NEUWARE_HOME, fixed headers rooted at inputs/src |
| metax | C500, MACA_PATH, PIN_BASE, PIN_SERVE, PIN_SILU and PIN_SOFTMAX under inputs |
| hygon | gfx936, DTK_ROOT with the DTK 26.04 compatibility toolchain, fixed headers rooted at inputs/src |

For DTK, expose only the runtime libraries that the installed SDK links.
The toolchain lib64 directory also contains a libcuda.so.1 shim which can
intercept the framework's independent CUDA driver discovery. Keep it off
the loader path. In a fresh deployment directory run

```bash
mkdir dtk-runtime
for lib in libcudart.so.12 libcublas.so.12; do
    ln -s "$DTK_ROOT/cuda/cuda/lib64/$lib" "dtk-runtime/$lib"
done
export LD_LIBRARY_PATH="$PWD/dtk-runtime:${LD_LIBRARY_PATH:-}"
```

The package lists and native input inventories derive from the previous
primary builds. For a reproducible input source use the
[archived native inputs](https://github.com/whjthu/InfiniPlugins/tree/7715b9f7a2e3ab42c9ac8ee05cfc27f0ab53c3f1/.inputs).
Extract only the target archive into inputs. No checkout of a previous
runtime or operator SDK is required. Drivers, toolkit libraries and their
redistribution terms are independent of this repository.

Configuration is scoped to each installation. A capability reported by a
different build cannot be assumed available here.

## Development and compatibility options

The native configure script tracks all public contracts and new implementation
files for its device. Existing published packages remain explicitly selected.
Incremental additions under a configured toolchain need no package list edit.
Use a fresh build directory when switching a product profile or toolchain.

* `--with-tuning` builds the selector and deployment tool. See
  [deployment procedure](../../docs/LEGACY-TUNING.md) for the replay protocol.
* `--with-train-compat` selects the NVIDIA training adapter in `legacy/infini_train`.
  It supplies the short include paths used by the training adapter and the
  handle-based Add and Gemm calls. The destination is the addend for nonzero
  beta. Accumulation currently requires FP32 and BLAS-compatible strides.
  The fixed LM and Tensor adapters have separate signatures and builds.

Compile the training smoke test as an installed SDK consumer. Select a free
physical card before execution.

```bash
cmake -S ops-src/legacy/infini_train -B smoke -DCMAKE_PREFIX_PATH="$PWD/sdk-ops;$PWD/rt"
cmake --build smoke
./smoke/train_smoke "$device_index"
```
