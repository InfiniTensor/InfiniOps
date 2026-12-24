# Native training profiles

These profiles use the typed registry, installed InfiniRT CMake target and
provider packages. Legacy adapters, LM compatibility and automatic CPU
selection are off. A public contract header alone does not qualify a kernel.
Use the installed package manifest and query the actual device, dtype, layout
and binding with the registry.

From a clean workspace containing this checkout under `ops-src`, the RT
installation under `rt` and any provider inputs under `inputs`, run

```bash
python3 -IBS ops-src/profiles/training/configure.py "$target" --rt-revision "$rt_commit"
cmake --build bops --parallel 4
cmake --install bops
```

For NVIDIA inference, pass `--with-flash-attention` to the configure command
in a clean workspace. This adds FlashAttention inference and fused Add/RMSNorm.
CMake uses the source revisions and checksums in
[FlashAttentionSource.cmake](../../providers/nvidia/flashattention/cmake/FlashAttentionSource.cmake).
Build the framework extension against the resulting installation. The default
training profile omits these packages. Use `--with-flash-backward` to include
the same packages and their packed variable-length backward kernels.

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
training builds. For a reproducible input source use the
[archived native inputs](https://github.com/whjthu/InfiniPlugins/tree/7715b9f7a2e3ab42c9ac8ee05cfc27f0ab53c3f1/.inputs).
Extract only the target archive into inputs. No checkout of a previous
runtime or operator SDK is required. Drivers, toolkit libraries and their
redistribution terms are independent of this repository.

Configuration is intentionally scoped. In particular the SM80 recipe does
not request the optional FlashAttention training package. A capability
reported by a different build cannot be assumed available here.
