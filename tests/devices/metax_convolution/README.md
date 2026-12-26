# MetaX convolution patch regression

Use a MACA SDK with the same InfiniOps and InfiniRT headers and libraries as
the installed native profile. Set `PIN_BASE` to the profile input containing
`src/native/cuda/metax`. Run from the InfiniOps source root.

```sh
cmake -S tests/devices/metax_convolution -B build-conv \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$MACA_PATH/mxgpu_llvm/bin/mxcc" \
  -DInfiniRT_METAX_ROOT="$MACA_PATH" -DCMAKE_PREFIX_PATH="$INFINI_OPS_SDK;$INFINI_RT_ROOT" \
  -DINFINIOPS_METAX_CONVOLUTION_PINNED_OPS="$PIN_BASE"
cmake --build build-conv --parallel 2
MACA_VISIBLE_DEVICES="$CARD" CUDA_VISIBLE_DEVICES="$CARD" \
  build-conv/metax_convolution "$PCI_BUS_ID"
```

Choose one idle physical card and its full PCI bus ID. The executable checks
the mapping before selecting logical device zero. It attaches the convolution
package to a local registry and uses the test executable's linker wrapper to
verify actual grid geometry and the rebound stream. An event orders a
second submission on another stream. On both tiled and generic paths the
test rejects a stream from a different context on the same device and
rejects use of the old plan after a context switch. For each path the
wrapper passes a zero-thread block to MACA once. The test expects the
runtime error to propagate without retry or output changes, then clears
the error and checks recovery on the default stream. The provider itself
requires no wrapper.

The CPU reference repeats five dense patches to verify every output bit for
336/1024, 448/1024 and 896/1152 with and without bias. Special filters expose
bias addition after the reduction and intermediate BF16 rounding. The tests
also cover a strided bias, neighboring shapes, output guards, read-only
operands, invalid axis options, groups and overlapping storage.
