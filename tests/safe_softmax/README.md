# SafeSoftmax v1 IEEE checks

Build this independent consumer against a next-only SDK with shared suites
enabled. It appends domain cases through the public test runner's
`CASE_ADAPTER`. The installed JSON remains unchanged. Its tensor goldens
require finite numbers and its usual absolute tolerance cannot distinguish
the two signs of zero.

```sh
cmake -S tests/safe_softmax -B build-safe \
  -DCMAKE_PREFIX_PATH="$SDK;$RT" -DSAFE_DEVICE=cpu -DCMAKE_BUILD_TYPE=Release
cmake --build build-safe -j2
ctest --test-dir build-safe --no-tests=error -V
```

Select one backend per build directory. Use its matching compiler, runtime,
provider dependencies and library paths. For accelerators expose a single
reserved device, mapped to index 0. CTest requires an explicit stream there.
The three narrow providers append a colon and the installed v1 contract
hash to their IDs.

| SAFE_DEVICE | Required provider or prefix | IEEE cases |
|---|---|---|
| cpu | aten.infini.safe_softmax@1:Tensor.out | 8×4 and 1024×4096 |
| nvidia | nvidia.torch_cuda.safe_softmax | 8×4 and 1024×4096 |
| hygon | hygon.dtk.safe_softmax | 65536×4096 |
| ascend | ascend.ascendc.safe_softmax | 65536×4096 |
| metax | metax.maca.safe_softmax | 65536×4096 and 32768×4096 |

Use the DTK CUDA toolkit on Hygon. MetaX requires the existing MACA host
spelling header from this source tree and a default Softmax implementation.
Allow 2 GiB plus guards and provider workspace for the largest case.

CPU and NVIDIA also run the original public cases. The supplementary cases
are explicitly selected by CTest. Each must report the selected provider,
one executed invocation and zero unsupported cases. A bare runner invocation
or a metadata check cannot qualify the supplementary cases. Preserve the
verbose log and separately verify the loaded runtime for release use.

A repeating eight-row fixture covers all-masked positive zeros, isolated and
mixed NaN or positive infinity, single visible values, equal pairs and uniform
probabilities. Every column is checked, including the last tile. The input
bytes and both guards on each allocation must survive. The small host
negative test exercises the oracle independently of a device.
