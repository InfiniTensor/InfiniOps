# Hygon eager Embedding pair

This standalone fixture exercises slot 0 through the legacy three-, six- and eight-argument Embedding interfaces. The full interface reuses one prepared object with two sets of device pointers and two nonblocking streams. The run records the physical FP32 output and weight storage, including stride padding. The verifier checks selected rows against the L1 and L2 renorm formulas, untouched rows and padding exactly, and all six files byte-for-byte across the two SDKs. The fixture checks zero external workspace and the legacy capture policy before eager dispatch.

On the DTK build host, configure once per installed SDK with a separate build directory and its matching Hygon InfiniRT prefix. Use the established DTK compiler environment.

```sh
cmake -S tests/devices/hygon_embedding -B "$ARM_BUILD" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$ARM_SDK;$ARM_RT" \
  -DHYGON_DTK_CUDA_ROOT="$DTK_CUDA" -DCUDAToolkit_ROOT="$DTK_CUDA"
cmake --build "$ARM_BUILD" --target hygon_embedding_probe -j 1
```

Run each executable with its matching installed libraries on the same idle
device. Pass the device ordinal, PCI BDF and a fresh output directory.
Check exit status and loaded libraries separately. Compare both directories
with `python3 -B tests/devices/hygon_embedding/compare.py OLD_OUTPUT NEW_OUTPUT`.
